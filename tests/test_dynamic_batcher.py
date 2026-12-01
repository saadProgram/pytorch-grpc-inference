import asyncio
from io import BytesIO
import os
import sys
import time
import unittest
from typing import List

import grpc
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "inference_service"))

from inference import InferenceBackend  # noqa: E402
from inference_pb2 import InferenceRequest  # noqa: E402
from server import BatchItem, DynamicBatcher, InferenceService  # noqa: E402


def make_jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (16, 16), color=color)
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class FakeRunner(InferenceBackend):
    """Deterministic runner recording batch sizes and returning R-channel IDs."""

    name = "fake"
    device = "cpu"

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.batch_sizes: List[int] = []

    def predict(self, images: List[Image.Image]) -> List[int]:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        self.batch_sizes.append(len(images))
        # Use quantized top-left pixel red channel so each image has a distinct, predictable ID
        return [int(img.convert("RGB").getpixel((0, 0))[0]) for img in images]


class FakeContext:
    def __init__(self) -> None:
        self.aborted_code = None
        self.aborted_details = None

    async def abort(self, code, details) -> None:
        self.aborted_code = code
        self.aborted_details = details
        raise grpc.RpcError(details)


class TestDynamicBatcherAndService(unittest.IsolatedAsyncioTestCase):
    async def test_empty_healthcheck_fast_path(self) -> None:
        runner = FakeRunner()
        batcher = DynamicBatcher(runner, max_batch_size=8, max_batch_delay_ms=50)
        batcher.start()
        service = InferenceService(runner, batcher)
        ctx = FakeContext()

        try:
            reply = await service.inference(InferenceRequest(image=[]), ctx)
            self.assertEqual(list(reply.pred), [])
            self.assertEqual(runner.batch_sizes, [])
            self.assertIsNone(ctx.aborted_code)
        finally:
            await batcher.stop()

    async def test_malformed_image_fast_fail_without_poisoning_peers(self) -> None:
        runner = FakeRunner()
        batcher = DynamicBatcher(runner, max_batch_size=8, max_batch_delay_ms=20)
        batcher.start()
        service = InferenceService(runner, batcher)

        bad_ctx = FakeContext()
        good_ctx = FakeContext()
        valid_bytes = make_jpeg_bytes((120, 0, 0))

        try:
            bad_task = asyncio.create_task(
                service.inference(InferenceRequest(image=[b"not-a-valid-image"]), bad_ctx)
            )
            good_task = asyncio.create_task(
                service.inference(InferenceRequest(image=[valid_bytes]), good_ctx)
            )

            with self.assertRaises(grpc.RpcError):
                await bad_task
            self.assertEqual(bad_ctx.aborted_code, grpc.StatusCode.INVALID_ARGUMENT)

            good_reply = await good_task
            self.assertEqual(len(good_reply.pred), 1)
            self.assertIsNone(good_ctx.aborted_code)
            self.assertEqual(runner.batch_sizes, [1])
        finally:
            await batcher.stop()

    async def test_multi_image_client_slicing(self) -> None:
        runner = FakeRunner()
        batcher = DynamicBatcher(runner, max_batch_size=8, max_batch_delay_ms=25)
        batcher.start()
        service = InferenceService(runner, batcher)

        img_a = make_jpeg_bytes((10, 0, 0))
        img_b = make_jpeg_bytes((100, 0, 0))
        img_c = make_jpeg_bytes((200, 0, 0))
        img_d = make_jpeg_bytes((250, 0, 0))

        try:
            t1 = asyncio.create_task(
                service.inference(
                    InferenceRequest(image=[img_a, img_b, img_c]),
                    FakeContext(),
                )
            )
            t2 = asyncio.create_task(
                service.inference(
                    InferenceRequest(image=[img_d]),
                    FakeContext(),
                )
            )
            r1, r2 = await asyncio.gather(t1, t2)

            self.assertEqual(len(r1.pred), 3)
            self.assertEqual(len(r2.pred), 1)
            # Both requests packed into one 4-image forward pass
            self.assertEqual(runner.batch_sizes, [4])
            # Verify predictions stayed aligned per request (JPEG compression is approximate)
            self.assertLess(abs(r1.pred[0] - 10), 10)
            self.assertLess(abs(r1.pred[1] - 100), 10)
            self.assertLess(abs(r1.pred[2] - 200), 10)
            self.assertLess(abs(r2.pred[0] - 250), 10)
        finally:
            await batcher.stop()

    async def test_oversized_single_request_processed_immediately(self) -> None:
        runner = FakeRunner()
        batcher = DynamicBatcher(runner, max_batch_size=3, max_batch_delay_ms=50)
        batcher.start()

        oversized_images = [Image.new("RGB", (8, 8), color=(i * 20, 0, 0)) for i in range(5)]
        peer_image = [Image.new("RGB", (8, 8), color=(220, 0, 0))]

        try:
            t_big = asyncio.create_task(batcher.enqueue(oversized_images))
            await asyncio.sleep(0)
            t_peer = asyncio.create_task(batcher.enqueue(peer_image))

            big_preds, peer_preds = await asyncio.gather(t_big, t_peer)
            self.assertEqual(big_preds, [0, 20, 40, 60, 80])
            self.assertEqual(peer_preds, [220])
            self.assertEqual(runner.batch_sizes, [5, 1])
        finally:
            await batcher.stop()

    async def test_partial_batch_timeout_flush(self) -> None:
        runner = FakeRunner()
        batcher = DynamicBatcher(runner, max_batch_size=8, max_batch_delay_ms=15)
        batcher.start()

        imgs1 = [Image.new("RGB", (8, 8), color=(30, 0, 0))]
        imgs2 = [Image.new("RGB", (8, 8), color=(60, 0, 0))]

        try:
            p1, p2 = await asyncio.gather(
                batcher.enqueue(imgs1),
                batcher.enqueue(imgs2),
            )
            self.assertEqual(p1, [30])
            self.assertEqual(p2, [60])
            self.assertEqual(runner.batch_sizes, [2])
        finally:
            await batcher.stop()

    async def test_unbatched_mode_flushes_without_waiting(self) -> None:
        runner = FakeRunner()
        batcher = DynamicBatcher(runner, max_batch_size=1, max_batch_delay_ms=500)
        batcher.start()

        try:
            start = time.perf_counter()
            preds = await batcher.enqueue([Image.new("RGB", (8, 8), color=(42, 0, 0))])
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.assertEqual(preds, [42])
            self.assertLess(elapsed_ms, 100.0)
            self.assertEqual(runner.batch_sizes, [1])
        finally:
            await batcher.stop()

    async def test_graceful_stop_fails_pending_and_queued_items(self) -> None:
        runner = FakeRunner()
        batcher = DynamicBatcher(runner, max_batch_size=4, max_batch_delay_ms=50)
        loop = asyncio.get_running_loop()

        pending_future: asyncio.Future[List[int]] = loop.create_future()
        queued_future: asyncio.Future[List[int]] = loop.create_future()

        batcher._pending_item = BatchItem(
            images=[Image.new("RGB", (8, 8))],
            future=pending_future,
            enqueued_at=time.perf_counter(),
        )
        await batcher._queue.put(
            BatchItem(
                images=[Image.new("RGB", (8, 8))],
                future=queued_future,
                enqueued_at=time.perf_counter(),
            )
        )

        await batcher.stop()

        self.assertTrue(pending_future.done())
        self.assertTrue(queued_future.done())
        with self.assertRaises(RuntimeError):
            pending_future.result()
        with self.assertRaises(RuntimeError):
            queued_future.result()


if __name__ == "__main__":
    unittest.main()
