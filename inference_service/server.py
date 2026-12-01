import asyncio
from dataclasses import dataclass
import logging
import os
import signal
import sys
from io import BytesIO
from time import perf_counter
from typing import List, Optional

# Ensure inference_service/ is on the path whether run from repo root or inside container
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import grpc
from PIL import Image, UnidentifiedImageError
from inference import InferenceBackend, create_runner
from inference_pb2 import InferenceReply, InferenceRequest
from inference_pb2_grpc import InferenceServer, add_InferenceServerServicer_to_server

# Write logs relative to repo root (one level up from inference_service/)
_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(_repo_root, 'logs'), exist_ok=True)
_log_file = os.path.join(_repo_root, 'logs', 'inference.log')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(_log_file, encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ]
)

DEFAULT_MAX_BATCH_SIZE = 8
DEFAULT_MAX_BATCH_DELAY_MS = 12.0


def _parse_batch_log_level(raw: Optional[str]) -> int:
    level_name = (raw or "INFO").strip().upper()
    if level_name == "DEBUG":
        return logging.DEBUG
    return logging.INFO


@dataclass
class BatchItem:
    """Single queued inference request awaiting batched execution."""

    images: List[Image.Image]
    future: asyncio.Future[List[int]]
    enqueued_at: float


class DynamicBatcher:
    """Accumulate concurrent inference requests into micro-batches."""

    def __init__(
        self,
        runner: InferenceBackend,
        max_batch_size: Optional[int] = None,
        max_batch_delay_ms: Optional[float] = None,
        batch_log_level: Optional[int] = None,
    ) -> None:
        self._runner = runner
        self._max_batch_size = (
            max_batch_size
            if max_batch_size is not None
            else int(os.getenv("MAX_BATCH_SIZE", str(DEFAULT_MAX_BATCH_SIZE)))
        )
        self._max_batch_delay_ms = (
            max_batch_delay_ms
            if max_batch_delay_ms is not None
            else float(os.getenv("MAX_BATCH_DELAY_MS", str(DEFAULT_MAX_BATCH_DELAY_MS)))
        )
        self._batch_log_level = (
            batch_log_level
            if batch_log_level is not None
            else _parse_batch_log_level(os.getenv("BATCH_LOG_LEVEL"))
        )

        self._queue: asyncio.Queue[BatchItem] = asyncio.Queue()
        self._pending_item: Optional[BatchItem] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._stopped = False

    def start(self) -> None:
        """Start the background batcher task if not already running."""
        self._stopped = False
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._batch_loop())

    async def stop(self) -> None:
        """Stop the batcher and fail any pending or queued items."""
        self._stopped = True
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

        shutdown_err = RuntimeError("DynamicBatcher stopped")
        if self._pending_item is not None:
            if not self._pending_item.future.done():
                self._pending_item.future.set_exception(shutdown_err)
            self._pending_item = None

        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if not item.future.done():
                item.future.set_exception(shutdown_err)

    async def enqueue(self, images: List[Image.Image]) -> List[int]:
        """Submit decoded images for batched inference and await predictions."""
        if self._stopped:
            raise RuntimeError("DynamicBatcher is stopped")
        if self._worker_task is None or self._worker_task.done():
            self.start()

        loop = asyncio.get_running_loop()
        future: asyncio.Future[List[int]] = loop.create_future()
        await self._queue.put(
            BatchItem(images=images, future=future, enqueued_at=perf_counter())
        )
        return await future

    async def _batch_loop(self) -> None:
        loop = asyncio.get_running_loop()
        batch_items: List[BatchItem] = []
        try:
            while not self._stopped:
                if self._pending_item is not None:
                    first = self._pending_item
                    self._pending_item = None
                else:
                    first = await self._queue.get()

                batch_items = [first]
                total_images = len(first.images)

                # Flush immediately when batching is disabled or first request fills/exceeds MAX_BATCH_SIZE
                if (
                    self._max_batch_size > 1
                    and self._max_batch_delay_ms > 0
                    and total_images < self._max_batch_size
                ):
                    deadline = loop.time() + (self._max_batch_delay_ms / 1000.0)

                    # Drain immediately available items without waiting
                    while total_images < self._max_batch_size:
                        try:
                            item = self._queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if total_images + len(item.images) > self._max_batch_size:
                            self._pending_item = item
                            break
                        batch_items.append(item)
                        total_images += len(item.images)

                    # Wait up to deadline for additional items
                    while total_images < self._max_batch_size and self._pending_item is None:
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            break
                        try:
                            item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                        except asyncio.TimeoutError:
                            break
                        if total_images + len(item.images) > self._max_batch_size:
                            self._pending_item = item
                            break
                        batch_items.append(item)
                        total_images += len(item.images)

                current_batch = batch_items
                batch_items = []
                await self._execute_batch(current_batch, total_images)
        except asyncio.CancelledError:
            shutdown_err = RuntimeError("DynamicBatcher stopped")
            for item in batch_items:
                if not item.future.done():
                    item.future.set_exception(shutdown_err)
            raise

    async def _execute_batch(self, batch_items: List[BatchItem], total_images: int) -> None:
        wait_ms = max(0.0, (perf_counter() - batch_items[0].enqueued_at) * 1000.0)
        flat_images = [img for item in batch_items for img in item.images]

        infer_start = perf_counter()
        try:
            flat_preds = await asyncio.to_thread(self._runner.predict, flat_images)
        except Exception as exc:
            for item in batch_items:
                if not item.future.done():
                    item.future.set_exception(exc)
            return
        infer_ms = (perf_counter() - infer_start) * 1000.0

        offset = 0
        for item in batch_items:
            count = len(item.images)
            if not item.future.done():
                item.future.set_result(flat_preds[offset : offset + count])
            offset += count

        logging.log(
            self._batch_log_level,
            "Batch executed: num_requests=%d batch_images=%d wait_ms=%.2f infer_ms=%.2f",
            len(batch_items),
            total_images,
            wait_ms,
            infer_ms,
        )


class InferenceService(InferenceServer):
    def __init__(
        self,
        runner: InferenceBackend,
        batcher: Optional[DynamicBatcher] = None,
    ) -> None:
        self._runner = runner
        self._batcher = batcher or DynamicBatcher(runner)

    def open_image(self, image: bytes) -> Image.Image:
        return Image.open(BytesIO(image))

    async def inference(self, request: InferenceRequest, context) -> InferenceReply:
        logging.info("[*] Received request")
        start = perf_counter()
        try:
            images = list(map(self.open_image, request.image))
        except (UnidentifiedImageError, OSError) as e:
            logging.error("Invalid image data: %s", e)
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"Invalid image: {e}")
            return InferenceReply()

        if not images:
            return InferenceReply(pred=[])

        try:
            preds = await self._batcher.enqueue(images)
        except Exception as e:
            logging.exception("Inference failed")
            await context.abort(grpc.StatusCode.INTERNAL, f"Inference error: {e}")
            return InferenceReply()

        logging.info("[OK] Done in %.2fms", (perf_counter() - start) * 1000)
        return InferenceReply(pred=preds)


async def serve():
    runner = create_runner()
    logging.info("Using device: %s", runner.device)
    logging.info("Using backend: %s", runner.name)

    batcher = DynamicBatcher(runner)
    batcher.start()

    server = grpc.aio.server(options=[("grpc.so_reuseport", 0)])
    add_InferenceServerServicer_to_server(InferenceService(runner, batcher), server)
    bound_addresses = []
    for address in ("0.0.0.0:50052", "[::]:50052"):
        try:
            server.add_insecure_port(address)
            bound_addresses.append(address)
        except RuntimeError:
            logging.warning("Could not bind %s", address)
    if not bound_addresses:
        raise RuntimeError("Failed to bind gRPC server on any address")
    logging.info("[*] Starting server on %s", ", ".join(bound_addresses))
    await server.start()

    # add_signal_handler is POSIX-only; falls back to KeyboardInterrupt on Windows
    try:
        try:
            loop = asyncio.get_event_loop()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, lambda: asyncio.ensure_future(server.stop(5)))
            await server.wait_for_termination()
        except NotImplementedError:
            try:
                await server.wait_for_termination()
            except KeyboardInterrupt:
                logging.info("Shutting down...")
                await server.stop(5)
    finally:
        await batcher.stop()


if __name__ == "__main__":
    asyncio.run(serve())
