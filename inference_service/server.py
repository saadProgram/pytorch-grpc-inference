import asyncio
import signal
import sys
import os
from time import perf_counter

# Ensure inference_service/ is on the path whether run from repo root or inside container
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import grpc
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from inference import InferenceBackend, create_runner
import logging
from inference_pb2_grpc import InferenceServer, add_InferenceServerServicer_to_server
from inference_pb2 import InferenceRequest, InferenceReply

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


class InferenceService(InferenceServer):
    def __init__(self, runner: InferenceBackend) -> None:
        self._runner = runner

    def open_image(self, image: bytes) -> Image.Image:
        return Image.open(BytesIO(image))

    async def inference(self, request: InferenceRequest, context) -> InferenceReply:
        logging.info("[*] Received request")
        start = perf_counter()
        try:
            images = list(map(self.open_image, request.image))
            preds = self._runner.predict(images)
        except (UnidentifiedImageError, OSError) as e:
            logging.error("Invalid image data: %s", e)
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"Invalid image: {e}")
        except Exception as e:
            logging.exception("Inference failed")
            await context.abort(grpc.StatusCode.INTERNAL, f"Inference error: {e}")
        logging.info("[OK] Done in %.2fms", (perf_counter() - start) * 1000)
        return InferenceReply(pred=preds)


async def serve():
    runner = create_runner()
    logging.info("Using device: %s", runner.device)
    logging.info("Using backend: %s", runner.name)

    server = grpc.aio.server()
    add_InferenceServerServicer_to_server(InferenceService(runner), server)
    address = "[::]:50052"
    server.add_insecure_port(address)
    logging.info("[*] Starting server on %s", address)
    await server.start()

    # add_signal_handler is POSIX-only; falls back to KeyboardInterrupt on Windows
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


if __name__ == "__main__":
    asyncio.run(serve())
