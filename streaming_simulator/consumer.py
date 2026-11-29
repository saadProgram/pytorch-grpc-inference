import asyncio
import time
import sys
import os
from io import BytesIO
from kafka import KafkaConsumer
import grpc
import logging
from pprint import pformat

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'inference_service'))

from inference_pb2 import InferenceRequest, InferenceReply
from inference_pb2_grpc import InferenceServerStub

logging.basicConfig(level=logging.INFO)


class PerformanceTracker:
    def __init__(self, duration=None):
        self.start_time = time.time()
        self.frame_count = 0
        self.total_inference_time = 0
        self.duration = duration

    def log_frame(self, inference_time, predictions):
        self.frame_count += 1
        self.total_inference_time += inference_time

        elapsed = time.time() - self.start_time
        fps = self.frame_count / elapsed
        avg_latency = self.total_inference_time / self.frame_count * 1000

        logging.info(
            f"Frame {self.frame_count}: {inference_time*1000:.2f}ms | "
            f"Pred: {list(predictions)} | FPS: {fps:.2f} | Avg latency: {avg_latency:.2f}ms"
        )

        if self.duration and elapsed >= self.duration:
            self.print_summary()
            return True
        return False

    def print_summary(self):
        elapsed = time.time() - self.start_time
        avg_fps = self.frame_count / elapsed
        avg_latency = self.total_inference_time / self.frame_count * 1000

        print("\n" + "="*50)
        print(f"{self.duration or 'Endless'}-SECOND PERFORMANCE SUMMARY")
        print("="*50)
        print(f"Total frames processed: {self.frame_count}")
        print(f"Average throughput: {avg_fps:.2f} FPS")
        print(f"Average inference latency: {avg_latency:.2f}ms")
        print(f"Total runtime: {elapsed:.2f}s")
        print("="*50)


async def process_frame(stub, frame_bytes):
    start = time.perf_counter()
    res = await stub.inference(InferenceRequest(image=[frame_bytes]))
    return res.pred, time.perf_counter() - start


async def video_consumer(duration=None):
    consumer = KafkaConsumer(
        'video_frames',
        bootstrap_servers=['localhost:9092'],
        value_deserializer=lambda x: x,
        auto_offset_reset='earliest'
    )
    tracker = PerformanceTracker(duration)
    logging.info("Consumer started, waiting for frames...")

    async with grpc.aio.insecure_channel("localhost:50052") as channel:
        stub = InferenceServerStub(channel)
        try:
            for message in consumer:
                predictions, inference_time = await process_frame(stub, message.value)
                if tracker.log_frame(inference_time, predictions):
                    break
        except KeyboardInterrupt:
            logging.info("Consumer stopped")
        finally:
            consumer.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Video frame consumer')
    parser.add_argument('--duration', type=int, help='Duration in seconds (default: endless)')
    args = parser.parse_args()

    asyncio.run(video_consumer(args.duration))
