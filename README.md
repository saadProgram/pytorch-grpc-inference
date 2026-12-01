# Image Classification Inference Service with Optional Streaming Pipeline for Video Feeds

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet34-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-Slim%20CPU-005CED?logo=onnx&logoColor=white)
![gRPC](https://img.shields.io/badge/gRPC-Port%2050052-244C5A?logo=grpc&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ED?logo=docker&logoColor=white)
![Redpanda](https://img.shields.io/badge/Redpanda-Kafka%20API-E24329?logo=apachekafka&logoColor=white)

A PyTorch and ONNX Runtime image classification service with a gRPC API, server-side dynamic request micro-batching, multi-stage Docker containerization, and an optional Redpanda streaming pipeline.

## Features

- **PyTorch ResNet34 & ONNX Runtime** image classification backends (`INFERENCE_BACKEND`: `torchscript` default, `onnx` slim runtime, and `compile` hook)
- **Server-side dynamic micro-batching** via an `asyncio.Queue` worker (`MAX_BATCH_SIZE`, `MAX_BATCH_DELAY_MS`)
- **gRPC API** for concurrent image classification without breaking multi-image request payloads
- **Multi-stage Docker builds** with both a full PyTorch target (`torch`) and a lightweight ONNX-only target (`onnx-slim`, 624 MB)
- **CPU inference** by default, with optional GPU support (requires a CUDA base image and CUDA PyTorch wheels)
- **Redpanda streaming simulator** that reads a local video file and publishes frames for gRPC inference
- **Performance monitoring** with per-batch latency, wait time, and throughput logging
- **Load testing** capabilities via `load_test.py`

## Architecture & Request Lifecycle

The service supports both direct gRPC requests (`client.py` / `load_test.py`) and an asynchronous event-driven video ingestion pipeline via Redpanda.

```mermaid
flowchart LR
    subgraph Direct ["Direct gRPC Path"]
        Client["client.py / load_test.py<br/>(Images/cat.jpg)"]
    end

    subgraph Streaming ["Optional Streaming Pipeline"]
        Video["Video Feed<br/>(cat.mp4)"] --> Producer["producer.py"]
        Producer -->|"Publish Frames<br/>(Port 9092)"| Broker[("Redpanda Broker<br/>(Kafka API)")]
        Broker -->|"Consume Frames"| Consumer["consumer.py"]
    end

    subgraph Server ["gRPC Server (Port 50052)"]
        direction TB
        gRPC["InferenceService<br/>(Validate & Decode)"] --> Batcher["DynamicBatcher<br/>(asyncio.Queue, MAX_BATCH_SIZE / DELAY)"]
        Batcher -->|"asyncio.to_thread"| Model["InferenceBackend<br/>(TorchScript / ONNX Runtime)"]
        Model --> Logs["logs/inference.log<br/>(Batch & Latency Metrics)"]
    end

    Client <-->|"InferenceRequest (bytes)<br/>InferenceReply (uint32)"| gRPC
    Consumer <-->|"InferenceRequest (bytes)<br/>InferenceReply (uint32)"| gRPC
```

### Server Request Lifecycle

1. **Per-request pre-validation:** `InferenceService.inference` decodes `request.image` into PIL images before queueing so malformed payloads fail fast with `grpc.StatusCode.INVALID_ARGUMENT` without poisoning valid peers in the same batch.
2. **Empty probe fast-path:** Empty `InferenceRequest(image=[])` calls (used by Docker `HEALTHCHECK`) return `InferenceReply(pred=[])` immediately without entering the batch queue.
3. **Micro-batch accumulation:** `DynamicBatcher` pulls from an `asyncio.Queue`, drains immediately available requests via `get_nowait()`, and waits up to `MAX_BATCH_DELAY_MS` for additional arrivals until `MAX_BATCH_SIZE` images are packed. Multi-image requests (e.g., `client.py` sending 3 images) are kept intact, and oversized single requests (`> MAX_BATCH_SIZE`) are flushed immediately.
4. **Non-blocking forward pass & fan-out:** The flattened `[B, 3, 224, 224]` batch executes inside `asyncio.to_thread(runner.predict, ...)` so the `grpc.aio` event loop remains responsive, then predictions are sliced back to each awaiting caller's `Future`.

## Project Structure

```text
pytorch-grpc-inference/
├── inference_service/
│   ├── server.py
│   ├── inference.py
│   ├── export_onnx.py
│   └── inference.proto
├── streaming_simulator/
├── tests/
├── Images/
├── client.py
├── load_test.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-onnx.txt
└── README.md
```

## Quick Start

### Option A: Run With Docker Compose (Recommended)

Use `docker compose` to run either the lightweight **ONNX Slim** service or the **PyTorch/TorchScript** service on port `50052`:

```bash
# Start the slim ONNX Runtime service (default: MAX_BATCH_SIZE=8, MAX_BATCH_DELAY_MS=12)
docker compose up --build onnx-slim

# Or start the PyTorch/TorchScript service
docker compose up --build torch

# Override batching parameters for A/B testing
MAX_BATCH_SIZE=1 MAX_BATCH_DELAY_MS=0 docker compose up onnx-slim
```

Run the client and load test in a second terminal:

```bash
python client.py Images/cat.jpg
python load_test.py Images/cat.jpg --requests 100 --concurrency 20
```

### Option B: Run With Docker CLI

```bash
# Build and run the slim ONNX image
docker build --target onnx-slim -t ml-inference-server:onnx-slim .
docker run -p 50052:50052 ml-inference-server:onnx-slim

# Or build and run the default PyTorch/TorchScript image
docker build -t ml-inference-server .
docker run -p 50052:50052 ml-inference-server

# GPU (requires CUDA base image + CUDA PyTorch wheels; see GPU Support below)
docker run --gpus all -p 50052:50052 ml-inference-server
```

### Option C: Run Locally (Without Docker)

```bash
# 1. Install core dependencies
pip install -r requirements.txt

# 2. Start the gRPC inference server (Terminal 1)
python inference_service/server.py

# 3. Run client and load tests (Terminal 2)
python client.py Images/cat.jpg
python load_test.py Images/cat.jpg --requests 100 --concurrency 20
```

## Performance Benchmarks

Measured inside Docker (CPU-only) on an **8th Gen Intel Core i7 (4 cores / 8 threads, 16 GB RAM)** using `load_test.py` (`100` requests, `concurrency=20`, `batch_size=1` image per request):

| Configuration | Success Rate | Total Time | Throughput (`req/s` = `images/sec`) | Avg Latency | Min Latency | Max Latency |
|---|---:|---:|---:|---:|---:|---:|
| **TorchScript (`MAX_BATCH_SIZE=1`)** | 100/100 (100.0%) | 7.30s | **13.70 req/s** | 1112.11ms | 265.41ms | 1363.02ms |
| **TorchScript (`MAX_BATCH_SIZE=8`, `12ms`)** | 100/100 (100.0%) | 5.44s | **18.38 req/s** | 1013.54ms | 594.48ms | 1571.28ms |
| **ONNX Slim (`MAX_BATCH_SIZE=1`)** | 100/100 (100.0%) | 3.55s | **28.17 req/s** | 643.54ms | 71.35ms | 754.68ms |
| **ONNX Slim (`MAX_BATCH_SIZE=8`, `12ms`)** | 100/100 (100.0%) | 3.41s | **29.36 req/s** | 637.25ms | 300.77ms | 838.25ms |

**Engineering notes:**
- **Dispatcher amortization vs. CPU saturation:** Under TorchScript, micro-batching (`B=8`) boosts throughput by **+34.2%** (`13.70 -> 18.38 req/s`) by amortizing Python/TorchScript dispatch overhead across 8 frames. With ONNX Runtime, per-frame C++ dispatch is already minimal, so CPU compute saturates earlier (`28.17 -> 29.36 req/s`, **2.14x** over unbatched TorchScript).
- **Min-latency vs. throughput trade-off:** Batching trades higher `Min Latency` (early arrivals wait for peers or the `12ms` window, plus a larger `B=8` forward pass) for higher sustained throughput and lower average queueing delay under concurrency.

### Container Footprint

| Image Target | Disk Usage | Content Size | Notes |
|---|---:|---:|---|
| **PyTorch (`torch`, default)** | 9.34 GB | 3.21 GB | Full PyTorch/TorchScript runtime |
| **ONNX Runtime (`onnx-slim`)** | **624 MB** | **194 MB** | **93.3% disk reduction**; no `torch`/`torchvision` installed |

## Configuration

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `INFERENCE_BACKEND` | `torchscript` | Backend runner: `torchscript`, `onnx`, or `compile` (`MODEL_BACKEND` is also accepted as a fallback) |
| `ONNX_MODEL_PATH` | `models/resnet34.onnx` | Path to the exported ONNX model when `INFERENCE_BACKEND=onnx` |
| `MAX_BATCH_SIZE` | `8` | Maximum images per micro-batch (`<= 1` disables batching and flushes immediately) |
| `MAX_BATCH_DELAY_MS` | `12` | Maximum wait window in milliseconds to form a partial batch (`<= 0` flushes immediately) |
| `BATCH_LOG_LEVEL` | `INFO` | Log level for per-batch metrics (`INFO` or `DEBUG`) |

### Load Test Options

```bash
# Default: 50 requests, 10 concurrent
python load_test.py Images/cat.jpg

# Custom load
python load_test.py Images/cat.jpg --requests 100 --concurrency 20
```

## Streaming Pipeline (Optional Video File Simulation)

This pipeline reads frames from a video file (`streaming_simulator/video/cat.mp4`), publishes them to Redpanda, and classifies each frame through the gRPC inference server on `localhost:50052`.

**Prerequisites:** Keep the gRPC inference server running (`docker compose up onnx-slim` or `python inference_service/server.py`).

```bash
# 1. Start Redpanda Broker (Docker)
docker run -p 9092:9092 redpandadata/redpanda:latest redpanda start --smp 1

# 2. Install Streaming Dependencies & Create Topic
pip install -r streaming_simulator/requirements.txt
python streaming_simulator/create_topic.py

# 3. Start Consumer (Reads Frames & Calls gRPC Server)
python streaming_simulator/consumer.py --duration 60

# 4. Start Producer (Streams Video Frames into Redpanda)
python streaming_simulator/producer.py streaming_simulator/video/cat.mp4
```

## Logging

* **Server file:** `logs/inference.log` (project root locally, `/app/logs/inference.log` in container)
* **Per-batch log:** `Batch executed: num_requests=<N> batch_images=<B> wait_ms=<ms> infer_ms=<ms>`

## API Reference

**Endpoint:** `localhost:50052` | **Method:** `inference`

```protobuf
message InferenceRequest {
    repeated bytes image = 1;
}

message InferenceReply {
    repeated uint32 pred = 1;
}
```

## Development & Testing

```bash
# Run unit tests (DynamicBatcher + service fast-paths)
uv run python -m unittest discover -s tests -v

# Export ResNet34 to ONNX locally (validates B=1 and B=4 dynamic shapes)
python inference_service/export_onnx.py --output models/resnet34.onnx

# Regenerate gRPC stubs
cd inference_service
python -m grpc_tools.protoc --python_out=. --grpc_python_out=. inference.proto
```

### GPU Support

The default image uses CPU-only PyTorch (`python:3.12.8-slim` base). To enable GPU acceleration, switch the final stage base image to `nvidia/cuda:12.1.0-runtime-ubuntu22.04` and install CUDA PyTorch wheels (`torch+cu121`) in `requirements.txt`, then run with `--gpus all`.

## Credits

Thanks to:
https://medium.com/@chaisarfati/transform-your-microservice-architecture-with-grpc-b76c88f2b5a9
