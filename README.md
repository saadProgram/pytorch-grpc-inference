# Image Classification Inference Service with Optional Streaming Pipeline for Video Feeds

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet34-EE4C2C?logo=pytorch&logoColor=white)
![gRPC](https://img.shields.io/badge/gRPC-Port%2050052-244C5A?logo=grpc&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ED?logo=docker&logoColor=white)
![Redpanda](https://img.shields.io/badge/Redpanda-Kafka%20API-E24329?logo=apachekafka&logoColor=white)
[![Release v1.1.0](https://img.shields.io/badge/Release-v1.1.0-brightgreen)](https://github.com/saadProgram/pytorch-grpc-inference/releases/tag/v1.1.0)

A PyTorch image classification service with a gRPC API, Docker containerization, and an optional Redpanda streaming pipeline.

## Features

- **PyTorch ResNet34** image classification model
- **gRPC API** for fast inference requests
- **Docker containerization** with multi-stage builds
- **CPU inference** by default, with optional GPU support (requires a CUDA base image and CUDA PyTorch wheels)
- **TorchScript optimization** for faster inference
- **Pluggable inference backends** via `INFERENCE_BACKEND` (`torchscript` default, with `compile` and `onnx` hooks)
- **Redpanda streaming simulator** that reads a local video file and publishes frames for gRPC inference
- **Performance monitoring** with latency and throughput metrics
- **File logging** with timestamps
- **Load testing** capabilities


## Architecture

The service supports both direct synchronous gRPC requests (`client.py` / `load_test.py`) and an asynchronous event-driven video ingestion pipeline via Redpanda.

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

    subgraph Server ["Docker Container: ml-inference-server (Port 50052)"]
        direction TB
        gRPC["gRPC Server<br/>(inference_service/server.py)"] --> Model["TorchScript ResNet34<br/>(CPU / Optional CUDA)"]
        Model --> Logs["logs/inference.log<br/>(Latency & FPS Metrics)"]
    end

    Client -->|"InferenceRequest<br/>(repeated bytes image)"| gRPC
    Consumer -->|"InferenceRequest<br/>(repeated bytes image)"| gRPC
    gRPC -->|"InferenceReply<br/>(repeated uint32 pred)"| Client
    gRPC -->|"InferenceReply<br/>(repeated uint32 pred)"| Consumer

```

## Project Structure

```text
pytorch-grpc-inference/
├── inference_service/
├── streaming_simulator/
├── Images/
├── client.py
├── load_test.py
├── Dockerfile
├── requirements.txt
└── README.md

```

## Quick Start

Choose either **Local (Without Docker)** for fast local runs or **Docker** if you want containerized execution.

### Option A: Run Locally (Without Docker — Recommended for Fast Local Testing)

**1. Install core dependencies:**

```bash
pip install -r requirements.txt

```

**2. Start the gRPC inference server (Terminal 1):**

```bash
python inference_service/server.py

```

**3. Run client and load tests (Terminal 2):**

```bash
python client.py Images/cat.jpg
python load_test.py Images/cat.jpg --requests 100 --concurrency 20

```


### Option B: Run With Docker

**1. Build Docker Image:**
```bash
docker build -t ml-inference-server .
```

**2. Start ML Server (CPU default, or GPU if built with CUDA):**

```bash
# CPU (default)
docker run -p 50052:50052 ml-inference-server

# GPU (requires CUDA base image + CUDA PyTorch wheels; PLEASE SEE GPU Support below)
docker run --gpus all -p 50052:50052 ml-inference-server
```

**3. Test Image Inference:**

```bash
python client.py Images/cat.jpg
python load_test.py Images/cat.jpg --requests 100 --concurrency 20

```

## Streaming Pipeline (Optional Video File Simulation)

This pipeline reads frames from a video file (`streaming_simulator/video/cat.mp4`), publishes them to Redpanda, and classifies each frame through the gRPC inference server on `localhost:50052`.

**Prerequisites:** Keep the gRPC inference server running (`python inference_service/server.py` or the `ml-inference-server` container on port `50052`).

### 1. Start Redpanda Broker (Docker)

```bash
docker run -p 9092:9092 redpandadata/redpanda:latest redpanda start --smp 1

```

### 2. Install Streaming Dependencies & Create Topic

```bash
pip install -r streaming_simulator/requirements.txt
python streaming_simulator/create_topic.py

```

### 3. Start Consumer (Reads Frames & Calls gRPC Server)

```bash
# Run for 60 seconds
python streaming_simulator/consumer.py --duration 60

# Run endlessly
python streaming_simulator/consumer.py

```

### 4. Start Producer (Streams Video Frames into Redpanda)

Run with the bundled sample video (`streaming_simulator/video/cat.mp4`) or pass your own local video file path:

```bash
python streaming_simulator/producer.py streaming_simulator/video/cat.mp4

```


## Performance Metrics

The system tracks and logs:

* **Inference latency** per frame / request (milliseconds)
* **Throughput** (frames per second or requests per second)
* **Success rate** for requests (load test only)

## Configuration

### Consumer Duration Options

```bash
# Default: endless
python streaming_simulator/consumer.py

# 30 seconds
python streaming_simulator/consumer.py --duration 30

# 120 seconds
python streaming_simulator/consumer.py --duration 120

```

### Load Test Options

```bash
# Default: 50 requests, 10 concurrent
python load_test.py Images/cat.jpg

# Custom load
python load_test.py Images/cat.jpg --requests 200 --concurrency 50

```

## Docker Configuration

### Health Check

* **Interval**: 60 seconds
* **Timeout**: 10 seconds
* **Retries**: 3

### GPU Support

The default image uses CPU-only PyTorch (`python:3.12.8-slim` base). To enable GPU acceleration, switch the final stage base image to `nvidia/cuda:12.1.0-runtime-ubuntu22.04` and install CUDA PyTorch wheels (`torch+cu121`) in `requirements.txt`, then run with `--gpus all`.

## Logging

### Server Logs

* **File**: `logs/inference.log` (in the project root locally, or `/app/logs/inference.log` inside the container)
* **Console**: Real-time output
* **Format**: `YYYY-MM-DD HH:MM:SS,mmm - LEVEL - MESSAGE`

### Accessing Log Files

**Local runs (without Docker):**

* Read `logs/inference.log` directly in the repository root or watch console output in Terminal 1.

**Option 1: Mount logs directory to host (Docker)**

```bash
# Run container with volume mount
docker run -p 50052:50052 -v "$(pwd)/logs:/app/logs" ml-inference-server

# View logs on host (in new terminal)
tail -f logs/inference.log

```

**Option 2: Access logs inside container (Docker)**

```bash
# Get container ID
docker ps

# Access container shell
docker exec -it <container_id> bash

# View logs inside container
tail -f logs/inference.log

```

**Option 3: Copy logs from container (Docker)**

```bash
# Copy log file to host
docker cp <container_id>:/app/logs/inference.log ./inference.log

```

**Option 4: Use Docker logs (console output only)**

```bash
docker logs -f <container_id>

```

### Consumer Logs

* **Console**: Performance metrics with timestamps
* **Metrics**: Frame count, FPS, latency, predictions

## API Reference

### gRPC Service

**Endpoint**: `localhost:50052`

**Method**: `inference`

**Request**:

```protobuf
message InferenceRequest {
    repeated bytes image = 1;
}

```

**Response**:

```protobuf
message InferenceReply {
    repeated uint32 pred = 1;
}

```

## Dependencies

### Core Requirements

* Python 3.12+
* PyTorch (CPU default; optional CUDA wheels)
* gRPC
* OpenCV
* Pillow

### Streaming Requirements

* kafka-python
* Redpanda (Docker)

## Troubleshooting

### Common Issues

**1. Port already in use (`50052`)**

* If running locally, stop any existing `python inference_service/server.py` process on port `50052`.
* If running with Docker:

```bash
docker ps
docker stop <container_id>

```

**2. GPU not detected**

* Ensure NVIDIA Docker runtime is installed (or a CUDA-enabled PyTorch setup on a supported GPU).
* Run with `--gpus all` flag when using a CUDA-enabled Docker image.

**3. Redpanda connection failed**

* Check if Redpanda is running on `localhost:9092` (or skip the streaming pipeline if you only want core gRPC inference).
* Verify topic exists: `python streaming_simulator/create_topic.py`

**4. Consumer not processing frames**

* Check if producer sent frames first.
* Verify consumer offset: change `auto_offset_reset='earliest'`.

### Performance Optimization

1. **GPU**: Switch to a CUDA base image and CUDA PyTorch wheels, then run with `--gpus all`
2. **TorchScript**: Already enabled for faster inference
3. **Batch processing**: Send multiple images in single request
4. **Concurrent consumers**: Run multiple consumer instances

## Development

### Generate gRPC Code

```bash
cd inference_service
python -m grpc_tools.protoc --python_out=. --grpc_python_out=. inference.proto

```

### Add New Models

1. Update `inference.py` with new model
2. Rebuild Docker image (if using Docker)
3. Test with `load_test.py`

## Roadmap (v2)

Planned ML systems upgrades building on the `v1.1.0` pluggable backend architecture:

- **Full ONNX Runtime export & slim CPU image:** Export ResNet34 to `.onnx` and ship a lightweight CPU-only Docker image without heavy `torch` wheels.
- **`torch.compile()` GPU benchmarking:** Benchmark and tune `INFERENCE_BACKEND=compile` with CUDA wheels for GPU deployments.
- **Dynamic request batching:** Micro-batch concurrent single-frame gRPC requests on the server before running model forward passes.

## Credits

Thanks to:
https://medium.com/@chaisarfati/transform-your-microservice-architecture-with-grpc-b76c88f2b5a9