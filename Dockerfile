FROM python:3.12.8-slim AS torch-builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM python:3.12.8-slim AS onnx-exporter
WORKDIR /app
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch torchvision onnx onnxruntime
COPY inference_service/export_onnx.py ./inference_service/export_onnx.py
RUN python inference_service/export_onnx.py --output /app/models/resnet34.onnx

FROM python:3.12.8-slim AS onnx-builder
WORKDIR /app
COPY requirements-onnx.txt .
RUN pip install --no-cache-dir -r requirements-onnx.txt

FROM python:3.12.8-slim AS onnx-slim
WORKDIR /app
COPY --from=onnx-builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=onnx-builder /usr/local/bin /usr/local/bin
COPY --from=onnx-exporter /app/models/ /app/models/
COPY inference_service/ ./inference_service/
COPY client.py load_test.py ./
COPY Images/ ./Images/

RUN mkdir -p logs

ENV INFERENCE_BACKEND=onnx
ENV ONNX_MODEL_PATH=/app/models/resnet34.onnx

EXPOSE 50052
HEALTHCHECK --interval=60s --timeout=10s --retries=3 \
    CMD python -c "\
import sys; sys.path.insert(0, '/app/inference_service'); \
import grpc; \
from inference_pb2_grpc import InferenceServerStub; \
from inference_pb2 import InferenceRequest; \
channel = grpc.insecure_channel('localhost:50052'); \
stub = InferenceServerStub(channel); \
stub.inference(InferenceRequest(image=[]), timeout=5); \
channel.close()" || exit 1

CMD ["python", "inference_service/server.py"]

FROM python:3.12.8-slim AS torch
WORKDIR /app
COPY --from=torch-builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=torch-builder /usr/local/bin /usr/local/bin
COPY inference_service/ ./inference_service/
COPY client.py load_test.py ./
COPY Images/ ./Images/

RUN mkdir -p logs

EXPOSE 50052
HEALTHCHECK --interval=60s --timeout=10s --retries=3 \
    CMD python -c "\
import sys; sys.path.insert(0, '/app/inference_service'); \
import grpc; \
from inference_pb2_grpc import InferenceServerStub; \
from inference_pb2 import InferenceRequest; \
channel = grpc.insecure_channel('localhost:50052'); \
stub = InferenceServerStub(channel); \
stub.inference(InferenceRequest(image=[]), timeout=5); \
channel.close()" || exit 1

CMD ["python", "inference_service/server.py"]
