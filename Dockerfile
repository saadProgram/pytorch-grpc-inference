FROM python:3.12.8-slim AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM python:3.12.8-slim
WORKDIR /app
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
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
