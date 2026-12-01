"""Export ResNet34 to a self-contained ONNX model with dynamic batch size."""

import argparse
import os

import numpy as np
import onnxruntime as ort
import torch
from torchvision.models import ResNet34_Weights, resnet34

DEFAULT_OUTPUT_PATH = os.getenv("ONNX_MODEL_PATH", "models/resnet34.onnx")


def export_resnet34(output_path: str = DEFAULT_OUTPUT_PATH) -> str:
    """Export pretrained ResNet34 to ONNX and verify dynamic batch shapes."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1).eval()
    dummy_input = torch.randn(1, 3, 224, 224)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        dynamo=False,
    )
    print(f"Exported ONNX model to {output_path}", flush=True)

    verify_onnx(output_path)
    return output_path


def verify_onnx(model_path: str) -> None:
    """Smoke-check dynamic batching (B=1 and B=4) with ONNX Runtime."""
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    for batch_size in (1, 4):
        sample = np.random.randn(batch_size, 3, 224, 224).astype(np.float32)
        outputs = session.run(None, {input_name: sample})
        out_shape = outputs[0].shape
        if out_shape != (batch_size, 1000):
            raise RuntimeError(
                f"Unexpected ONNX output shape for B={batch_size}: {out_shape}"
            )
        print(f"Verified ONNX inference B={batch_size} -> shape {out_shape}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export ResNet34 to ONNX")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for exported .onnx model",
    )
    args = parser.parse_args()
    export_resnet34(args.output)
