# inference.py
from abc import ABC, abstractmethod
import os
from typing import Dict, List, Optional, Type

from PIL import Image

DEFAULT_BACKEND = "torchscript"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class InferenceBackend(ABC):
    """Abstract runner interface for image classification backends."""

    name: str
    device: str

    @abstractmethod
    def predict(self, images: List[Image.Image]) -> List[int]:
        """Run classification on a batch of PIL images and return class IDs."""


class _BaseTorchResNetBackend(InferenceBackend):
    """Shared PyTorch ResNet34 setup and batched inference runner."""

    def __init__(self) -> None:
        import torch
        import torchvision.transforms as T
        from torchvision.models import ResNet34_Weights, resnet34

        self._torch = torch
        self._preprocess = T.Compose(
            [
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(
                    mean=list(IMAGENET_MEAN),
                    std=list(IMAGENET_STD),
                ),
            ]
        )

        # Auto-detect GPU/CPU device
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = str(self._device)
        print(f"Using device: {self._device}", flush=True)

        base_model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1).eval()
        self.model = self._prepare_model(base_model)

    @abstractmethod
    def _prepare_model(self, model):
        """Apply backend-specific compilation/scripting and device placement."""

    def predict(self, images: List[Image.Image]) -> List[int]:
        if not images:
            return []
        with self._torch.no_grad():
            batch = self._torch.stack([self._preprocess(image.convert("RGB")) for image in images])
            batch = batch.to(self._device)
            logits = self.model(batch)
            return logits.argmax(dim=1).tolist()


class TorchScriptBackend(_BaseTorchResNetBackend):
    """Default v1.0.0 TorchScript ResNet34 backend."""

    name = "torchscript"

    def _prepare_model(self, model):
        scripted = self._torch.jit.script(model)
        return scripted.to(self._device)


class TorchCompileBackend(_BaseTorchResNetBackend):
    """PyTorch 2 torch.compile() ResNet34 backend (v2 GPU/CUDA target)."""

    name = "compile"

    def _prepare_model(self, model):
        return self._torch.compile(model.to(self._device))


class OnnxRuntimeBackend(InferenceBackend):
    """ONNX Runtime ResNet34 backend hook (v2 slimmer CPU/CUDA runtime)."""

    name = "onnx"

    def __init__(self, model_path: Optional[str] = None) -> None:
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "INFERENCE_BACKEND='onnx' requires 'onnxruntime' and 'numpy' "
                "(scheduled for v2). Install onnxruntime and set ONNX_MODEL_PATH."
            ) from exc

        resolved_path = model_path or os.getenv("ONNX_MODEL_PATH", "models/resnet34.onnx")
        if not os.path.isfile(resolved_path):
            raise FileNotFoundError(
                f"ONNX model file not found at '{resolved_path}'. "
                "Export ResNet34 to ONNX or set ONNX_MODEL_PATH."
            )

        available = set(ort.get_available_providers())
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        self._np = np
        self._session = ort.InferenceSession(resolved_path, providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        active_providers = self._session.get_providers()
        self.device = "cuda" if "CUDAExecutionProvider" in active_providers else "cpu"

    def _preprocess_batch(self, images: List[Image.Image]):
        np = self._np
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        arrays = []
        for image in images:
            resized = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            arr = (arr - mean) / std
            arrays.append(np.transpose(arr, (2, 0, 1)))
        return np.stack(arrays, axis=0)

    def predict(self, images: List[Image.Image]) -> List[int]:
        if not images:
            return []
        batch = self._preprocess_batch(images)
        logits = self._session.run(None, {self._input_name: batch})[0]
        return logits.argmax(axis=1).tolist()


BACKENDS: Dict[str, Type[InferenceBackend]] = {
    "torchscript": TorchScriptBackend,
    "compile": TorchCompileBackend,
    "onnx": OnnxRuntimeBackend,
}

_default_runner: Optional[InferenceBackend] = None


def create_runner(backend: Optional[str] = None) -> InferenceBackend:
    """Instantiate an inference backend selected via argument, INFERENCE_BACKEND, or MODEL_BACKEND."""
    raw = (
        backend
        if backend is not None
        else (os.getenv("INFERENCE_BACKEND") or os.getenv("MODEL_BACKEND") or DEFAULT_BACKEND)
    )
    selected = raw.strip().lower() or DEFAULT_BACKEND
    backend_cls = BACKENDS.get(selected)
    if backend_cls is None:
        supported = ", ".join(sorted(BACKENDS))
        raise ValueError(
            f"Unsupported INFERENCE_BACKEND '{selected}'. Choose from: {supported}"
        )
    return backend_cls()


def get_runner() -> InferenceBackend:
    """Return a lazily initialized default inference runner."""
    global _default_runner
    if _default_runner is None:
        _default_runner = create_runner()
    return _default_runner


def inference(images: List[Image.Image]) -> List[int]:
    """Run image classification using the configured default backend."""
    return get_runner().predict(images)


if __name__ == "__main__":
    image = Image.open("Images/cat.jpg")
    print(inference([image]))
