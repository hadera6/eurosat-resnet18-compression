"""Load and evaluate the final compressed EuroSAT model.

Counterpart of load_eurosat_dense_checkpoint.py for the compressed model.

Expected files in the working directory:
  eurosat_resnet18_dense_student_checkpoint.pt      (provided: dataset info and split)
  final_model/eurosat_lowrank_qat_int8.pt           (from compress_eurosat_final.py)
  final_model/final_model_info.json

This reconstructs:
  model, test_loader, classes, info
and reports test accuracy, model size and CPU latency at batch size 1.
EuroSAT itself is downloaded by torchvision if it is not already present.
"""
import json
import statistics
import time
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

for _cat in (UserWarning, DeprecationWarning, FutureWarning):
    warnings.filterwarnings("ignore", category=_cat)

DENSE_CHECKPOINT_PATH = Path("eurosat_resnet18_dense_student_checkpoint.pt")
MODEL_PATH = Path("final_model/eurosat_lowrank_qat_int8.pt")
INFO_PATH = Path("final_model/final_model_info.json")
DATA_ROOT = Path("./data")
BATCH_SIZE = 64
NUM_WORKERS = 2

for path in (DENSE_CHECKPOINT_PATH, MODEL_PATH, INFO_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path.resolve()}")

info = json.loads(INFO_PATH.read_text())
checkpoint = torch.load(DENSE_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
if checkpoint.get("format_version") != 1:
    raise RuntimeError(f"Unsupported checkpoint format: {checkpoint.get('format_version')}")

# INT8 models run on the CPU with the kernel backend they were converted for.
backend = info["int8_backend"]
if backend not in torch.backends.quantized.supported_engines:
    raise RuntimeError(f"INT8 backend '{backend}' is not available on this machine; "
                       f"rebuild the model with --backend {torch.backends.quantized.supported_engines}")
torch.backends.quantized.engine = backend
model = torch.jit.load(str(MODEL_PATH), map_location="cpu").eval()

data_info = checkpoint["dataset"]
classes = list(data_info["classes"])
if classes != info["classes"]:
    raise RuntimeError("Class order of the compressed model does not match the checkpoint.")
image_size = info["input_size"]  # 64: the reduced input size of the compressed model

eval_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=data_info["normalization"]["mean"], std=data_info["normalization"]["std"]),
])
eval_full = datasets.EuroSAT(root=DATA_ROOT, download=True, transform=eval_transform)
if list(eval_full.classes) != classes:
    raise RuntimeError(f"EuroSAT class order does not match the checkpoint: {eval_full.classes}")
test_dataset = Subset(eval_full, checkpoint["split"]["test_indices"])
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# Test accuracy
correct = total = 0
with torch.inference_mode():
    for x, y in test_loader:
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()

# CPU latency at batch size 1
torch.set_num_threads(4)
x1 = torch.randn(1, 3, image_size, image_size)
times = []
with torch.inference_mode():
    for _ in range(10):
        model(x1)
    for _ in range(100):
        t0 = time.perf_counter()
        model(x1)
        times.append((time.perf_counter() - t0) * 1000)

print("Compressed EuroSAT model loaded successfully.")
print("Model:", info["model"])
print("Classes:", classes)
print(f"Test images: {total}")
print(f"Test accuracy: {100 * correct / total:.2f}%")
print(f"Compute: {info['metrics']['mmac_per_image']} MMAC per image "
      f"(original {info['metrics']['mmac_original']})")
print(f"Model file: {MODEL_PATH.stat().st_size / 1024 ** 2:.2f} MB")
print(f"CPU latency, batch 1: {statistics.median(times):.2f} ms")
