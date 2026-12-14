"""Assignment 2 - build the final compressed EuroSAT model.

Final model: 64x64 input + low-rank (SVD) convolutions + INT8 via quantization-aware
training (QAT), starting from the provided dense ResNet-18.

Expected file in the working directory:
  eurosat_resnet18_dense_student_checkpoint.pt

Pipeline:
  1. Input reduction   fine-tune the dense model at 64x64 input
  2. Low-rank          split every 3x3 conv of layer1-4 into a 3x3 conv with r output
                       channels + a 1x1 conv (truncated SVD; r = 8/24/40-48/88-96 per
                       stage), then retrain
  3. QAT -> INT8       quantization-aware fine-tuning, then conversion to INT8
Distillation from the 224x224 original is used in steps 1-3 by default, as in the
reported runs; it showed no significant effect, so --no-distillation gives the same
model with 4-5x faster training.

Outputs (./final_model/):
  eurosat_lowrank_qat_int8.pt          TorchScript INT8 model (the compressed model)
  eurosat_lowrank_fp32.pt              FP32 low-rank model before quantization
  final_model_info.json                settings, ranks and measured metrics

Usage:
  python compress_eurosat_final.py                    # GPU recommended (~6 min on a T4)
  python compress_eurosat_final.py --backend qnnpack  # INT8 kernels for ARM (Raspberry Pi)
  python compress_eurosat_final.py --smoke            # 1-minute test on fake data
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import random
import statistics
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

for _cat in (UserWarning, DeprecationWarning, FutureWarning):
    warnings.filterwarnings("ignore", category=_cat)

# --------------------------------------------------------------------------- #
# Settings (all values used for the reported final model)
# --------------------------------------------------------------------------- #
CHECKPOINT_PATH = Path("eurosat_resnet18_dense_student_checkpoint.pt")
DATA_ROOT = Path("./data")
OUT_DIR = Path("./final_model")

INPUT_SIZE = 64          # reduced input size (original model: 224)
# Low-rank ranks per 3x3 conv (as used in the reported experiments; chosen so the
# compute matches 50% channel pruning: 37.1 MMAC at 64x64)
RANKS = {
    "layer1.0.conv1": 8,  "layer1.0.conv2": 8,  "layer1.1.conv1": 8,  "layer1.1.conv2": 8,
    "layer2.0.conv1": 24, "layer2.0.conv2": 24, "layer2.1.conv1": 24, "layer2.1.conv2": 24,
    "layer3.0.conv1": 40, "layer3.0.conv2": 48, "layer3.1.conv1": 48, "layer3.1.conv2": 48,
    "layer4.0.conv1": 88, "layer4.0.conv2": 96, "layer4.1.conv1": 96, "layer4.1.conv2": 96,
}
EPOCHS = 10              # stage 1 and stage 2
QAT_EPOCHS = 5           # stage 3; observers and BatchNorm frozen from epoch 4
BATCH_SIZE = 256
LR, QAT_LR = 0.02, 0.001
WEIGHT_DECAY = 5e-4
WARMUP_EPOCHS = 0.5
KD_TEMPERATURE, KD_ALPHA = 4.0, 0.7
CALIB_IMAGES = 2048
SEED = 42
NUM_CLASSES = 10


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Provided model (same checks as load_eurosat_dense_checkpoint.py)
# --------------------------------------------------------------------------- #
def load_checkpoint(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path.resolve()}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("format_version") != 1:
        raise RuntimeError(f"Unsupported checkpoint format: {ckpt.get('format_version')}")
    if ckpt["model"]["architecture"] != "resnet18":
        raise RuntimeError(f"Unexpected architecture: {ckpt['model']['architecture']}")
    return ckpt


def build_dense_model(ckpt: dict) -> nn.Module:
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, ckpt["model"]["num_classes"])
    model.load_state_dict(ckpt["model"]["state_dict"], strict=True)
    return model.eval()


# --------------------------------------------------------------------------- #
# Data: all images kept as uint8 tensors on the device (fast on Colab)
# --------------------------------------------------------------------------- #
class EuroSATTensors:
    """EuroSAT images (64x64) and the checkpoint's split, held on the device.
    Augmentation (flips, rotation +-15 deg) and normalization run on the device."""

    def __init__(self, ckpt: dict, device: torch.device, smoke: bool = False):
        info = ckpt["dataset"]
        self.device = device
        self.classes = list(info["classes"])
        self.mean = torch.tensor(info["normalization"]["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(info["normalization"]["std"], device=device).view(1, 3, 1, 1)
        if smoke:
            g = torch.Generator().manual_seed(0)
            images = torch.randint(0, 256, (400, 3, 64, 64), dtype=torch.uint8, generator=g)
            labels = torch.randint(0, NUM_CLASSES, (400,), generator=g)
            split = {"train_indices": list(range(256)), "val_indices": list(range(256, 320)),
                     "test_indices": list(range(320, 384))}
        else:
            images, labels = self._load_eurosat()
            split = ckpt["split"]
        self.images, self.labels = images.to(device), labels.to(device)
        if max(max(split[f"{p}_indices"]) for p in ("train", "val", "test")) >= len(labels):
            raise RuntimeError("Stored split indices do not fit the downloaded EuroSAT dataset.")
        self.idx = {p: torch.tensor(split[f"{p}_indices"], device=device) for p in ("train", "val", "test")}

    def _load_eurosat(self) -> tuple[torch.Tensor, torch.Tensor]:
        cache = DATA_ROOT / "eurosat_uint8_64.pt"
        if cache.exists():
            blob = torch.load(cache)
            if blob["classes"] == self.classes:
                return blob["images"], blob["labels"]
        from torchvision import datasets
        ds = datasets.EuroSAT(root=DATA_ROOT, download=True)
        if list(ds.classes) != self.classes:
            raise RuntimeError(f"EuroSAT class order does not match the checkpoint: {ds.classes}")
        images = torch.empty((len(ds), 3, 64, 64), dtype=torch.uint8)
        labels = torch.empty(len(ds), dtype=torch.long)
        for i in range(len(ds)):
            img, y = ds[i]
            img = img.convert("RGB")
            if img.size != (64, 64):
                img = img.resize((64, 64))
            images[i] = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)
            labels[i] = y
        torch.save({"images": images, "labels": labels, "classes": self.classes}, cache)
        return images, labels

    @staticmethod
    def _augment(x: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        x = torch.where((torch.rand(n, device=x.device) < 0.5).view(-1, 1, 1, 1), x.flip(-1), x)
        x = torch.where((torch.rand(n, device=x.device) < 0.5).view(-1, 1, 1, 1), x.flip(-2), x)
        ang = (torch.rand(n, device=x.device) * 30 - 15) * math.pi / 180
        cos, sin, zero = ang.cos(), ang.sin(), torch.zeros_like(ang)
        theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def batches(self, part: str, size: int, train: bool = False, batch_size: int = BATCH_SIZE,
                out_device: torch.device | None = None, limit: int | None = None):
        idx = self.idx[part]
        if train:
            idx = idx[torch.randperm(len(idx), device=idx.device)]
        if limit is not None:
            idx = idx[:limit]
        for s in range(0, len(idx), batch_size):
            b = idx[s:s + batch_size]
            x = self.images[b].float().div_(255)
            if train:
                x = self._augment(x)
            x = (x - self.mean) / self.std
            if size != 64:
                x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
            y = self.labels[b]
            if out_device is not None and out_device != self.device:
                x, y = x.to(out_device), y.to(out_device)
            yield x, y


# --------------------------------------------------------------------------- #
# Low-rank decomposition
# --------------------------------------------------------------------------- #
def lowrank_decompose(model: nn.Module, ranks: dict[str, int]) -> nn.Module:
    """Replace each listed 3x3 conv (Co x Ci x 3 x 3) by a 3x3 conv to r channels and a
    1x1 conv back to Co channels, using a truncated SVD of the reshaped weight
    W (Co x Ci*9) ~ U_r S_r V_r^T. The stem conv, 1x1 shortcut convs and the classifier
    are kept unchanged."""
    model = copy.deepcopy(model).cpu().eval()
    for name, r in ranks.items():
        conv = model.get_submodule(name)
        w = conv.weight.data
        co, ci, kh, kw = w.shape
        u, s, vh = torch.linalg.svd(w.reshape(co, -1), full_matrices=False)
        sq = s[:r].sqrt()
        first = nn.Conv2d(ci, r, (kh, kw), stride=conv.stride, padding=conv.padding,
                          dilation=conv.dilation, bias=False)
        first.weight.data = (sq[:, None] * vh[:r]).reshape(r, ci, kh, kw).contiguous()
        second = nn.Conv2d(r, co, 1, bias=conv.bias is not None)
        second.weight.data = (u[:, :r] * sq[None]).reshape(co, r, 1, 1).contiguous()
        if conv.bias is not None:
            second.bias.data = conv.bias.data.clone()
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[1], nn.Sequential(first, second))
    return model


# --------------------------------------------------------------------------- #
# Training, evaluation, quantization
# --------------------------------------------------------------------------- #
def kd_loss(s_logits, t_logits, y, T: float = KD_TEMPERATURE, alpha: float = KD_ALPHA):
    soft = F.kl_div(F.log_softmax(s_logits / T, 1), F.softmax(t_logits / T, 1), reduction="batchmean") * T * T
    return alpha * soft + (1 - alpha) * F.cross_entropy(s_logits, y)


def evaluate(model: nn.Module, data: EuroSATTensors, part: str, device: torch.device) -> dict:
    model.eval().to(device)  # move BEFORE inference mode, so the weights stay trainable
    preds, labels = [], []
    with torch.inference_mode():
        for x, y in data.batches(part, INPUT_SIZE, out_device=device):
            preds.append(model(x).argmax(1).cpu())
            labels.append(y.cpu())
    p, t = torch.cat(preds), torch.cat(labels)
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    cm.index_put_((t, p), torch.ones_like(t), accumulate=True)
    tp = cm.diag().float()
    f1 = (2 * tp / (cm.sum(0) + cm.sum(1)).clamp(min=1).float()).mean().item()
    return {"acc": (p == t).float().mean().item(), "macro_f1": f1}


def train(model: nn.Module, teacher: nn.Module | None, data: EuroSATTensors, epochs: int, lr: float,
          amp: bool, teacher_size: int, stage: str, qat_freeze_epoch: int | None = None) -> nn.Module:
    """SGD (Nesterov), warm-up + cosine. Distillation if a teacher is given, else labels only.
    Keeps the epoch with the best validation accuracy."""
    device = data.device
    model._apply(lambda t: t.clone() if t.is_inference() else t)
    model.to(device)
    if teacher is not None:
        teacher.to(device).eval()
    amp = amp and device.type == "cuda"
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=WEIGHT_DECAY)
    steps = math.ceil(len(data.idx["train"]) / BATCH_SIZE)
    total, warm = max(epochs * steps, 1), int(WARMUP_EPOCHS * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best_acc, best_state = -1.0, copy.deepcopy(model.state_dict())
    for epoch in range(epochs):
        if qat_freeze_epoch is not None and epoch == qat_freeze_epoch:
            model.apply(torch.ao.quantization.disable_observer)
            model.apply(torch.ao.nn.intrinsic.qat.freeze_bn_stats)
        model.train()
        t0 = time.time()
        for x, y in data.batches("train", INPUT_SIZE, train=True):
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher(F.interpolate(x, size=(teacher_size, teacher_size),
                                                         mode="bilinear", align_corners=False))
                    loss = kd_loss(logits.float(), t_logits.float(), y)
                else:
                    loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        val = evaluate(model, data, "val", device)["acc"]
        print(f"  [{stage}] epoch {epoch + 1:2d}/{epochs}  val_acc={val * 100:.2f}%  ({time.time() - t0:.0f}s)")
        if val > best_acc:
            best_acc, best_state = val, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


@torch.no_grad()
def count_macs(model: nn.Module, size: int) -> float:
    m = copy.deepcopy(model).cpu().eval()
    macs = 0

    def hook(mod, inp, out):
        nonlocal macs
        if isinstance(mod, nn.Conv2d):
            macs += out.numel() * mod.kernel_size[0] * mod.kernel_size[1] * (mod.in_channels // mod.groups)
        elif isinstance(mod, nn.Linear):
            macs += out.numel() * mod.in_features

    hooks = [x.register_forward_hook(hook) for x in m.modules() if isinstance(x, (nn.Conv2d, nn.Linear))]
    m(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    return macs / 1e6


def cpu_latency_ms(model: nn.Module, size: int, runs: int = 100) -> float:
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 3, size, size)
    times = []
    with torch.inference_mode():
        for _ in range(10):
            m(x)
        for _ in range(runs):
            t0 = time.perf_counter()
            m(x)
            times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


# --------------------------------------------------------------------------- #
# Main pipeline
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-distillation", action="store_true", help="train with labels only (4-5x faster)")
    parser.add_argument("--backend", default="x86", choices=["x86", "fbgemm", "qnnpack"],
                        help="INT8 kernels: x86 for PCs, qnnpack for ARM (Raspberry Pi)")
    parser.add_argument("--smoke", action="store_true", help="quick end-to-end test on fake data")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    epochs, qat_epochs = (1, 1) if args.smoke else (EPOCHS, QAT_EPOCHS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ckpt = load_checkpoint(CHECKPOINT_PATH)
    dense = build_dense_model(ckpt)
    teacher_size = 96 if args.smoke else ckpt["dataset"]["image_size"]
    teacher = None if args.no_distillation else dense
    data = EuroSATTensors(ckpt, device, smoke=args.smoke)
    print(f"Device: {device} | distillation: {teacher is not None} | INT8 backend: {args.backend}")
    print("Split sizes:", {k: len(v) for k, v in data.idx.items()})

    # 1) input reduction: fine-tune at 64x64
    print("Stage 1: fine-tune at 64x64")
    model = train(copy.deepcopy(dense), teacher, data, epochs, LR, True, teacher_size, "64x64")

    # 2) low-rank decomposition + recovery
    print("Stage 2: low-rank decomposition of the 16 3x3 convs (ranks 8 / 24 / 40-48 / 88-96)")
    model = lowrank_decompose(model, RANKS)
    model = train(model, teacher, data, epochs, LR, True, teacher_size, "low-rank")
    fp32_metrics = evaluate(model, data, "test", device)
    torch.save(copy.deepcopy(model).cpu(), OUT_DIR / "eurosat_lowrank_fp32.pt")

    # 3) QAT -> INT8
    print(f"Stage 3: quantization-aware training ({qat_epochs} epochs) and INT8 conversion")
    from torch.ao.quantization import get_default_qat_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx
    torch.backends.quantized.engine = args.backend
    example = (torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE),)
    prepared = prepare_qat_fx(copy.deepcopy(model).cpu().train(),
                              get_default_qat_qconfig_mapping(args.backend), example)
    prepared = train(prepared, teacher, data, qat_epochs, QAT_LR, False, teacher_size, "QAT",
                     qat_freeze_epoch=max(1, int(qat_epochs * 0.6)))
    int8 = convert_fx(copy.deepcopy(prepared).cpu().eval())

    # evaluate and save
    cpu = torch.device("cpu")
    test = evaluate(int8, data, "test", cpu)
    with torch.inference_mode():
        scripted = torch.jit.trace(int8, example)
    model_path = OUT_DIR / "eurosat_lowrank_qat_int8.pt"
    torch.jit.save(scripted, str(model_path))

    buf = io.BytesIO()
    torch.save(int8.state_dict(), buf)
    params = sum(p.numel() for p in model.parameters())
    dense_params = sum(p.numel() for p in dense.parameters())
    info = {
        "model": "ResNet-18, 64x64 input + low-rank (SVD) + INT8 via QAT",
        "file": model_path.name,
        "int8_backend": args.backend,
        "input_size": INPUT_SIZE,
        "normalization": ckpt["dataset"]["normalization"],
        "classes": data.classes,
        "settings": {"ranks": RANKS, "epochs": epochs, "qat_epochs": qat_epochs,
                     "batch_size": BATCH_SIZE, "lr": LR, "qat_lr": QAT_LR, "weight_decay": WEIGHT_DECAY,
                     "distillation": teacher is not None, "kd_temperature": KD_TEMPERATURE,
                     "kd_alpha": KD_ALPHA, "seed": SEED, "device": str(device), "smoke_test": args.smoke},
        "metrics": {
            "test_accuracy_int8": round(test["acc"] * 100, 2),
            "test_macro_f1_int8": round(test["macro_f1"] * 100, 2),
            "test_accuracy_fp32_before_qat": round(fp32_metrics["acc"] * 100, 2),
            "params": params, "params_original": dense_params,
            "mmac_per_image": round(count_macs(model, INPUT_SIZE), 1),
            "mmac_original": round(count_macs(dense, ckpt["dataset"]["image_size"]), 1),
            "int8_weights_mb": round(params / 1024 ** 2, 2),
            "int8_file_mb": round(model_path.stat().st_size / 1024 ** 2, 2),
            "cpu_latency_ms_batch1": round(cpu_latency_ms(int8, INPUT_SIZE, 10 if args.smoke else 100), 2),
            "est_latency_ms_raspberry_pi5": round(count_macs(model, INPUT_SIZE) * 2 / 20, 2),  # 20 GOPS
        },
    }
    (OUT_DIR / "final_model_info.json").write_text(json.dumps(info, indent=2))

    m = info["metrics"]
    print("\nFinal compressed model")
    print(f"  test accuracy (INT8): {m['test_accuracy_int8']:.2f}%   macro-F1: {m['test_macro_f1_int8']:.2f}")
    print(f"  compute: {m['mmac_per_image']} MMAC (original {m['mmac_original']})")
    print(f"  parameters: {params:,} (original {dense_params:,})   INT8 weights: {m['int8_weights_mb']} MB")
    print(f"  CPU latency (batch 1): {m['cpu_latency_ms_batch1']} ms   Raspberry Pi 5 estimate: "
          f"{m['est_latency_ms_raspberry_pi5']} ms")
    print(f"  saved: {model_path}  and  {OUT_DIR / 'final_model_info.json'}")


if __name__ == "__main__":
    main()
