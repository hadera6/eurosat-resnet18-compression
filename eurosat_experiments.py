"""Assignment 2 - EuroSAT model compression: filter experiments (Colab, GPU).

Runs the 12 filter experiments on the provided dense ResNet-18 and collects every
piece of evidence needed to choose candidate models later.

  E01  dense ResNet-18, 224, FP32                       baseline
  E02  E01 + INT8 PTQ                                    1
  E03  fine-tuned at 64x64, cross-entropy only           6
  E04  fine-tuned at 96x96, cross-entropy only           6 (other resolution)
  E05  fine-tuned at 64x64 with distillation             6 + 3      <- reused checkpoint
  E06  E05 + INT8 PTQ                                    6 + 3 + 1
  E07  E05 pruned 50%, recovered with CE only, INT8      6 + 2 + 1  (no distillation)
  E08  E05 pruned 30%, recovered with KD, INT8           6 + 3 + 2 + 1
  E09  E05 pruned 50%, recovered with KD, INT8           6 + 3 + 2 + 1
  E10  E05 pruned 70%, recovered with KD, INT8           6 + 3 + 2 + 1
  E11  E05 low-rank (SVD) at the MACs of E09, KD, INT8   6 + 3 + 5 + 1
  E12  QAT instead of PTQ on one of E08-E11              6 + 3 + 2/5 + QAT

Extra ablations (second run, need the saved models of the first run):
  E13  E12 without any distillation (from E03, CE recovery, CE QAT)   6 + 5 + QAT
  E14  QAT on E08 (30% pruning)                                       6 + 3 + 2 + QAT
  E15  E08 and E12 repeated with seeds 43 and 44 (-> seeds.csv)
  E16  30% pruning without any distillation (from E03)                6 + 2 + 1
  E17  low-rank at E08's MACs (~68 MMAC), KD, PTQ and QAT             6 + 3 + 5 + 1/QAT
  E18  96x96 input with KD, low-rank (E11's ranks), PTQ and QAT       6 + 3 + 5 + 1/QAT
  E19  50% pruning with 20 instead of 10 recovery epochs              6 + 3 + 2 + 1

Final checks, labels only (distillation showed no significant effect):
  E20  64x64 + 30% pruning + QAT without distillation (vs E14)        6 + 2 + QAT
  E21  96x96 + 30% pruning + QAT                                      6 (96) + 2 + QAT
  E22  96x96 + low-rank + QAT                                         6 (96) + 5 + QAT
  E23  64x64 + 50% pruning + QAT (vs low-rank at equal compute)       6 + 2 + QAT

Final model (built separately by compress_eurosat_final.py):
  64x64 + low-rank + QAT, as in E12 (37 MMAC, 2.4 MB, 96.9% over 4 runs)

Speed settings: whole dataset kept in GPU memory (augmentation on the GPU), mixed
precision (AMP) training, batch size 256, 10 epochs, E06-E11 reuse E05.

Outputs (in --out-dir, default ./results):
  results.csv / results.json   one row per model: accuracy, macro-F1, params, size,
                               MMAC, peak activation memory, CPU latency, estimates
  per_class_accuracy.csv       accuracy of every class for every model
  ablation.csv                 effect of each component (pairwise comparisons)
  hardware_check.csv           every model x every device, pass/fail per constraint
  training_history.json        loss and validation accuracy per epoch
  plots/                       trade-off, training curves, ablation, confusion matrices
  models/                      saved models (TorchScript INT8 + FP32 checkpoints)
  config.json                  every setting + environment, for reproducibility

Usage:
  python eurosat_experiments.py                         # all 12 experiments
  python eurosat_experiments.py --experiments 1 5 6 9   # a subset (results are merged)
  python eurosat_experiments.py --smoke                 # quick test on fake data
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import math
import os
import platform
import random
import statistics
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

for _cat in (UserWarning, DeprecationWarning, FutureWarning):
    warnings.filterwarnings("ignore", category=_cat)
log = logging.getLogger("eurosat")

NUM_CLASSES = 10
NATIVE_SIZE = 64  # EuroSAT images are 64x64 RGB

# Hardware from the assignment sheet (design values, not manufacturer peaks).
DEVICES = {
    "MAX78000": {"weight_mem_kb": 442, "ram_mb": None, "gops": 2, "mmac_budget": 50,
                 "precision": {"fp32": "no", "int8": "no"}, "runtime_overhead_mb": 0},
    "RaspberryPi5": {"weight_mem_kb": 8 * 1024 * 1024, "ram_mb": 8192, "gops": 20, "mmac_budget": 500,
                     "precision": {"fp32": "yes", "int8": "runtime-dependent"}, "runtime_overhead_mb": 300},
    "JetsonOrinNano": {"weight_mem_kb": 8 * 1024 * 1024, "ram_mb": 8192, "gops": 2000, "mmac_budget": 50000,
                       "precision": {"fp32": "yes", "int8": "yes"}, "runtime_overhead_mb": 300},
}
MAX_LATENCY_MS = 50.0


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    checkpoint: str = "eurosat_resnet18_dense_student_checkpoint.pt"
    data_root: str = "./data"
    out_dir: str = "./results"
    experiments: list[int] = field(default_factory=lambda: list(range(1, 13)))
    small_size: int = 64
    mid_size: int = 96
    epochs: int = 10
    epochs_qat: int = 5
    batch_size: int = 256
    lr: float = 0.02
    lr_qat: float = 0.001
    weight_decay: float = 5e-4
    warmup_epochs: float = 0.5
    kd_temperature: float = 4.0
    kd_alpha: float = 0.7
    amp: bool = True
    calib_images: int = 2048
    quant_backend: str = "x86"          # "qnnpack" for ARM (Raspberry Pi)
    qat_source: str = "auto"            # auto, E08, E09, E10 or E11
    repeat_seeds: list[int] = field(default_factory=lambda: [43, 44])  # E15: extra seeds for E08/E12
    latency_threads: int = 4            # Raspberry Pi 5 has 4 cores
    latency_runs: int = 100
    seed: int = 42
    smoke: bool = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Data: whole dataset as a uint8 tensor in GPU memory
# --------------------------------------------------------------------------- #
class GPUData:
    """Holds all EuroSAT images (uint8, 64x64) on the training device. Batches are
    augmented, normalized and resized on the device, so no CPU data loading is
    needed after the first load."""

    def __init__(self, ckpt: dict, cfg: Config, device: torch.device):
        info = ckpt["dataset"]
        self.cfg, self.device = cfg, device
        self.classes = list(info["classes"])
        self.mean = torch.tensor(info["normalization"]["mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(info["normalization"]["std"], device=device).view(1, 3, 1, 1)
        images, labels = self._load(cfg)
        self.images, self.labels = images.to(device), labels.to(device)
        split = ckpt["split"]
        if cfg.smoke:
            split = {"train_indices": list(range(256)), "val_indices": list(range(256, 320)),
                     "test_indices": list(range(320, 384))}
        if max(max(split[f"{p}_indices"]) for p in ("train", "val", "test")) >= len(self.labels):
            raise RuntimeError("Stored split indices do not fit the dataset.")
        self.idx = {p: torch.tensor(split[f"{p}_indices"], device=device) for p in ("train", "val", "test")}
        log.info("Data on %s: %d images, split %s", device, len(self.labels),
                 {k: len(v) for k, v in self.idx.items()})

    def _load(self, cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
        if cfg.smoke:
            g = torch.Generator().manual_seed(0)
            return (torch.randint(0, 256, (400, 3, NATIVE_SIZE, NATIVE_SIZE), dtype=torch.uint8, generator=g),
                    torch.randint(0, NUM_CLASSES, (400,), generator=g))
        cache = Path(cfg.data_root) / "eurosat_uint8_64.pt"
        if cache.exists():
            blob = torch.load(cache)
            if blob["classes"] == self.classes:
                return blob["images"], blob["labels"]
        from torchvision import datasets
        ds = datasets.EuroSAT(root=cfg.data_root, download=True)
        if list(ds.classes) != self.classes:
            raise RuntimeError(f"Class order mismatch: {ds.classes} vs {self.classes}")
        log.info("Decoding %d EuroSAT images once (cached afterwards)...", len(ds))
        images = torch.empty((len(ds), 3, NATIVE_SIZE, NATIVE_SIZE), dtype=torch.uint8)
        labels = torch.empty(len(ds), dtype=torch.long)
        for i in range(len(ds)):
            img, y = ds[i]
            img = img.convert("RGB")
            if img.size != (NATIVE_SIZE, NATIVE_SIZE):
                img = img.resize((NATIVE_SIZE, NATIVE_SIZE))
            images[i] = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)
            labels[i] = y
        torch.save({"images": images, "labels": labels, "classes": self.classes}, cache)
        return images, labels

    @staticmethod
    def _augment(x: torch.Tensor) -> torch.Tensor:
        """Random horizontal/vertical flip and rotation in [-15, 15] degrees, per image,
        on [0,1] images (zero fill, as torchvision's RandomRotation)."""
        n = x.size(0)
        hflip = torch.rand(n, device=x.device) < 0.5
        x = torch.where(hflip.view(-1, 1, 1, 1), x.flip(-1), x)
        vflip = torch.rand(n, device=x.device) < 0.5
        x = torch.where(vflip.view(-1, 1, 1, 1), x.flip(-2), x)
        ang = (torch.rand(n, device=x.device) * 30 - 15) * math.pi / 180
        cos, sin = ang.cos(), ang.sin()
        theta = torch.stack([torch.stack([cos, -sin, torch.zeros_like(cos)], 1),
                             torch.stack([sin, cos, torch.zeros_like(cos)], 1)], 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def _prepare(self, idx: torch.Tensor, size: int, augment: bool) -> torch.Tensor:
        x = self.images[idx].float().div_(255)
        if augment:
            x = self._augment(x)
        x = (x - self.mean) / self.std
        if size != NATIVE_SIZE:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        return x

    def batches(self, part: str, size: int, train: bool = False, batch_size: int | None = None,
                out_device: torch.device | None = None, limit: int | None = None):
        """Yield (images, labels). train=True shuffles and augments."""
        idx = self.idx[part]
        if train:
            idx = idx[torch.randperm(len(idx), device=idx.device)]
        if limit is not None:
            idx = idx[:limit]
        bs = batch_size or self.cfg.batch_size
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            x, y = self._prepare(b, size, train), self.labels[b]
            if out_device is not None and out_device != self.device:
                x, y = x.to(out_device), y.to(out_device)
            yield x, y

    def num_batches(self, part: str) -> int:
        return math.ceil(len(self.idx[part]) / self.cfg.batch_size)


# --------------------------------------------------------------------------- #
# Models and compression techniques
# --------------------------------------------------------------------------- #
def load_checkpoint(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p.resolve()}")
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    if ckpt.get("format_version") != 1 or ckpt["model"]["architecture"] != "resnet18":
        raise RuntimeError("Unexpected checkpoint format or architecture.")
    return ckpt


def build_dense(ckpt: dict) -> nn.Module:
    m = resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, ckpt["model"]["num_classes"])
    m.load_state_dict(ckpt["model"]["state_dict"], strict=True)
    return m.eval()


def prune_channels(model: nn.Module, ratio: float, size: int) -> nn.Module:
    """Structured channel pruning (L2 group magnitude, one-shot, DepGraph keeps residual
    connections consistent, channels rounded to multiples of 8, classifier kept)."""
    import torch_pruning as tp
    m = copy.deepcopy(model).cpu().eval()
    pruner = tp.pruner.MetaPruner(m, example_inputs=torch.zeros(1, 3, size, size),
                                  importance=tp.importance.GroupMagnitudeImportance(p=2),
                                  pruning_ratio=ratio, ignored_layers=[m.fc], round_to=8)
    pruner.step()
    return m


def _round8(v: float) -> int:
    return max(8, int(round(v / 8)) * 8)


def _conv_output_hw(model: nn.Module, size: int) -> dict[str, int]:
    hw = {}
    hooks = [m.register_forward_hook(lambda mod, i, o, n=n: hw.__setitem__(n, o.shape[-1] * o.shape[-2]))
             for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    return hw


def _lowrank_targets(model: nn.Module) -> list[tuple[str, nn.Conv2d]]:
    """3x3 convolutions inside the residual stages (stem, 1x1 shortcuts and fc kept)."""
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3) and m.groups == 1 and n.startswith("layer")]


def _rank_for(conv: nn.Conv2d, factor: float) -> int | None:
    co, ci, kh, kw = conv.weight.shape
    k = ci * kh * kw
    r = _round8(co * k / (factor * (k + co)))
    return r if r * (k + co) < co * k and r < min(co, k) else None


def lowrank_decompose(model: nn.Module, target_mmac: float, size: int) -> tuple[nn.Module, float]:
    """Replace each 3x3 conv (Co x Ci x 3 x 3) by a 3x3 conv to r channels followed by a
    1x1 conv to Co channels, from a truncated SVD of the reshaped weight. One global
    compression factor is found by bisection so that total MACs match target_mmac."""
    m = copy.deepcopy(model).cpu().eval()
    hw = _conv_output_hw(m, size)
    targets = _lowrank_targets(m)
    target_names = {n for n, _ in targets}
    fixed = 0.0
    for n, c in m.named_modules():
        if isinstance(c, nn.Conv2d) and n not in target_names:
            fixed += hw[n] * c.out_channels * c.in_channels // c.groups * c.kernel_size[0] * c.kernel_size[1]
        elif isinstance(c, nn.Linear):
            fixed += c.in_features * c.out_features

    def total_macs(f: float) -> float:
        tot = fixed
        for n, c in targets:
            co, ci, kh, kw = c.weight.shape
            r = _rank_for(c, f)
            tot += hw[n] * (r * (ci * kh * kw + co) if r else co * ci * kh * kw)
        return tot / 1e6

    lo, hi = 1.0, 200.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if total_macs(mid) > target_mmac else (lo, mid)
    factor = hi

    for name, conv in targets:
        r = _rank_for(conv, factor)
        if r is None:
            continue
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
        parent = m.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[1], nn.Sequential(first, second))
    return m, factor


def quantize_ptq(model: nn.Module, data: GPUData, size: int, cfg: Config) -> nn.Module:
    """Post-training static INT8 (FX graph mode, per-channel weights, Conv+BN+ReLU fused),
    calibrated on training images."""
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    torch.backends.quantized.engine = cfg.quant_backend
    m = copy.deepcopy(model).cpu().eval()
    prepared = prepare_fx(m, get_default_qconfig_mapping(cfg.quant_backend), (torch.zeros(1, 3, size, size),))
    limit = 64 if cfg.smoke else cfg.calib_images
    with torch.inference_mode():
        for x, _ in data.batches("train", size, batch_size=128, out_device=torch.device("cpu"), limit=limit):
            prepared(x)
    return convert_fx(prepared)


def prepare_qat(model: nn.Module, size: int, cfg: Config) -> nn.Module:
    from torch.ao.quantization import get_default_qat_qconfig_mapping
    from torch.ao.quantization.quantize_fx import prepare_qat_fx
    torch.backends.quantized.engine = cfg.quant_backend
    m = copy.deepcopy(model).cpu().train()
    return prepare_qat_fx(m, get_default_qat_qconfig_mapping(cfg.quant_backend), (torch.zeros(1, 3, size, size),))


def convert_qat(prepared: nn.Module) -> nn.Module:
    from torch.ao.quantization.quantize_fx import convert_fx
    return convert_fx(copy.deepcopy(prepared).cpu().eval())


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def kd_loss(s_logits, t_logits, y, T: float, alpha: float):
    soft = F.kl_div(F.log_softmax(s_logits / T, 1), F.softmax(t_logits / T, 1), reduction="batchmean") * T * T
    return alpha * soft + (1 - alpha) * F.cross_entropy(s_logits, y)


def train_model(model: nn.Module, teacher: nn.Module | None, data: GPUData, size: int, epochs: int,
                lr: float, cfg: Config, teacher_size: int, amp: bool,
                qat_freeze_epoch: int | None = None) -> tuple[nn.Module, list[dict]]:
    """SGD (Nesterov) with linear warm-up and cosine decay. With a teacher, the loss is
    knowledge distillation (the teacher sees the same augmented batch at its own
    resolution); without, plain cross-entropy. Keeps the best epoch by val accuracy."""
    device = data.device
    # safety net: turn any inference tensors (read-only) back into normal, trainable tensors
    model._apply(lambda t: t.clone() if t.is_inference() else t)
    model.to(device)
    if teacher is not None:
        teacher.to(device).eval()
    amp = amp and device.type == "cuda"
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=cfg.weight_decay)
    steps_per_epoch = data.num_batches("train")
    total, warm = max(epochs * steps_per_epoch, 1), int(cfg.warmup_epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best_acc, best_state, history = -1.0, copy.deepcopy(model.state_dict()), []

    for epoch in range(epochs):
        if qat_freeze_epoch is not None and epoch == qat_freeze_epoch:
            model.apply(torch.ao.quantization.disable_observer)
            model.apply(torch.ao.nn.intrinsic.qat.freeze_bn_stats)
        model.train()
        t0, run_loss, seen = time.time(), 0.0, 0
        for x, y in data.batches("train", size, train=True):
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        xt = x if teacher_size == size else F.interpolate(
                            x, size=(teacher_size, teacher_size), mode="bilinear", align_corners=False)
                        t_logits = teacher(xt)
                    loss = kd_loss(logits.float(), t_logits.float(), y, cfg.kd_temperature, cfg.kd_alpha)
                else:
                    loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * x.size(0)
            seen += x.size(0)
        val = evaluate(model, data, "val", size, device)["acc"]
        history.append({"epoch": epoch + 1, "loss": run_loss / seen, "val_acc": val * 100,
                        "seconds": round(time.time() - t0, 1)})
        log.info("    epoch %2d/%d  loss=%.4f  val_acc=%.2f%%  (%.0fs)", epoch + 1, epochs,
                 run_loss / seen, val * 100, time.time() - t0)
        if val > best_acc:
            best_acc, best_state = val, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), history


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def evaluate(model: nn.Module, data: GPUData, part: str, size: int, device: torch.device) -> dict:
    """Accuracy, macro-F1, per-class accuracy and confusion matrix.
    The model is moved BEFORE entering inference mode: moving it inside would turn its
    weights into inference tensors that can no longer be trained."""
    model.eval().to(device)
    preds, labels = [], []
    with torch.inference_mode():
        for x, y in data.batches(part, size, out_device=device):
            preds.append(model(x).argmax(1).cpu())
            labels.append(y.cpu())
    p, t = torch.cat(preds), torch.cat(labels)
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    cm.index_put_((t, p), torch.ones_like(t), accumulate=True)
    tp = cm.diag().float()
    f1 = (2 * tp / (cm.sum(0) + cm.sum(1)).clamp(min=1).float()).mean().item()
    per_class = (tp / cm.sum(1).clamp(min=1).float()).tolist()
    return {"acc": (p == t).float().mean().item(), "f1": f1, "per_class": per_class, "cm": cm.numpy()}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def serialized_kb(model: nn.Module) -> float:
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1024


@torch.no_grad()
def profile(model: nn.Module, size: int, bytes_per_value: int) -> tuple[float, float]:
    """MACs per image (conv + linear) and peak activation memory (largest input+output
    pair of a single layer), measured on the float model."""
    m = copy.deepcopy(model).cpu().eval()
    macs, peak = 0, 0

    def hook(mod, inp, out):
        nonlocal macs, peak
        if isinstance(mod, nn.Conv2d):
            macs += out.numel() * mod.kernel_size[0] * mod.kernel_size[1] * (mod.in_channels // mod.groups)
        elif isinstance(mod, nn.Linear):
            macs += out.numel() * mod.in_features
        peak = max(peak, inp[0].numel() + out.numel())

    kinds = (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d, nn.AdaptiveAvgPool2d)
    hooks = [x.register_forward_hook(hook) for x in m.modules() if isinstance(x, kinds)]
    m(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    return macs / 1e6, peak * bytes_per_value / 1024


def cpu_latency_ms(model: nn.Module, size: int, cfg: Config) -> tuple[float, int]:
    """Median CPU latency at batch size 1. Measured on a copy so the original model
    stays on its device and trainable."""
    threads = min(cfg.latency_threads, os.cpu_count() or 1)
    torch.set_num_threads(threads)
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 3, size, size)
    times = []
    with torch.inference_mode():
        for _ in range(10):
            m(x)
        for _ in range(10 if cfg.smoke else cfg.latency_runs):
            t0 = time.perf_counter()
            m(x)
            times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), threads


# --------------------------------------------------------------------------- #
# Results store, reporting and plots
# --------------------------------------------------------------------------- #
class Store:
    """Keeps results on disk so subsets of experiments can be run and merged later."""

    def __init__(self, out: Path):
        self.out = out
        for sub in ("models", "plots", "plots/confusion"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        self.rows: dict[str, dict] = self._read("results.json", {})
        self.history: dict[str, list] = self._read("training_history.json", {})

    def _read(self, name: str, default):
        p = self.out / name
        return json.loads(p.read_text()) if p.exists() else default

    def save(self) -> None:
        (self.out / "results.json").write_text(json.dumps(self.rows, indent=2))
        (self.out / "training_history.json").write_text(json.dumps(self.history, indent=2))


def measure(store: Store, data: GPUData, cfg: Config, *, exp: str, name: str, methods: str,
            model: nn.Module, float_ref: nn.Module, size: int, precision: str,
            train_seconds: float = 0.0, notes: str = "") -> dict:
    device = torch.device("cpu") if precision == "int8" else data.device
    test = evaluate(model, data, "test", size, device)
    val = evaluate(model, data, "val", size, device)
    bpv = 1 if precision == "int8" else 4
    mmac, peak_kb = profile(float_ref, size, bpv)
    params = count_params(float_ref)
    latency, threads = cpu_latency_ms(model, size, cfg)
    row = {
        "exp": exp, "name": name, "methods": methods, "input_size": size, "precision": precision,
        "val_acc": round(val["acc"] * 100, 2), "test_acc": round(test["acc"] * 100, 2),
        "macro_f1": round(test["f1"] * 100, 2), "params": params,
        "weights_kb": round(params * bpv / 1024, 1), "file_kb": round(serialized_kb(model), 1),
        "mmac": round(mmac, 1), "peak_act_kb": round(peak_kb, 1),
        "cpu_latency_ms": round(latency, 2), "cpu_threads": threads,
        **{f"est_ms_{d}": round(mmac * 2 / spec["gops"], 2) for d, spec in DEVICES.items()},
        "train_seconds": round(train_seconds, 1),
        "per_class_acc": [round(a * 100, 2) for a in test["per_class"]], "notes": notes,
    }
    store.rows[name] = row
    np.save(store.out / "plots" / "confusion" / f"{name}.npy", test["cm"])
    plot_confusion(test["cm"], data.classes, name, store.out / "plots" / "confusion" / f"{name}.png")
    store.save()
    log.info("  %-28s test=%6.2f%%  val=%6.2f%%  %8.1f MMAC  %9.1f KB  cpu=%7.2f ms",
             name, row["test_acc"], row["val_acc"], row["mmac"], row["file_kb"], row["cpu_latency_ms"])
    return row


def hardware_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        for dev, spec in DEVICES.items():
            prec = spec["precision"].get(r["precision"], "no")
            storage_ok = r["weights_kb"] <= spec["weight_mem_kb"]
            need_mb = (r["weights_kb"] + r["peak_act_kb"] + 3 * r["input_size"] ** 2 * 4 / 1024) / 1024 \
                + spec["runtime_overhead_mb"]
            ram_ok = None if spec["ram_mb"] is None else need_mb <= spec["ram_mb"]
            mac_ok = r["mmac"] <= spec["mmac_budget"]
            est = r["mmac"] * 2 / spec["gops"]
            lat_ok = est <= MAX_LATENCY_MS
            prec_ok = prec != "no"
            checks = [storage_ok, mac_ok, lat_ok, prec_ok] + ([ram_ok] if ram_ok is not None else [])
            out.append({
                "model": r["name"], "device": dev, "precision": r["precision"],
                "weights_kb": r["weights_kb"], "weight_limit_kb": spec["weight_mem_kb"], "storage_ok": storage_ok,
                "ram_needed_mb": round(need_mb, 2), "ram_limit_mb": spec["ram_mb"] or "n/a",
                "ram_ok": "n/a" if ram_ok is None else ram_ok,
                "mmac": r["mmac"], "mmac_budget": spec["mmac_budget"], "mac_ok": mac_ok,
                "est_latency_ms": round(est, 2), "latency_ok": lat_ok,
                "precision_support": prec, "precision_ok": prec_ok, "PASS": all(checks),
            })
    return out


ABLATIONS = [  # (what is measured, from, to)
    ("1: INT8 PTQ on the original (224)", "E01_dense224_fp32", "E02_dense224_int8"),
    ("6: 224 -> 64 (CE only)", "E01_dense224_fp32", "E03_res64_ce_fp32"),
    ("6: 64 vs 96 resolution", "E03_res64_ce_fp32", "E04_res96_ce_fp32"),
    ("3: distillation at 64", "E03_res64_ce_fp32", "E05_res64_kd_fp32"),
    ("1: INT8 PTQ at 64", "E05_res64_kd_fp32", "E06_res64_kd_int8"),
    ("3: distillation during pruning recovery (50%)", "E07_prune50_ce_int8", "E09_prune50_kd_int8"),
    ("2: prune 30%", "E06_res64_kd_int8", "E08_prune30_kd_int8"),
    ("2: prune 50%", "E06_res64_kd_int8", "E09_prune50_kd_int8"),
    ("2: prune 70%", "E06_res64_kd_int8", "E10_prune70_kd_int8"),
    ("5 vs 2: low-rank vs pruning at equal MACs", "E09_prune50_kd_int8", "E11_lowrank_kd_int8"),
    # second run (E13-E19)
    ("3: distillation in the final recipe (low-rank + QAT)", "E13_qat_lowrank_ce_int8", "E12_qat_lowrank_kd_int8"),
    ("3: distillation in low-rank + PTQ", "E13_lowrank_ce_int8", "E11_lowrank_kd_int8"),
    ("3: distillation in 30% pruning", "E16_prune30_ce_int8", "E08_prune30_kd_int8"),
    ("QAT vs PTQ on 30% pruning", "E08_prune30_kd_int8", "E14_qat_prune30_kd_int8"),
    ("5 vs 2: low-rank vs pruning at E08's MACs (PTQ)", "E08_prune30_kd_int8", "E17_lowrank68_kd_int8"),
    ("5 vs 2: low-rank vs pruning at E08's MACs (QAT)", "E14_qat_prune30_kd_int8", "E17_qat_lowrank68_kd_int8"),
    ("6: 96 vs 64 input for low-rank + QAT", "E12_qat_lowrank_kd_int8", "E18_qat_res96_lowrank_kd_int8"),
    ("training length: 20 vs 10 epochs (50% pruning)", "E09_prune50_kd_int8", "E19_prune50_kd_20ep_int8"),
    # final checks (E20-E23)
    ("3: distillation in 30% pruning + QAT", "E20_qat_prune30_ce_int8", "E14_qat_prune30_kd_int8"),
    ("5 vs 2 at ~38 MMAC, QAT, labels only", "E23_qat_prune50_ce_int8", "E13_qat_lowrank_ce_int8"),
    ("6: 96 vs 64 input, 30% pruning + QAT", "E20_qat_prune30_ce_int8", "E21_qat_res96_prune30_ce_int8"),
    ("6: 96 vs 64 input, low-rank + QAT", "E13_qat_lowrank_ce_int8", "E22_qat_res96_lowrank_ce_int8"),
]

SEED_GROUPS = {  # candidate -> (run with seed 42, prefix of the repeats in E15)
    "E08 prune 30% + PTQ": ("E08_prune30_kd_int8", "E15_prune30_kd_s"),
    "E12 low-rank + QAT": ("E12_qat_lowrank_kd_int8", "E15_qat_lowrank_kd_s"),
}


def seed_rows(store: Store) -> list[dict]:
    """Mean and spread of test accuracy over seeds for the two top candidates."""
    out = []
    for label, (first, prefix) in SEED_GROUPS.items():
        runs = [store.rows[first]] if first in store.rows else []
        runs += [r for n, r in sorted(store.rows.items()) if n.startswith(prefix)]
        if len(runs) < 2:
            continue
        accs = [r["test_acc"] for r in runs]
        out.append({"candidate": label, "runs": len(accs), "test_accs": " / ".join(f"{a:.2f}" for a in accs),
                     "mean": round(statistics.mean(accs), 2), "std": round(statistics.stdev(accs), 2),
                     "min": min(accs), "max": max(accs), "mmac": runs[0]["mmac"],
                     "weights_kb": runs[0]["weights_kb"]})
    return out


def ablation_rows(store: Store) -> list[dict]:
    rows, r = [], store.rows
    pairs = list(ABLATIONS)
    qat = [n for n in r if n.startswith("E12_")]
    if qat:
        pairs.append(("QAT vs PTQ", r[qat[0]]["notes"].split("source=")[-1].split(";")[0], qat[0]))
    for label, a, b in pairs:
        if a in r and b in r:
            rows.append({"component": label, "from": a, "to": b,
                         "delta_test_acc": round(r[b]["test_acc"] - r[a]["test_acc"], 2),
                         "delta_macro_f1": round(r[b]["macro_f1"] - r[a]["macro_f1"], 2),
                         "mmac_reduction_x": round(r[a]["mmac"] / max(r[b]["mmac"], 1e-9), 2),
                         "size_reduction_x": round(r[a]["file_kb"] / max(r[b]["file_kb"], 1e-9), 2),
                         "cpu_speedup_x": round(r[a]["cpu_latency_ms"] / max(r[b]["cpu_latency_ms"], 1e-9), 2)})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_confusion(cm: np.ndarray, classes: list[str], title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_reports(store: Store, classes: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401  (log-axis labels)

    rows = sorted(store.rows.values(), key=lambda r: r["name"])
    if not rows:
        return
    flat = [{k: v for k, v in r.items() if k != "per_class_acc"} for r in rows]
    write_csv(store.out / "results.csv", flat)
    write_csv(store.out / "per_class_accuracy.csv",
              [{"model": r["name"], **dict(zip(classes, r["per_class_acc"]))} for r in rows])
    write_csv(store.out / "hardware_check.csv", hardware_rows(rows))
    abl = ablation_rows(store)
    write_csv(store.out / "ablation.csv", abl)
    write_csv(store.out / "seeds.csv", seed_rows(store))

    # 1) accuracy vs efficiency
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, key, label in [(axes[0], "mmac", "MACs per image (millions, log)"),
                           (axes[1], "weights_kb", "Weight memory (KB, log)"),
                           (axes[2], "cpu_latency_ms", "Measured CPU latency, batch 1 (ms, log)")]:
        for prec, marker, color in [("fp32", "o", "#2a6fdb"), ("int8", "s", "#e0702a")]:
            pts = [r for r in rows if r["precision"] == prec]
            ax.scatter([r[key] for r in pts], [r["test_acc"] for r in pts], marker=marker,
                       color=color, label=prec.upper(), s=45, zorder=3)
            for r in pts:
                ax.annotate(r["exp"], (r[key], r["test_acc"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(label)
        ax.set_ylabel("Test accuracy (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
    for budget, dev in [(50, "MAX78000"), (500, "Raspberry Pi 5")]:
        axes[0].axvline(budget, ls="--", color="grey", lw=1)
        axes[0].annotate(f"{dev} budget", (budget, 0.02), xycoords=("data", "axes fraction"),
                         rotation=90, fontsize=7, color="grey")
    axes[1].axvline(442, ls="--", color="grey", lw=1)
    axes[1].annotate("MAX78000 weight memory", (442, 0.02), xycoords=("data", "axes fraction"),
                     rotation=90, fontsize=7, color="grey")
    axes[2].axvline(MAX_LATENCY_MS, ls="--", color="grey", lw=1)
    axes[2].annotate("50 ms limit", (MAX_LATENCY_MS, 0.02), xycoords=("data", "axes fraction"),
                     rotation=90, fontsize=7, color="grey")
    fig.suptitle("Accuracy vs. efficiency of all variants (labels = experiment id)")
    fig.tight_layout()
    fig.savefig(store.out / "plots" / "tradeoff.png", dpi=150)
    plt.close(fig)

    # 2) training curves
    if store.history:
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, hist in sorted(store.history.items()):
            ax.plot([h["epoch"] for h in hist], [h["val_acc"] for h in hist], marker=".", label=name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation accuracy (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_title("Training curves")
        fig.tight_layout()
        fig.savefig(store.out / "plots" / "training_curves.png", dpi=150)
        plt.close(fig)

    # 3) ablation
    if abl:
        fig, ax = plt.subplots(figsize=(9, 0.5 * len(abl) + 1.5))
        vals = [a["delta_test_acc"] for a in abl]
        ax.barh([a["component"] for a in abl], vals, color=["#1b7f3b" if v >= 0 else "#b02a2a" for v in vals])
        for i, a in enumerate(abl):
            ax.annotate(f"{a['delta_test_acc']:+.2f} pp, {a['mmac_reduction_x']}x MACs",
                        (a["delta_test_acc"], i), fontsize=7, xytext=(3, -3), textcoords="offset points")
        ax.axvline(0, color="black", lw=0.8)
        ax.invert_yaxis()
        ax.set_xlabel("Change in test accuracy (percentage points)")
        ax.set_title("Ablation: effect of each component")
        fig.tight_layout()
        fig.savefig(store.out / "plots" / "ablation.png", dpi=150)
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
class Runner:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        set_seed(cfg.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.ckpt = load_checkpoint(cfg.checkpoint)
        self.teacher = build_dense(self.ckpt)
        self.full = 96 if cfg.smoke else self.ckpt["dataset"]["image_size"]
        self.small, self.mid = cfg.small_size, cfg.mid_size
        if cfg.smoke:
            cfg.epochs, cfg.epochs_qat, cfg.latency_runs = 1, 1, 10
        self.out = Path(cfg.out_dir)
        self.store = Store(self.out)
        self.models = self.out / "models"
        self.data = GPUData(self.ckpt, cfg, self.device)
        self.write_config()

    def write_config(self) -> None:
        env = {"torch": torch.__version__, "python": platform.python_version(),
               "device": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu",
               "cpu_count": os.cpu_count(), "teacher_input": self.full}
        (self.out / "config.json").write_text(json.dumps({"config": asdict(self.cfg), "environment": env,
                                                          "devices": DEVICES}, indent=2))

    # helpers ------------------------------------------------------------- #
    def _train(self, name: str, model: nn.Module, size: int, kd: bool, epochs: int | None = None,
               lr: float | None = None, amp: bool | None = None, qat_freeze: int | None = None,
               seed: int | None = None):
        set_seed(self.cfg.seed if seed is None else seed)
        t0 = time.time()
        model, hist = train_model(model, self.teacher if kd else None, self.data, size,
                                  epochs or self.cfg.epochs, lr or self.cfg.lr, self.cfg, self.full,
                                  self.cfg.amp if amp is None else amp, qat_freeze)
        self.store.history[name] = hist
        return model, time.time() - t0

    def _save_float(self, model: nn.Module, name: str) -> None:
        torch.save(copy.deepcopy(model).cpu(), self.models / f"{name}.pt")

    def _load_float(self, name: str, needed_by: str) -> nn.Module:
        p = self.models / f"{name}.pt"
        if not p.exists():
            raise RuntimeError(f"{needed_by} needs {name}; run that experiment first.")
        return torch.load(p, map_location="cpu", weights_only=False).eval()

    def _save_int8(self, q: nn.Module, size: int, name: str) -> None:
        q = q.cpu().eval()
        with torch.inference_mode():
            traced = torch.jit.trace(q, torch.zeros(1, 3, size, size))
        torch.jit.save(traced, str(self.models / f"{name}.pt"))

    def _int8(self, exp: str, name: str, methods: str, fp32: nn.Module, size: int, notes: str = "") -> None:
        q = quantize_ptq(fp32, self.data, size, self.cfg)
        measure(self.store, self.data, self.cfg, exp=exp, name=name, methods=methods, model=q,
                float_ref=fp32, size=size, precision="int8", notes=notes or f"PTQ static {self.cfg.quant_backend}")
        self._save_int8(q, size, name)

    def _prune_exp(self, exp: str, ratio: float, kd: bool, base_name: str = "E05_res64_kd_fp32",
                   epochs: int | None = None, suffix: str = "") -> None:
        tag = f"prune{int(ratio * 100)}_{'kd' if kd else 'ce'}{suffix}"
        base = self._load_float(base_name, exp)
        pruned = prune_channels(base, ratio, self.small)
        before = evaluate(pruned, self.data, "val", self.small, self.device)["acc"] * 100
        log.info("  val accuracy right after pruning (no recovery): %.2f%%", before)
        pruned, secs = self._train(f"{exp}_{tag}", pruned, self.small, kd=kd, epochs=epochs)
        methods = "6+3+2" if kd else "6+2"
        measure(self.store, self.data, self.cfg, exp=exp, name=f"{exp}_{tag}_fp32", methods=methods,
                model=pruned, float_ref=pruned, size=self.small, precision="fp32", train_seconds=secs,
                notes=f"ratio={ratio}; base={base_name}; recovery={'KD' if kd else 'CE'}, "
                      f"{epochs or self.cfg.epochs} epochs; val right after pruning={before:.2f}%")
        self._save_float(pruned, f"{exp}_{tag}_fp32")
        self._int8(exp, f"{exp}_{tag}_int8", methods + "+1", pruned, self.small)

    def _qat(self, exp: str, name: str, methods: str, fp32: nn.Module, size: int, kd: bool,
             seed: int | None = None, notes: str = "", save: bool = True) -> None:
        """QAT from an FP32 model (KD or labels only), then convert to INT8 and measure."""
        prepared = prepare_qat(fp32, size, self.cfg)
        freeze = max(1, int(self.cfg.epochs_qat * 0.6))
        prepared, s = self._train(name, prepared, size, kd=kd, epochs=self.cfg.epochs_qat,
                                  lr=self.cfg.lr_qat, amp=False, qat_freeze=freeze, seed=seed)
        q = convert_qat(prepared)
        measure(self.store, self.data, self.cfg, exp=exp, name=name, methods=methods, model=q,
                float_ref=fp32, size=size, precision="int8", train_seconds=s,
                notes=notes or f"QAT {self.cfg.epochs_qat} epochs, {'KD' if kd else 'CE'}, "
                               f"observers frozen from epoch {freeze + 1}")
        if save:
            self._save_int8(q, size, name)

    def _lowrank(self, name: str, base: nn.Module, target_mmac: float, size: int, kd: bool,
                 seed: int | None = None) -> tuple[nn.Module, float, str]:
        """Low-rank decomposition of a float model to target_mmac, then recovery training."""
        lr_model, factor = lowrank_decompose(base, target_mmac, size)
        got, _ = profile(lr_model, size, 4)
        before = evaluate(lr_model, self.data, "val", size, self.device)["acc"] * 100
        log.info("  low-rank: target %.1f MMAC, got %.1f MMAC (factor %.2f), val before recovery %.2f%%",
                 target_mmac, got, factor, before)
        lr_model, s = self._train(name, lr_model, size, kd=kd, seed=seed)
        notes = (f"SVD factor={factor:.2f}; target={target_mmac:.1f} MMAC; recovery={'KD' if kd else 'CE'}; "
                 f"val before recovery={before:.2f}%")
        return lr_model, s, notes

    # experiments ---------------------------------------------------------- #
    def e01(self):
        measure(self.store, self.data, self.cfg, exp="E01", name="E01_dense224_fp32", methods="none",
                model=self.teacher, float_ref=self.teacher, size=self.full, precision="fp32",
                notes="provided model")

    def e02(self):
        self._int8("E02", "E02_dense224_int8", "1", self.teacher, self.full)

    def e03(self):
        m, s = self._train("E03_res64_ce", copy.deepcopy(self.teacher), self.small, kd=False)
        measure(self.store, self.data, self.cfg, exp="E03", name="E03_res64_ce_fp32", methods="6",
                model=m, float_ref=m, size=self.small, precision="fp32", train_seconds=s)
        self._save_float(m, "E03_res64_ce_fp32")

    def e04(self):
        m, s = self._train("E04_res96_ce", copy.deepcopy(self.teacher), self.mid, kd=False)
        measure(self.store, self.data, self.cfg, exp="E04", name="E04_res96_ce_fp32", methods="6 (96x96)",
                model=m, float_ref=m, size=self.mid, precision="fp32", train_seconds=s)

    def e05(self):
        m, s = self._train("E05_res64_kd", copy.deepcopy(self.teacher), self.small, kd=True)
        measure(self.store, self.data, self.cfg, exp="E05", name="E05_res64_kd_fp32", methods="6+3",
                model=m, float_ref=m, size=self.small, precision="fp32", train_seconds=s)
        self._save_float(m, "E05_res64_kd_fp32")

    def e06(self):
        self._int8("E06", "E06_res64_kd_int8", "6+3+1", self._load_float("E05_res64_kd_fp32", "E06"), self.small)

    def e07(self):
        self._prune_exp("E07", 0.5, kd=False)

    def e08(self):
        self._prune_exp("E08", 0.3, kd=True)

    def e09(self):
        self._prune_exp("E09", 0.5, kd=True)

    def e10(self):
        self._prune_exp("E10", 0.7, kd=True)

    def e11(self):
        base = self._load_float("E05_res64_kd_fp32", "E11")
        target, _ = profile(prune_channels(base, 0.5, self.small), self.small, 4)
        lr_model, factor = lowrank_decompose(base, target, self.small)
        got, _ = profile(lr_model, self.small, 4)
        before = evaluate(lr_model, self.data, "val", self.small, self.device)["acc"] * 100
        log.info("  low-rank: target %.1f MMAC, got %.1f MMAC (factor %.2f), val before recovery %.2f%%",
                 target, got, factor, before)
        lr_model, s = self._train("E11_lowrank_kd", lr_model, self.small, kd=True)
        measure(self.store, self.data, self.cfg, exp="E11", name="E11_lowrank_kd_fp32", methods="6+3+5",
                model=lr_model, float_ref=lr_model, size=self.small, precision="fp32", train_seconds=s,
                notes=f"SVD factor={factor:.2f}; target={target:.1f} MMAC; val before recovery={before:.2f}%")
        self._save_float(lr_model, "E11_lowrank_kd_fp32")
        self._int8("E11", "E11_lowrank_kd_int8", "6+3+5+1", lr_model, self.small)

    def e12(self):
        cands = {"E08": "E08_prune30_kd", "E09": "E09_prune50_kd", "E10": "E10_prune70_kd", "E11": "E11_lowrank_kd"}
        r = self.store.rows
        if self.cfg.qat_source == "auto":
            drops = {e: r[f"{b}_fp32"]["val_acc"] - r[f"{b}_int8"]["val_acc"]
                     for e, b in cands.items() if f"{b}_fp32" in r and f"{b}_int8" in r}
            if not drops:
                raise RuntimeError("E12 needs at least one of E08-E11 first.")
            src = max(drops, key=drops.get)  # QAT is most informative where PTQ hurts most
            log.info("  QAT source (largest PTQ drop on val): %s  drops=%s", src,
                     {k: round(v, 2) for k, v in drops.items()})
        else:
            src = self.cfg.qat_source
        base = cands[src]
        fp32 = self._load_float(f"{base}_fp32", "E12")
        prepared = prepare_qat(fp32, self.small, self.cfg)
        freeze = max(1, int(self.cfg.epochs_qat * 0.6))
        prepared, s = self._train(f"E12_qat_{src}", prepared, self.small, kd=True, epochs=self.cfg.epochs_qat,
                                  lr=self.cfg.lr_qat, amp=False, qat_freeze=freeze)
        q = convert_qat(prepared)
        name = f"E12_qat_{base.split('_', 1)[1]}_int8"
        methods = r.get(f"{base}_int8", {}).get("methods", "").replace("+1", "") + "+QAT"
        measure(self.store, self.data, self.cfg, exp="E12", name=name, methods=methods, model=q,
                float_ref=fp32, size=self.small, precision="int8", train_seconds=s,
                notes=f"source={base}_int8; QAT {self.cfg.epochs_qat} epochs, observers frozen from epoch {freeze + 1}")
        self._save_int8(q, self.small, name)

    # extra ablations (second run) ----------------------------------------- #
    def _lowrank_target(self, base: nn.Module) -> float:
        """Same MAC target as E11: the compute of the 50%-pruned model."""
        return profile(prune_channels(base, 0.5, self.small), self.small, 4)[0]

    def e13(self):
        """E12 without any distillation: CE-only lineage (E03), CE recovery, CE QAT."""
        base = self._load_float("E03_res64_ce_fp32", "E13")
        m, s, notes = self._lowrank("E13_lowrank_ce", base, self._lowrank_target(base), self.small, kd=False)
        measure(self.store, self.data, self.cfg, exp="E13", name="E13_lowrank_ce_fp32", methods="6+5",
                model=m, float_ref=m, size=self.small, precision="fp32", train_seconds=s,
                notes=notes + "; base=E03 (no distillation anywhere)")
        self._save_float(m, "E13_lowrank_ce_fp32")
        self._int8("E13", "E13_lowrank_ce_int8", "6+5+1", m, self.small)
        self._qat("E13", "E13_qat_lowrank_ce_int8", "6+5+QAT", m, self.small, kd=False)

    def e14(self):
        """QAT on the 30%-pruned model (E08), so both top candidates get QAT."""
        fp32 = self._load_float("E08_prune30_kd_fp32", "E14")
        self._qat("E14", "E14_qat_prune30_kd_int8", "6+3+2+QAT", fp32, self.small, kd=True,
                  notes=f"source=E08_prune30_kd_fp32; QAT {self.cfg.epochs_qat} epochs, KD")

    def e15(self):
        """Repeat the recovery training of both top candidates with other seeds."""
        base = self._load_float("E05_res64_kd_fp32", "E15")
        target = self._lowrank_target(base)
        for seed in self.cfg.repeat_seeds:
            log.info("  --- seed %d ---", seed)
            p = prune_channels(base, 0.3, self.small)
            p, _ = self._train(f"E15_prune30_kd_s{seed}", p, self.small, kd=True, seed=seed)
            q = quantize_ptq(p, self.data, self.small, self.cfg)
            measure(self.store, self.data, self.cfg, exp="E15", name=f"E15_prune30_kd_s{seed}_int8",
                    methods="6+3+2+1", model=q, float_ref=p, size=self.small, precision="int8",
                    notes=f"repeat of E08_prune30_kd_int8; seed={seed}")
            m, _, _ = self._lowrank(f"E15_lowrank_kd_s{seed}", base, target, self.small, kd=True, seed=seed)
            self._qat("E15", f"E15_qat_lowrank_kd_s{seed}_int8", "6+3+5+QAT", m, self.small, kd=True,
                      seed=seed, save=False, notes=f"repeat of E12_qat_lowrank_kd_int8; seed={seed}")

    def e16(self):
        """30% pruning without any distillation (CE-only lineage from E03)."""
        self._prune_exp("E16", 0.3, kd=False, base_name="E03_res64_ce_fp32")

    def e17(self):
        """Low-rank at the compute of E08 (30% pruning), with KD, PTQ and QAT."""
        base = self._load_float("E05_res64_kd_fp32", "E17")
        target = profile(prune_channels(base, 0.3, self.small), self.small, 4)[0]
        m, s, notes = self._lowrank("E17_lowrank68_kd", base, target, self.small, kd=True)
        measure(self.store, self.data, self.cfg, exp="E17", name="E17_lowrank68_kd_fp32", methods="6+3+5",
                model=m, float_ref=m, size=self.small, precision="fp32", train_seconds=s, notes=notes)
        self._save_float(m, "E17_lowrank68_kd_fp32")
        self._int8("E17", "E17_lowrank68_kd_int8", "6+3+5+1", m, self.small)
        self._qat("E17", "E17_qat_lowrank68_kd_int8", "6+3+5+QAT", m, self.small, kd=True)

    def e18(self):
        """96x96 input: KD fine-tuning, then the same low-rank ranks as E11/E12, PTQ and QAT."""
        base, s0 = self._train("E18_res96_kd", copy.deepcopy(self.teacher), self.mid, kd=True)
        measure(self.store, self.data, self.cfg, exp="E18", name="E18_res96_kd_fp32", methods="6 (96)+3",
                model=base, float_ref=base, size=self.mid, precision="fp32", train_seconds=s0)
        e11 = self._load_float("E11_lowrank_kd_fp32", "E18")
        target = profile(e11, self.mid, 4)[0]  # E11's ranks evaluated at 96x96
        m, s, notes = self._lowrank("E18_res96_lowrank_kd", base, target, self.mid, kd=True)
        measure(self.store, self.data, self.cfg, exp="E18", name="E18_res96_lowrank_kd_fp32",
                methods="6 (96)+3+5", model=m, float_ref=m, size=self.mid, precision="fp32",
                train_seconds=s, notes=notes)
        self._save_float(m, "E18_res96_lowrank_kd_fp32")
        self._int8("E18", "E18_res96_lowrank_kd_int8", "6 (96)+3+5+1", m, self.mid)
        self._qat("E18", "E18_qat_res96_lowrank_kd_int8", "6 (96)+3+5+QAT", m, self.mid, kd=True)

    def e19(self):
        """50% pruning with twice the recovery epochs: was E09 undertrained?"""
        self._prune_exp("E19", 0.5, kd=True, epochs=2 * self.cfg.epochs, suffix="_20ep")

    # final checks (labels only, since distillation showed no significant effect) -- #
    def e20(self):
        """64x64 + 30% pruning + QAT without any distillation (counterpart of E14)."""
        self._prune_exp("E20", 0.3, kd=False, base_name="E03_res64_ce_fp32")
        self._qat("E20", "E20_qat_prune30_ce_int8", "6+2+QAT",
                  self._load_float("E20_prune30_ce_fp32", "E20"), self.small, kd=False)

    def _res96_ce_base(self) -> nn.Module:
        """96x96 model fine-tuned with labels only; trained once and reused by E21/E22."""
        name = "E21_res96_ce_fp32"
        if (self.models / f"{name}.pt").exists():
            return self._load_float(name, "E21/E22")
        m, s = self._train("E21_res96_ce", copy.deepcopy(self.teacher), self.mid, kd=False)
        measure(self.store, self.data, self.cfg, exp="E21", name=name, methods="6 (96)",
                model=m, float_ref=m, size=self.mid, precision="fp32", train_seconds=s)
        self._save_float(m, name)
        return m

    def e21(self):
        """96x96 + 30% pruning + QAT, labels only."""
        base = self._res96_ce_base()
        p = prune_channels(base, 0.3, self.mid)
        p, s = self._train("E21_res96_prune30_ce", p, self.mid, kd=False)
        measure(self.store, self.data, self.cfg, exp="E21", name="E21_res96_prune30_ce_fp32",
                methods="6 (96)+2", model=p, float_ref=p, size=self.mid, precision="fp32", train_seconds=s)
        self._save_float(p, "E21_res96_prune30_ce_fp32")
        self._qat("E21", "E21_qat_res96_prune30_ce_int8", "6 (96)+2+QAT", p, self.mid, kd=False)

    def e22(self):
        """96x96 + low-rank + QAT, labels only (compute matched to 50% pruning, as at 64x64)."""
        base = self._res96_ce_base()
        target = profile(prune_channels(base, 0.5, self.mid), self.mid, 4)[0]
        m, s, notes = self._lowrank("E22_res96_lowrank_ce", base, target, self.mid, kd=False)
        measure(self.store, self.data, self.cfg, exp="E22", name="E22_res96_lowrank_ce_fp32",
                methods="6 (96)+5", model=m, float_ref=m, size=self.mid, precision="fp32",
                train_seconds=s, notes=notes)
        self._save_float(m, "E22_res96_lowrank_ce_fp32")
        self._qat("E22", "E22_qat_res96_lowrank_ce_int8", "6 (96)+5+QAT", m, self.mid, kd=False)

    def e23(self):
        """64x64 + 50% pruning + QAT, labels only: pruning vs low-rank at equal compute."""
        self._prune_exp("E23", 0.5, kd=False, base_name="E03_res64_ce_fp32")
        self._qat("E23", "E23_qat_prune50_ce_int8", "6+2+QAT",
                  self._load_float("E23_prune50_ce_fp32", "E23"), self.small, kd=False)

    def run(self) -> None:
        order = sorted(set(self.cfg.experiments))
        log.info("Device: %s | experiments: %s", self.device, order)
        t_all = time.time()
        for e in order:
            log.info("=== E%02d ===", e)
            t0 = time.time()
            getattr(self, f"e{e:02d}")()
            log.info("  E%02d done in %.1f min", e, (time.time() - t0) / 60)
        make_reports(self.store, self.data.classes)
        log.info("All done in %.1f min. Results in %s", (time.time() - t_all) / 60, self.out.resolve())
        print_summary(self.store)


def print_summary(store: Store) -> None:
    rows = sorted(store.rows.values(), key=lambda r: r["name"])
    print(f"\n{'model':30}{'test%':>8}{'MMAC':>9}{'weights KB':>12}{'CPU ms':>9}{'Pi5 est ms':>12}")
    for r in rows:
        print(f"{r['name']:30}{r['test_acc']:8.2f}{r['mmac']:9.1f}{r['weights_kb']:12.1f}"
              f"{r['cpu_latency_ms']:9.2f}{r['est_ms_RaspberryPi5']:12.2f}")


def parse_args() -> Config:
    d = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiments", nargs="+", type=int, default=d.experiments, choices=range(1, 24),
                   metavar="N", help="experiment numbers 1-23 (default: 1-12)")
    p.add_argument("--checkpoint", default=d.checkpoint)
    p.add_argument("--data-root", default=d.data_root)
    p.add_argument("--out-dir", default=d.out_dir)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--epochs-qat", type=int, default=d.epochs_qat)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--lr-qat", type=float, default=d.lr_qat)
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    p.add_argument("--quant-backend", default=d.quant_backend, choices=["x86", "fbgemm", "qnnpack"])
    p.add_argument("--qat-source", default=d.qat_source, choices=["auto", "E08", "E09", "E10", "E11"])
    p.add_argument("--latency-threads", type=int, default=d.latency_threads)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--smoke", action="store_true", help="quick end-to-end test on fake data")
    a = p.parse_args()
    return Config(checkpoint=a.checkpoint, data_root=a.data_root, out_dir=a.out_dir,
                  experiments=a.experiments, epochs=a.epochs, epochs_qat=a.epochs_qat,
                  batch_size=a.batch_size, lr=a.lr, lr_qat=a.lr_qat, amp=not a.no_amp,
                  quant_backend=a.quant_backend, qat_source=a.qat_source,
                  latency_threads=a.latency_threads, seed=a.seed, smoke=a.smoke)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    Runner(parse_args()).run()
