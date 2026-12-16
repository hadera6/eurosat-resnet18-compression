"""Assignment 2 - EuroSAT model compression: experiments.

Runs the compression experiments on the provided ResNet-18 and writes every result
(CSV/JSON tables, hardware check, ablation, seeds, plots) to one results folder.
Experiment numbers are kept from the full study, so some numbers are skipped.

Baseline and single methods
  E01  provided ResNet-18, 224x224, FP32                       baseline
  E02  E01 + INT8 post-training quantization (PTQ)             quantization alone
  E03  fine-tuned at 64x64, labels only                        input reduction
  E04  fine-tuned at 96x96, labels only                        input reduction (other size)
  E05  fine-tuned at 64x64 with distillation                   base for E06-E12
  E06  E05 + INT8 PTQ
  E08  E05 pruned 30 %, recovered, INT8 PTQ                    pruning
  E09  E05 pruned 50 %, recovered, INT8 PTQ                    stronger pruning
  E10  E05 pruned 70 %, recovered, INT8 PTQ                    strongest pruning
  E11  E05 low-rank (SVD) at the compute of E09, INT8 PTQ      low-rank factorization
  E12  E11 + quantization-aware training (QAT)                 selected method (Method 1)

Checks behind the selection (build on models from E01-E12 in the same run)
  E13  E12 without distillation (from E03)                     effect of distillation
  E14  E08 + QAT                                               Method 2: 64x64 + 30 % pruning
  E15  E08 and E12 repeated with seeds 43 and 44               run-to-run spread (seeds.csv)
  E20  64x64 + 30 % pruning + QAT, labels only (vs E14)        effect of distillation
  E21  96x96 + 30 % pruning + QAT, labels only                 Method 3
  E22  96x96 + low-rank + QAT, labels only                     Method 4
  E23  64x64 + 50 % pruning + QAT, labels only (vs E13)        pruning vs low-rank, equal compute

The final model is built separately by compress_eurosat_final.py (64x64 + low-rank + QAT).

No models are saved: experiments that build on earlier ones (e.g. pruning on E05) use the
model kept in memory, so run them in the same call as their prerequisites. Results are
written to results.csv after every model, so a stopped run keeps what it finished.

Usage
  python eurosat_experiments.py                  # all 18 experiments (~2-3 h on a T4)
  python eurosat_experiments.py --smoke          # quick end-to-end test on fake data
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
EXPERIMENTS = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23]
NATIVE_SIZE = 64  # size at which images are stored in memory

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
    experiments: list[int] = field(default_factory=lambda: list(EXPERIMENTS))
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
    """Accuracy and macro-F1 (from the confusion matrix).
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
    return {"acc": (p == t).float().mean().item(), "f1": f1}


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
NUMERIC = {"input_size", "val_acc", "test_acc", "macro_f1", "params", "weights_kb", "file_kb", "mmac",
           "peak_act_kb", "cpu_latency_ms", "cpu_threads", "est_ms_MAX78000", "est_ms_RaspberryPi5",
           "est_ms_JetsonOrinNano", "train_seconds"}


class Store:
    """Keeps results in results.csv, so the experiments can be run in parts and merged."""

    def __init__(self, out: Path):
        self.out = out
        (out / "plots").mkdir(parents=True, exist_ok=True)
        self.rows: dict[str, dict] = {}
        p = out / "results.csv"
        if p.exists():
            with open(p, newline="") as f:
                for r in csv.DictReader(f):
                    for k in NUMERIC & r.keys():
                        r[k] = float(r[k]) if "." in r[k] else int(r[k])
                    self.rows[r["name"]] = r

    def save(self) -> None:
        write_csv(self.out / "results.csv", sorted(self.rows.values(), key=lambda r: r["name"]))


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
        "notes": notes,
    }
    store.rows[name] = row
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
    ("2: prune 30%", "E06_res64_kd_int8", "E08_prune30_kd_int8"),
    ("2: prune 50%", "E06_res64_kd_int8", "E09_prune50_kd_int8"),
    ("2: prune 70%", "E06_res64_kd_int8", "E10_prune70_kd_int8"),
    ("5 vs 2: low-rank vs pruning at equal MACs", "E09_prune50_kd_int8", "E11_lowrank_kd_int8"),
    # checks behind the selection (E13-E23)
    ("3: distillation in the final recipe (low-rank + QAT)", "E13_qat_lowrank_ce_int8", "E12_qat_lowrank_kd_int8"),
    ("3: distillation in low-rank + PTQ", "E13_lowrank_ce_int8", "E11_lowrank_kd_int8"),
    ("QAT vs PTQ on 30% pruning", "E08_prune30_kd_int8", "E14_qat_prune30_kd_int8"),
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


def make_reports(store: Store) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401  (log-axis labels)

    rows = sorted(store.rows.values(), key=lambda r: r["name"])
    if not rows:
        return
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

    # 2) ablation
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
        self.cache: dict[str, nn.Module] = {}  # float models that later experiments start from (memory only)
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
        return model, time.time() - t0

    def _keep(self, model: nn.Module, name: str) -> None:
        """Keep a float model in memory for later experiments of the same run (nothing is saved)."""
        self.cache[name] = copy.deepcopy(model).cpu().eval()

    def _get(self, name: str, needed_by: str) -> nn.Module:
        if name not in self.cache:
            raise RuntimeError(f"{needed_by} needs {name}: run its experiment in the same call "
                               f"(models are kept in memory only).")
        return copy.deepcopy(self.cache[name])

    def _int8(self, exp: str, name: str, methods: str, fp32: nn.Module, size: int, notes: str = "") -> None:
        q = quantize_ptq(fp32, self.data, size, self.cfg)
        measure(self.store, self.data, self.cfg, exp=exp, name=name, methods=methods, model=q,
                float_ref=fp32, size=size, precision="int8", notes=notes or f"PTQ static {self.cfg.quant_backend}")

    def _prune_exp(self, exp: str, ratio: float, kd: bool, base_name: str = "E05_res64_kd_fp32",
                   epochs: int | None = None, suffix: str = "", ptq: bool = True) -> None:
        tag = f"prune{int(ratio * 100)}_{'kd' if kd else 'ce'}{suffix}"
        base = self._get(base_name, exp)
        pruned = prune_channels(base, ratio, self.small)
        before = evaluate(pruned, self.data, "val", self.small, self.device)["acc"] * 100
        log.info("  val accuracy right after pruning (no recovery): %.2f%%", before)
        pruned, secs = self._train(f"{exp}_{tag}", pruned, self.small, kd=kd, epochs=epochs)
        methods = "6+3+2" if kd else "6+2"
        measure(self.store, self.data, self.cfg, exp=exp, name=f"{exp}_{tag}_fp32", methods=methods,
                model=pruned, float_ref=pruned, size=self.small, precision="fp32", train_seconds=secs,
                notes=f"ratio={ratio}; base={base_name}; recovery={'KD' if kd else 'CE'}, "
                      f"{epochs or self.cfg.epochs} epochs; val right after pruning={before:.2f}%")
        self._keep(pruned, f"{exp}_{tag}_fp32")
        if ptq:
            self._int8(exp, f"{exp}_{tag}_int8", methods + "+1", pruned, self.small)

    def _qat(self, exp: str, name: str, methods: str, fp32: nn.Module, size: int, kd: bool,
             seed: int | None = None, notes: str = "") -> None:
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
        self._keep(m, "E03_res64_ce_fp32")

    def e04(self):
        m, s = self._train("E04_res96_ce", copy.deepcopy(self.teacher), self.mid, kd=False)
        measure(self.store, self.data, self.cfg, exp="E04", name="E04_res96_ce_fp32", methods="6 (96x96)",
                model=m, float_ref=m, size=self.mid, precision="fp32", train_seconds=s)

    def e05(self):
        m, s = self._train("E05_res64_kd", copy.deepcopy(self.teacher), self.small, kd=True)
        measure(self.store, self.data, self.cfg, exp="E05", name="E05_res64_kd_fp32", methods="6+3",
                model=m, float_ref=m, size=self.small, precision="fp32", train_seconds=s)
        self._keep(m, "E05_res64_kd_fp32")

    def e06(self):
        self._int8("E06", "E06_res64_kd_int8", "6+3+1", self._get("E05_res64_kd_fp32", "E06"), self.small)

    def e08(self):
        self._prune_exp("E08", 0.3, kd=True)

    def e09(self):
        self._prune_exp("E09", 0.5, kd=True)

    def e10(self):
        self._prune_exp("E10", 0.7, kd=True)

    def e11(self):
        base = self._get("E05_res64_kd_fp32", "E11")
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
        self._keep(lr_model, "E11_lowrank_kd_fp32")
        self._int8("E11", "E11_lowrank_kd_int8", "6+3+5+1", lr_model, self.small)

    def e12(self):
        """QAT on the low-rank model of E11: the selected method (Method 1)."""
        base = "E11_lowrank_kd"
        fp32 = self._get(f"{base}_fp32", "E12")
        prepared = prepare_qat(fp32, self.small, self.cfg)
        freeze = max(1, int(self.cfg.epochs_qat * 0.6))
        prepared, s = self._train("E12_qat_E11", prepared, self.small, kd=True, epochs=self.cfg.epochs_qat,
                                  lr=self.cfg.lr_qat, amp=False, qat_freeze=freeze)
        q = convert_qat(prepared)
        name = "E12_qat_lowrank_kd_int8"
        measure(self.store, self.data, self.cfg, exp="E12", name=name, methods="6+3+5+QAT", model=q,
                float_ref=fp32, size=self.small, precision="int8", train_seconds=s,
                notes=f"source={base}_int8; QAT {self.cfg.epochs_qat} epochs, observers frozen from epoch {freeze + 1}")

    # checks behind the selection ------------------------------------------ #
    def _lowrank_target(self, base: nn.Module) -> float:
        """Same MAC target as E11: the compute of the 50%-pruned model."""
        return profile(prune_channels(base, 0.5, self.small), self.small, 4)[0]

    def e13(self):
        """E12 without any distillation: CE-only lineage (E03), CE recovery, CE QAT."""
        base = self._get("E03_res64_ce_fp32", "E13")
        m, s, notes = self._lowrank("E13_lowrank_ce", base, self._lowrank_target(base), self.small, kd=False)
        measure(self.store, self.data, self.cfg, exp="E13", name="E13_lowrank_ce_fp32", methods="6+5",
                model=m, float_ref=m, size=self.small, precision="fp32", train_seconds=s,
                notes=notes + "; base=E03 (no distillation anywhere)")
        self._int8("E13", "E13_lowrank_ce_int8", "6+5+1", m, self.small)
        self._qat("E13", "E13_qat_lowrank_ce_int8", "6+5+QAT", m, self.small, kd=False)

    def e14(self):
        """QAT on the 30%-pruned model (E08), so both top candidates get QAT."""
        fp32 = self._get("E08_prune30_kd_fp32", "E14")
        self._qat("E14", "E14_qat_prune30_kd_int8", "6+3+2+QAT", fp32, self.small, kd=True,
                  notes=f"source=E08_prune30_kd_fp32; QAT {self.cfg.epochs_qat} epochs, KD")

    def e15(self):
        """Repeat the recovery training of both top candidates with other seeds."""
        base = self._get("E05_res64_kd_fp32", "E15")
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
                      seed=seed, notes=f"repeat of E12_qat_lowrank_kd_int8; seed={seed}")

    def e20(self):
        """64x64 + 30% pruning + QAT without any distillation (counterpart of E14)."""
        self._prune_exp("E20", 0.3, kd=False, base_name="E03_res64_ce_fp32")
        self._qat("E20", "E20_qat_prune30_ce_int8", "6+2+QAT",
                  self._get("E20_prune30_ce_fp32", "E20"), self.small, kd=False)

    def _res96_ce_base(self) -> nn.Module:
        """96x96 model fine-tuned with labels only; trained once and reused by E21/E22."""
        name = "E21_res96_ce_fp32"
        if name in self.cache:
            return self._get(name, "E21/E22")
        m, s = self._train("E21_res96_ce", copy.deepcopy(self.teacher), self.mid, kd=False)
        measure(self.store, self.data, self.cfg, exp="E21", name=name, methods="6 (96)",
                model=m, float_ref=m, size=self.mid, precision="fp32", train_seconds=s)
        self._keep(m, name)
        return m

    def e21(self):
        """96x96 + 30% pruning + QAT, labels only."""
        base = self._res96_ce_base()
        p = prune_channels(base, 0.3, self.mid)
        p, s = self._train("E21_res96_prune30_ce", p, self.mid, kd=False)
        measure(self.store, self.data, self.cfg, exp="E21", name="E21_res96_prune30_ce_fp32",
                methods="6 (96)+2", model=p, float_ref=p, size=self.mid, precision="fp32", train_seconds=s)
        self._qat("E21", "E21_qat_res96_prune30_ce_int8", "6 (96)+2+QAT", p, self.mid, kd=False)

    def e22(self):
        """96x96 + low-rank + QAT, labels only (compute matched to 50% pruning, as at 64x64)."""
        base = self._res96_ce_base()
        target = profile(prune_channels(base, 0.5, self.mid), self.mid, 4)[0]
        m, s, notes = self._lowrank("E22_res96_lowrank_ce", base, target, self.mid, kd=False)
        measure(self.store, self.data, self.cfg, exp="E22", name="E22_res96_lowrank_ce_fp32",
                methods="6 (96)+5", model=m, float_ref=m, size=self.mid, precision="fp32",
                train_seconds=s, notes=notes)
        self._qat("E22", "E22_qat_res96_lowrank_ce_int8", "6 (96)+5+QAT", m, self.mid, kd=False)

    def e23(self):
        """64x64 + 50% pruning + QAT, labels only: pruning vs low-rank at equal compute."""
        self._prune_exp("E23", 0.5, kd=False, base_name="E03_res64_ce_fp32", ptq=False)
        self._qat("E23", "E23_qat_prune50_ce_int8", "6+2+QAT",
                  self._get("E23_prune50_ce_fp32", "E23"), self.small, kd=False)

    def run(self) -> None:
        order = sorted(set(self.cfg.experiments))
        log.info("Device: %s | experiments: %s", self.device, order)
        t_all = time.time()
        for e in order:
            log.info("=== E%02d ===", e)
            t0 = time.time()
            getattr(self, f"e{e:02d}")()
            log.info("  E%02d done in %.1f min", e, (time.time() - t0) / 60)
        make_reports(self.store)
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
    p.add_argument("--experiments", nargs="+", type=int, default=d.experiments, choices=EXPERIMENTS,
                   metavar="N", help=f"experiment numbers, any of {EXPERIMENTS} (default: all)")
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
    p.add_argument("--latency-threads", type=int, default=d.latency_threads)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--smoke", action="store_true", help="quick end-to-end test on fake data")
    a = p.parse_args()
    return Config(checkpoint=a.checkpoint, data_root=a.data_root, out_dir=a.out_dir,
                  experiments=a.experiments, epochs=a.epochs, epochs_qat=a.epochs_qat,
                  batch_size=a.batch_size, lr=a.lr, lr_qat=a.lr_qat, amp=not a.no_amp,
                  quant_backend=a.quant_backend,
                  latency_threads=a.latency_threads, seed=a.seed, smoke=a.smoke)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    Runner(parse_args()).run()