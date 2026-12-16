# Assignment 2 – Efficient Aerial Land-Use Classification (code)

Put `eurosat_resnet18_dense_student_checkpoint.pt` (provided) next to these files.
EuroSAT is downloaded by torchvision on first use. A GPU is recommended (Colab T4).

```
pip install torch torchvision torch-pruning
```

| File | What it does | Time on a T4 |
|---|---|---|
| `compress_eurosat_final.py` | Builds the **final compressed model**: 64×64 input + low-rank (SVD) + INT8 via QAT. Saves `final_model/eurosat_lowrank_qat_int8.pt` and `final_model_info.json`. | ~6 min (~2 min with `--no-distillation`) |
| `load_eurosat_compressed_model.py` | Loads the compressed model (like `load_eurosat_dense_checkpoint.py`) and reports test accuracy, size and CPU latency. | ~1 min |
| `eurosat_experiments.py` | The 18 experiments behind the slides (E01–E06, E08–E15, E20–E23): baseline, single methods, Methods 1–4, distillation checks and repeated seeds. Writes `results.csv`, `hardware_check.csv`, `ablation.csv`, `seeds.csv`, `config.json` and `plots/` (trade-off, ablation) to `results/`. No models are saved (later experiments reuse earlier ones from memory, so run them in one call). | depends on the experiments chosen |
| `run_experiments_colab.ipynb` | Colab runner (no logic): calls `eurosat_experiments.py` once for all 18 experiments, then downloads the results. | ~2–3 h for all |
| `build_final_model_colab.ipynb` | Colab runner (no logic): calls `compress_eurosat_final.py`, then `load_eurosat_compressed_model.py`, then downloads `final_model/`. | ~7 min |

## Final model

```
python compress_eurosat_final.py                    # INT8 for x86 CPUs
python compress_eurosat_final.py --backend qnnpack  # INT8 for ARM (Raspberry Pi 5)
python load_eurosat_compressed_model.py
```

Result reported: 96.9% test accuracy (mean of 4 runs), 37.1 MMAC per image
(original 1,814), 2.4 MB INT8 weights (original 43.7 MB), ≈ 3.7 ms estimated on the
Raspberry Pi 5.

## Experiments

```
python eurosat_experiments.py                          # all 18 experiments in one call
python eurosat_experiments.py --smoke                  # 1-minute test on fake data
```

No models are saved. Experiments that build on earlier ones (for example pruning on the
64×64 model) reuse them from memory, so run them in the same call as their prerequisites.
`results.csv` is written after every model. All settings are logged in `results/config.json`.
The final model is built separately by `compress_eurosat_final.py`.
