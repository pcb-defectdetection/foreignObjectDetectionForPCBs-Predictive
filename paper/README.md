# Scientific Reports v3.0 Benchmark Suite (`paper/`)

This directory contains the frozen, leak-free v3.0 evaluation codebase, deterministic dataset splits, routing tables, gzipped model predictions, reproducible notebooks, and final tables/figures supporting the revised *Scientific Reports* manuscript.

Unlike the interactive FastAPI + Celery + Next.js web demonstration application in `backend/` and `frontend/` (which uses lightweight `bicubic+unsharp` preprocessing and stock `ensemble_boxes` WBF for CPU/low-VRAM responsiveness), `paper/` implements the exact formal protocols reported in the manuscript:
- Exact cluster-cardinality-bounded Confidence-Discounted Weighted Box Fusion (`fuse_cdwbf`, Eq. 9, `|C| <= 2`).
- Zero-shot pretrained `SwinIR-light x2` alongside classical SR (`bicubic+unsharp`, `enhanced_bicubic`), random routing, a train-calibrated logistic gate, Oracle routing (`rho_min < 0.005`), and full-test `SAHI`.
- Deterministic stratified three-way DsPCBSD+ split (`7,000` train / `1,208` internal validation / `2,051` untouched held-out test images, `4,092` test GT instances) across three seeds (`0, 1, 2`).

---

## Directory Layout

- `lib/`: `pcb_rev_lib.py` (single source of truth for CD-WBF, ARR, COCO eval, statistical tests) and `test_lib_local.py` (unit tests).
- `notebooks/`: Self-contained reproducible notebooks `NB00` through `NB09`, `build_notebooks.py`, and `NB08_aggregate_tables_figures.py`.
- `splits/`: Relative POSIX split file lists (`train_7000.txt`, `internal_val_1208.txt`, `test_2051.txt`) and `dataset_distribution.csv`.
- `routing_tables/`: ARR feature quantiles, gate agreement (`kappa`, ROC-AUC), full ARR/SR ablation, SAHI comparison, resolution ladder, and SR-consistent training outputs.
- `eval_outputs/nb09/`: NB09 outputs: matched-rate routing table (direct, blanket SwinIR, learned ARR, random routing), ARR threshold sweep and Fig. S4, nine-class SwinIR-minus-direct AP@50 (Table S6), scale-wise routing comparison, gate routing per test image, and `check_against_manuscript.csv`.
- `eval_outputs/`: Multi-seed summary metrics, per-class/scale-wise tables, paired statistical tests, confusion matrix, CS/CFO failure metadata, GPU latency/power logs, CPU compression + ONNX op-profile CSVs, and PKU-Market-PCB transfer results.
- `final_tables/`: Aggregated CSV and Markdown publication tables.
- `final_figures/`: Publication-ready 300-DPI PNG figures (`Fig1`, `Fig2`, `Fig5`, `Fig6`, `Fig_Augmentations`, `Fig_Failure_CS_CFO`, `Fig_Fusion_Sensitivity`).
- `predictions/`: 20 gzipped COCO prediction archives covering `YOLO26n` (`s0..s2`, `320`, `sr`), `RT-DETR-L` (`s0..s2`), `YOLO26s`, and `YOLO26m` on `internal_val_1208` and `test_2051`.

---

## Headline Verified Results (`test_2051`, 4,092 GT Instances)

- **Standalone Detectors (3 seeds):** `YOLO26n` achieves `79.14 +/- 0.37%` mAP@50 (`0.7453` F1); `RT-DETR-L` reaches `81.47 +/- 0.46%` mAP@50 (`0.7810` tuned F1).
- **CD-WBF Eq. 9 Fusion:** `84.41 +/- 0.07%` mAP@50 (`44.93%` mAP@50-95, F1 `0.8002 +/- 0.0007`), significantly outperforming `NMS` (`82.92%`, `p = 0.0032`), `Soft-NMS` (`82.96%`, `p = 0.0011`), `Stock-WBF` (`82.84%`, `p = 0.0078`), `YOLO26s` (`78.28%`), and `YOLO26m` (`79.33%`).
- **ARR / SR Boundary Condition (Case B):** On native `108-226 px` DsPCBSD+ crops upsampled to `640 x 640`, direct resizing (`79.14%` YOLO26n / `84.41%` CD-WBF) exceeds blanket `bicubic+unsharp` (`72.81%` / `80.44%`) and zero-shot `SwinIR-light x2` (`78.25%` / `83.95%`); global texture gating correlates weakly with local defect scale (`kappa = 0.2183`).
- **GPU Latency (`Tesla T4`, batch = 1, 640 x 640):** Direct sequential `105.03 ms` (`9.52 FPS`), dual-GPU concurrent `134.40 ms` (`P95 149.30 ms`, `7.44 FPS`); sustained 1,000-frame stream `7.4 FPS` (`918.4 MB` peak VRAM, `37.5 W` mean power).
- **CPU Compression (`AMD EPYC 7B12`, 4 threads):** Blind dynamic `QUInt8` collapses `RT-DETR-L` with `2,051/2,051` NaN images (`0.00%`), whereas selective `MatMul/Gemm QInt8` retains `70.76%` mAP@50 (`0` NaNs); `OpenVINO INT8` reduces `YOLO26n` CPU latency from `53.17 ms` to `35.20 ms` (`28.41 FPS`, `77.79%` mAP@50).
- **Cross-Dataset Transfer (PKU-Market-PCB):** Zero-shot copper-to-green transfer yields `0.00-0.27%` mAP@50, whereas single-seed PKU fine-tuning reaches `93.54%` CD-WBF mAP@50.

---

## Reproduction Instructions

1. Run local unit tests for Eq. 9 CD-WBF, Proposition 3, split disjointness, and COCO metrics:
   ```bash
   python paper/lib/test_lib_local.py
   ```
2. Attach DsPCBSD+ (`enisteper1/dataset-of-pcb-surface-defects-dspcbsd`) and PKU-Market-PCB (`akhatova/pcb-defects`) on Kaggle and execute `paper/notebooks/` in dependency order:
   - `NB00_data_audit_cpu.ipynb`
   - `NB01a_train_S1_gpu.ipynb`, `NB01b_train_S2_gpu.ipynb`, `NB01c_train_S3_gpu.ipynb` (parallel)
   - `NB02_eval_fusion_cpu.ipynb`, `NB03_arr_sr_ablation_gpu.ipynb`, `NB04_sr_consistent_training_gpu.ipynb`, `NB05_latency_gpu.ipynb`, `NB06_compression_cpu.ipynb`, `NB07_cross_dataset_pku_gpu.ipynb`
   - `NB08_aggregate_tables_figures.py`
   - `NB09_arr_classwise_analysis_gpu.ipynb` (after NB02; needs the six checkpoints, `tuned_fusion_params.json` and `predictions/yolo26n_s{0,1,2}_test.json.gz`)
3. Model weights (`*_best.pt`, ~200 MB total) are excluded from Git history to keep the repository lightweight and are attached as assets to the GitHub Release `v3.0.2` (the Zenodo archive holds the source snapshot of this repository, not the release assets).
