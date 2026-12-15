"""Generator for Scientific Reports Round-2 Kaggle/local notebooks (NB00-NB08).

Reads lib/pcb_rev_lib.py and embeds it as %%writefile pcb_rev_lib.py in every
notebook so each notebook is completely self-contained on Kaggle. Validates
every generated .ipynb with nbformat.validate().
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence, Tuple

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_DIR = Path(__file__).resolve().parent
LIB_PATH = NB_DIR / "lib" / "pcb_rev_lib.py"


def _make_nb(title_md: str, pip_pkgs: Sequence[str], nb_name: str, cells: List[Tuple[str, str]], embed_lib: bool = True) -> Path:
    nb_cells = [new_markdown_cell(title_md)]
    if pip_pkgs:
        nb_cells.append(new_code_cell(
            "# Install required dependencies\n"
            f"!pip install -q {' '.join(pip_pkgs)}"
        ))
    if embed_lib:
        lib_src = LIB_PATH.read_text(encoding="utf-8")
        nb_cells.append(new_code_cell("%%writefile pcb_rev_lib.py\n" + lib_src))
        nb_cells.append(new_code_cell(
            "import os, sys, json, time, shutil\n"
            "import torch\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, os.getcwd())\n"
            "import pcb_rev_lib as L\n\n"
            f'NB_TAG = "{nb_name}"\n'
            'WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./work_outputs")\n'
            'OUT_DIR = WORK_ROOT / "outputs" / NB_TAG\n'
            "OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
            'L.log_env(OUT_DIR / "env.json")\n'
            'print("OUT_DIR:", OUT_DIR, "| SMOKE:", L.is_smoke())'
        ))
    for kind, src in cells:
        if kind == "md":
            nb_cells.append(new_markdown_cell(src))
        else:
            nb_cells.append(new_code_cell(src))

    if embed_lib:
        nb_cells.append(new_code_cell(
            "# Package outputs into a zip archive for download\n"
            'zip_dest = shutil.make_archive(str(WORK_ROOT / OUT_DIR.name), "zip", str(OUT_DIR))\n'
            'print("Created archive:", zip_dest)'
        ))

    nb = new_notebook(cells=nb_cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    })
    nbformat.validate(nb)
    out_p = NB_DIR / f"{nb_name}.ipynb"
    nbformat.write(nb, str(out_p))
    return out_p


def build_nb00() -> Path:
    title = (
        "# NB00: Leak-Free Dataset Audit, ARR Feature Quantiles & Augmentation Showcase\n"
        "- **Accelerator:** CPU | **Internet:** Off (or On for pip)\n"
        "- **Inputs:** `enisteper1/dataset-of-pcb-surface-defects-dspcbsd` (DsPCBSD+)\n"
        "- **Reviewer Comments:** `R1.7`, `R2.M4`, `R3.1`, `R3.3`, `R6.M1`, `R6.M3`"
    )
    cfg = (
        "# CONFIG\n"
        "SAMPLE_LIMIT = None  # Set integer (e.g. 60) for quick test; None = full 10,259 images\n"
        'if L.is_smoke(): SAMPLE_LIMIT = 40'
    )
    audit_code = """import cv2, numpy as np, pandas as pd
data_root = L.find_data_root()
splits = L.get_splits(data_root, smoke_n=SAMPLE_LIMIT)
print({k: len(v) for k, v in splits.items()})

# 1. Per-class split distribution table (R3.1)
counts = {s: {c: {"imgs": 0, "inst": 0} for c in range(9)} for s in ("train", "ival", "test")}
all_rhos = {c: [] for c in range(9)}
all_imgs = {s: len(v) for s, v in splits.items()}
gt_by_split = {}

for sp_name, paths in splits.items():
    gt = L.read_gt(paths)
    gt_by_split[sp_name] = gt
    for stem, (w, h, garr) in gt.items():
        seen_c = set()
        for row in garr:
            c = int(row[0])
            rho = float((row[3] - row[1]) * (row[4] - row[2]))
            counts[sp_name][c]["inst"] += 1
            all_rhos[c].append(rho)
            seen_c.add(c)
        for c in seen_c:
            counts[sp_name][c]["imgs"] += 1

rows = []
for c in range(9):
    med_rho = float(np.median(all_rhos[c])) if all_rhos[c] else 0.0
    tot_im = sum(counts[s][c]["imgs"] for s in ("train", "ival", "test"))
    tot_in = sum(counts[s][c]["inst"] for s in ("train", "ival", "test"))
    rows.append({
        "class_id": c, "class_code": L.CLASS_NAMES[c], "class_name": L.CLASS_FULL_NAMES[c],
        "scale_group": L.SCALE_GROUPS[c],
        "train_imgs": counts["train"][c]["imgs"], "train_inst": counts["train"][c]["inst"],
        "ival_imgs": counts["ival"][c]["imgs"], "ival_inst": counts["ival"][c]["inst"],
        "test_imgs": counts["test"][c]["imgs"], "test_inst": counts["test"][c]["inst"],
        "total_imgs": tot_im, "total_inst": tot_in,
        "median_rho": round(med_rho, 5), "median_area_640px2": round(med_rho * 640 * 640, 1),
    })

all_r = [r for vs in all_rhos.values() for r in vs]
rows.append({
    "class_id": -1, "class_code": "ALL", "class_name": "All Classes", "scale_group": "Multi-scale",
    "train_imgs": all_imgs["train"], "train_inst": sum(counts["train"][c]["inst"] for c in range(9)),
    "ival_imgs": all_imgs["ival"], "ival_inst": sum(counts["ival"][c]["inst"] for c in range(9)),
    "test_imgs": all_imgs["test"], "test_inst": sum(counts["test"][c]["inst"] for c in range(9)),
    "total_imgs": sum(all_imgs.values()),
    "total_inst": sum(counts[s][c]["inst"] for s in ("train", "ival", "test") for c in range(9)),
    "median_rho": round(float(np.median(all_r)) if all_r else 0.0, 5),
    "median_area_640px2": round((float(np.median(all_r)) if all_r else 0.0) * 640 * 640, 1),
})
dist_df = pd.DataFrame(rows)
dist_df.to_csv(OUT_DIR / "dataset_distribution.csv", index=False)
print(dist_df.to_string(index=False))

# 2. Native resolution & ARR feature quantiles + v2 vs Oracle agreement (R1.7, R2.M4)
feat_rows, widths, heights, v2_flags, orc_flags = [], [], [], [], []
for sp_name, paths in splits.items():
    gt = gt_by_split[sp_name]
    for p in paths:
        im = cv2.imread(str(p))
        feat = L.arr_features(im)
        widths.append(int(feat["width"])); heights.append(int(feat["height"]))
        v2_f = L.arr_route_v2(feat)
        orc_f = L.oracle_route(gt[p.stem][2])
        v2_flags.append(v2_f); orc_flags.append(orc_f)
        feat_rows.append({"split": sp_name, "stem": p.stem, **feat, "v2_sr": v2_f, "oracle_sr": orc_f})

fdf = pd.DataFrame(feat_rows)
q_pcts = [0, 5, 25, 50, 75, 95, 99, 100]
q_rows = []
for col in ("d_edge", "sigma_contrast", "eta_hf", "lap_var"):
    vals = np.percentile(fdf[col].values, q_pcts)
    q_rows.append({"feature": col, **{f"p{q}" if q not in (0, 100) else ("min" if q == 0 else "max"): round(float(v), 6) for q, v in zip(q_pcts, vals)}})
qdf = pd.DataFrame(q_rows)
qdf.to_csv(OUT_DIR / "arr_feature_quantiles.csv", index=False)
print("\\nARR Feature Quantiles:\\n", qdf.to_string(index=False))

audit = {
    "total_images": int(len(fdf)),
    "native_w_min": int(min(widths)), "native_w_med": int(np.median(widths)), "native_w_max": int(max(widths)),
    "native_h_min": int(min(heights)), "native_h_med": int(np.median(heights)), "native_h_max": int(max(heights)),
    "v2_gate_sr_count": int(sum(v2_flags)),
    "v2_gate_sr_pct": round(100.0 * sum(v2_flags) / len(v2_flags), 2),
    "oracle_sr_count": int(sum(orc_flags)),
    "oracle_sr_pct": round(100.0 * sum(orc_flags) / len(orc_flags), 2),
    "v2_vs_oracle_kappa": round(L.cohens_kappa(orc_flags, v2_flags), 4),
    "train_gt_instances": int(rows[-1]["train_inst"]),
    "ival_gt_instances": int(rows[-1]["ival_inst"]),
    "test_gt_instances": int(rows[-1]["test_inst"]),
    "total_gt_instances": int(rows[-1]["total_inst"]),
}
(OUT_DIR / "arr_gate_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print("\\nAudit summary:", json.dumps(audit, indent=2))
"""
    aug_code = """# 3. Augmentation Visualization matching Supplementary Table S2 (R3.3)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sample_paths = splits["train"][:4]
imgs = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in sample_paths]
imgs_640 = [cv2.resize(im, (640, 640), interpolation=cv2.INTER_LINEAR) for im in imgs]
orig = imgs_640[0]

# Mosaic (2x2 quadrant composition)
mosaic = np.zeros((640, 640, 3), dtype=np.uint8)
mosaic[:320, :320] = cv2.resize(imgs[0], (320, 320))
mosaic[:320, 320:] = cv2.resize(imgs[1], (320, 320))
mosaic[320:, :320] = cv2.resize(imgs[2], (320, 320))
mosaic[320:, 320:] = cv2.resize(imgs[3], (320, 320))

# MixUp (alpha blending p=0.15 example with lam=0.5)
mixup = cv2.addWeighted(imgs_640[0], 0.5, imgs_640[1], 0.5, 0)

# HSV Jitter (h=0.015, s=0.70, v=0.40)
hsv = cv2.cvtColor(orig, cv2.COLOR_RGB2HSV).astype(np.float32)
hsv[..., 0] = (hsv[..., 0] + 180 * 0.015) % 180
hsv[..., 1] = np.clip(hsv[..., 1] * 1.4, 0, 255)
hsv[..., 2] = np.clip(hsv[..., 2] * 1.25, 0, 255)
hsv_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

# Horizontal + Vertical Flip
flipped = cv2.flip(orig, -1)

# Affine (rotation 10 deg, scale 0.85, translation 8%, shear 2 deg)
M = cv2.getRotationMatrix2D((320, 320), 10.0, 0.85)
M[0, 2] += 35; M[1, 2] -= 25
affine = cv2.warpAffine(orig, M, (640, 640), borderValue=(114, 114, 114))

panels = [
    ("Original (Resized 640)", orig),
    ("Mosaic (4-Crop Composition)", mosaic),
    ("MixUp (50/50 Blend)", mixup),
    ("HSV Jitter (H=0.015, S=0.7, V=0.4)", hsv_img),
    ("Horizontal & Vertical Flip", flipped),
    ("Affine (Rot 10 deg, Scale, Trans)", affine),
]
fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=300)
for ax, (title, im) in zip(axes.ravel(), panels):
    ax.imshow(im)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.axis("off")
plt.suptitle("Training Data Augmentations (DsPCBSD+ Copper-Toned PCB Crops)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "Fig_Augmentations.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved Fig_Augmentations.png")
"""
    return _make_nb(title, ["pycocotools", "ensemble-boxes"], "NB00_data_audit_cpu",
                    [("code", cfg), ("code", audit_code), ("code", aug_code)])


def build_nb01(preset: str = "S1", nb_name: str = "NB01a_train_S1_gpu", est_hours: str = "~5 h") -> Path:
    title = (
        f"# {nb_name}: Multi-Seed Training ({preset}) & Leak-Free Predictions (T4 x2)\n"
        "- **Accelerator:** GPU T4 x2 | **Internet:** On\n"
        "- **Inputs:** `enisteper1/dataset-of-pcb-surface-defects-dspcbsd` (+ optional previous partial output to resume)\n"
        f"- **Preset `{preset}` ({est_hours}):**\n"
        "  - `S1` (`NB01a`): GPU0 `yolo26n s0 -> yolo26n s2`, GPU1 `yolo26n s1 -> yolo26n_320 s0` (~5 h)\n"
        "  - `S2` (`NB01b`): GPU0 `rtdetr_l s0`, GPU1 `rtdetr_l s1` (~6 h)\n"
        "  - `S3` (`NB01c`): GPU0 `rtdetr_l s2`, GPU1 `yolo26s s0 -> yolo26m s0` (~6 h)\n"
        "- **Reviewer Comments:** `R1.5`, `R1.6`, `R1.7`, `R1.8`, `R2.M2`, `R2.M4`, `R3.5`, `R4.1`, `R4.3`, `R6.M3`, `R7.M1`, `R7.M7`, `R7.M11`"
    )
    cfg = (
        f"# Preset fixed for standalone Kaggle execution ({preset})\n"
        f'PRESET = os.environ.get("PRESET", "{preset}")\n'
        "RESUME_FROM_INPUT = False  # Set True and attach previous partial output to resume last.pt\n"
        '(OUT_DIR / "weights").mkdir(exist_ok=True)\n'
        '(OUT_DIR / "preds").mkdir(exist_ok=True)\n'
        '(OUT_DIR / "logs").mkdir(exist_ok=True)\n'
        "SMOKE = L.is_smoke()\n"
        'print("Preset:", PRESET, "| Smoke:", SMOKE, "| GPUs:", torch.cuda.device_count())'
    )
    launch = """import subprocess
data_root = L.find_data_root()
split_dir = WORK_ROOT / "splits_leakfree"
yaml_path = L.write_split_yaml(split_dir, data_root=data_root)
splits = L.get_splits(data_root)

PRESETS = {
    "S1": {
        "gpu0": [
            {"name": "yolo26n_s0", "kind": "yolo", "ckpt": "yolo26n.pt", "seed": 0, "epochs": 80, "batch": 16, "imgsz": 640},
            {"name": "yolo26n_s2", "kind": "yolo", "ckpt": "yolo26n.pt", "seed": 2, "epochs": 80, "batch": 16, "imgsz": 640},
        ],
        "gpu1": [
            {"name": "yolo26n_s1", "kind": "yolo", "ckpt": "yolo26n.pt", "seed": 1, "epochs": 80, "batch": 16, "imgsz": 640},
            {"name": "yolo26n_320_s0", "kind": "yolo", "ckpt": "yolo26n.pt", "seed": 0, "epochs": 80, "batch": 16, "imgsz": 320},
        ],
    },
    "S2": {
        "gpu0": [{"name": "rtdetr_l_s0", "kind": "rtdetr", "ckpt": "rtdetr-l.pt", "seed": 0, "epochs": 40, "batch": 8, "imgsz": 640}],
        "gpu1": [{"name": "rtdetr_l_s1", "kind": "rtdetr", "ckpt": "rtdetr-l.pt", "seed": 1, "epochs": 40, "batch": 8, "imgsz": 640}],
    },
    "S3": {
        "gpu0": [{"name": "rtdetr_l_s2", "kind": "rtdetr", "ckpt": "rtdetr-l.pt", "seed": 2, "epochs": 40, "batch": 8, "imgsz": 640}],
        "gpu1": [
            {"name": "yolo26s_s0", "kind": "yolo", "ckpt": "yolo26s.pt", "seed": 0, "epochs": 80, "batch": 16, "imgsz": 640},
            {"name": "yolo26m_s0", "kind": "yolo", "ckpt": "yolo26m.pt", "seed": 0, "epochs": 80, "batch": 16, "imgsz": 640},
        ],
    },
}

assert PRESET in PRESETS, f"Unknown PRESET={PRESET}"
queues = PRESETS[PRESET]

WORKER_SCRIPT = '''import json, os, shutil, sys, time
from pathlib import Path
import torch
sys.path.insert(0, os.getcwd())
import pcb_rev_lib as L
from ultralytics import YOLO, RTDETR

jobs = json.loads(sys.argv[1])
out_dir = Path(sys.argv[2])
yaml_path = Path(sys.argv[3])
data_root = Path(sys.argv[4])
smoke = sys.argv[5] == "1"
resume_flag = sys.argv[6] == "1"
dev = 0 if torch.cuda.is_available() else "cpu"

splits = L.get_splits(data_root)
timing = {}
for job in jobs:
    name = job["name"]
    kind = job["kind"]
    epochs = 1 if smoke else job["epochs"]
    batch = 4 if smoke else job["batch"]
    cls_fn = YOLO if kind == "yolo" else RTDETR
    t0 = time.perf_counter()

    # Optional resume from attached last.pt
    ckpt_to_load = job["ckpt"]
    do_resume = False
    if resume_flag:
        try:
            last_p = L.find_input_artifact(f"{name}_last.pt")
            ckpt_to_load = str(last_p)
            do_resume = True
            print(f"[{name}] Resuming from {last_p}", flush=True)
        except FileNotFoundError:
            pass

    common_kw = dict(
        data=str(yaml_path), epochs=epochs, imgsz=job["imgsz"], batch=batch,
        seed=job["seed"], workers=2, save_period=5, project=str((out_dir / "runs").resolve()),
        name=name, exist_ok=True, device=dev, verbose=True,
        mosaic=1.0, close_mosaic=0 if smoke else 10, mixup=0.15,
        hsv_h=0.015, hsv_s=0.70, hsv_v=0.40,
        degrees=10.0, translate=0.10, scale=0.50, shear=2.0, fliplr=0.5, flipud=0.5,
    )
    if kind == "yolo":
        common_kw.update(optimizer="auto", patience=25, deterministic=True)
    else:
        common_kw.update(optimizer="AdamW", lr0=1e-4, lrf=0.01, warmup_epochs=0 if smoke else 2, patience=15, amp=(dev != "cpu"), deterministic=True)

    det_fallback = False
    while True:
        try:
            m = cls_fn(ckpt_to_load)
            if do_resume:
                m.train(resume=True)
            else:
                m.train(**common_kw)
            break
        except RuntimeError as e:
            msg = str(e)
            if "out of memory" in msg.lower() and batch > 4:
                batch = max(4, batch // 2)
                common_kw["batch"] = batch
                torch.cuda.empty_cache()
                print(f"[{name}] CUDA OOM -> retrying with batch={batch}", flush=True)
            elif common_kw.get("deterministic") and ("deterministic" in msg.lower() or "cublas" in msg.lower()):
                common_kw["deterministic"] = False
                det_fallback = True
                print(f"[{name}] Deterministic error -> setting deterministic=False", flush=True)
            else:
                raise

    train_s = time.perf_counter() - t0
    run_dir = Path(m.trainer.save_dir) if getattr(m, "trainer", None) is not None else (out_dir / "runs" / name)
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = run_dir / "weights" / "last.pt"
    shutil.copy(best_pt, out_dir / "weights" / f"{name}_best.pt")
    if (run_dir / "weights" / "last.pt").exists():
        shutil.copy(run_dir / "weights" / "last.pt", out_dir / "weights" / f"{name}_last.pt")
    for lf in ("results.csv", "args.yaml"):
        if (run_dir / lf).exists():
            shutil.copy(run_dir / lf, out_dir / "logs" / f"{name}_{lf}")
    shutil.rmtree(run_dir, ignore_errors=True)

    best_m = cls_fn(str(out_dir / "weights" / f"{name}_best.pt"))
    for sp_k in ("ival", "test"):
        pr = L.predict_split(best_m, splits[sp_k], imgsz=job["imgsz"], conf=0.001, max_det=300, device=dev)
        L.save_preds(pr, out_dir / "preds" / f"{name}_{sp_k}.json.gz")
    timing[name] = {"train_s": round(train_s, 1), "deterministic_fallback": det_fallback, "final_batch": batch}
    print(f"[{name}] Finished in {train_s/60:.1f} min", flush=True)

(out_dir / f"timing_{os.environ.get('CUDA_VISIBLE_DEVICES','cpu')}.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
'''
(WORK_ROOT / "nb01_worker.py").write_text(WORKER_SCRIPT, encoding="utf-8")

# On single-GPU / CPU smoke test, run only GPU0 first job sequentially
if SMOKE or torch.cuda.device_count() < 2:
    run_jobs = queues["gpu0"][:1] if SMOKE else (queues["gpu0"] + queues["gpu1"])
    env = os.environ.copy()
    if torch.cuda.device_count() == 1:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    subprocess.run(
        [sys.executable, str(WORK_ROOT / "nb01_worker.py"), json.dumps(run_jobs), str(OUT_DIR), str(yaml_path), str(data_root), "1" if SMOKE else "0", "1" if RESUME_FROM_INPUT else "0"],
        check=True, env=env,
    )
else:
    procs = []
    for gid, qname in (("0", "gpu0"), ("1", "gpu1")):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gid
        log_f = open(OUT_DIR / "logs" / f"worker_gpu{gid}.log", "w", encoding="utf-8")
        p = subprocess.Popen(
            [sys.executable, str(WORK_ROOT / "nb01_worker.py"), json.dumps(queues[qname]), str(OUT_DIR), str(yaml_path), str(data_root), "0", "1" if RESUME_FROM_INPUT else "0"],
            stdout=log_f, stderr=subprocess.STDOUT, env=env,
        )
        procs.append((gid, p, log_f, queues[qname]))

    warned = set()
    t_poll0 = time.time()
    while any(p.poll() is None for _, p, _, _ in procs):
        time.sleep(30)
        for gid, p, _, qjobs in procs:
            for j in qjobs:
                csv_p = OUT_DIR / "runs" / j["name"] / "results.csv"
                if j["name"] not in warned and csv_p.exists():
                    lines = csv_p.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
                    if len(lines) >= 3:
                        elapsed_min = (time.time() - csv_p.stat().st_ctime) / 60.0
                        done_ep = len(lines) - 1
                        proj_h = (elapsed_min / max(1, done_ep)) * j["epochs"] / 60.0
                        print(f"[GPU{gid} {j['name']}] Epoch {done_ep}/{j['epochs']} -> projected job time: {proj_h:.2f} h", flush=True)
                        if proj_h > 11.0:
                            print(f"WARNING: {j['name']} projected time ({proj_h:.2f} h) exceeds 11 h! Lower epochs and rerun.", flush=True)
                        warned.add(j["name"])
            log_p = OUT_DIR / "logs" / f"worker_gpu{gid}.log"
            tail = log_p.read_text(encoding="utf-8", errors="ignore").splitlines()[-2:] if log_p.exists() else []
            print(f"[GPU{gid} rc={p.poll()}]", " | ".join(tail), flush=True)
    for gid, p, log_f, _ in procs:
        log_f.close()
        assert p.returncode == 0, f"GPU{gid} worker failed with code {p.returncode}. Check worker_gpu{gid}.log"

# Merge timing files & remove empty Ultralytics runs tree
shutil.rmtree(OUT_DIR / "runs", ignore_errors=True)
merged_timing = {}
for tf in OUT_DIR.glob("timing_*.json"):
    merged_timing.update(json.loads(tf.read_text(encoding="utf-8")))
(OUT_DIR / "timing.json").write_text(json.dumps(merged_timing, indent=2), encoding="utf-8")
print("Merged timing:", json.dumps(merged_timing, indent=2))
"""
    return _make_nb(title, ['"ultralytics>=8.4,<8.5"', "pycocotools"], nb_name,
                    [("code", cfg), ("code", launch)])


def build_nb02() -> Path:
    title = (
        "# NB02: Full Held-Out Evaluation, Fusion Baselines, Sensitivity & Failure Analysis\n"
        "- **Accelerator:** CPU | **Internet:** Off\n"
        "- **Inputs:** `enisteper1/dataset-of-pcb-surface-defects-dspcbsd` + `NB01a (S1)` + `NB01b (S2)` + `NB01c (S3)`\n"
        "- **Reviewer Comments:** `R1.3`, `R1.4`, `R1.5`, `R1.8`, `R2.M2`, `R2.M3`, `R2.M4`, `R3.5`, `R3.6`, `R3.10`, `R3.13`, `R4.1`, `R4.3`, `R6.m1`, `R7.M4`, `R7.M5`, `R7.M6`, `R7.M7`, `R7.M11`, `R7.m8`"
    )
    cfg = (
        "# CONFIG\n"
        "SEEDS = [0, 1, 2]\n"
        "SMOKE = L.is_smoke()\n"
        "if SMOKE: SEEDS = [0]\n"
    )
    eval_code = """import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data_root = L.find_data_root()
splits = L.get_splits(data_root)
gt_ival = L.read_gt(splits["ival"])
gt_test = L.read_gt(splits["test"])

def load_job_preds(job_name):
    p_iv = L.find_input_artifact(f"{job_name}_ival.json.gz")
    p_te = L.find_input_artifact(f"{job_name}_test.json.gz")
    iv, te = L.load_preds(p_iv), L.load_preds(p_te)
    if SMOKE:
        iv = {p.stem: iv.get(p.stem, np.zeros((0, 6))) for p in splits["ival"]}
        te = {p.stem: te.get(p.stem, np.zeros((0, 6))) for p in splits["test"]}
    return iv, te

y_preds = {s: load_job_preds(f"yolo26n_s{s}") for s in SEEDS}
d_preds = {}
for s in SEEDS:
    try:
        d_preds[s] = load_job_preds(f"rtdetr_l_s{s}")
    except FileNotFoundError:
        if SMOKE:
            # In single-job smoke test, synthesize second track from perturbed YOLO preds
            iv_d = {k: v.copy() for k, v in y_preds[0][0].items()}
            te_d = {k: v.copy() for k, v in y_preds[0][1].items()}
            d_preds[s] = (iv_d, te_d)
        else:
            raise

# 1. Tune fusion hyperparameters strictly on seed-0 internal_val_1208 (never test_2051!)
best_cfg, grid_df = L.tune_fusion_on_ival(gt_ival, y_preds[0][0], d_preds[0][0])
grid_df.to_csv(OUT_DIR / "fusion_ival_grid.csv", index=False)
(OUT_DIR / "tuned_fusion_params.json").write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")
print("Tuned fusion params on ival:", json.dumps({k: {kk: v[kk] for kk in ("iou_thr", "w_detr", "skip_thr", "best_conf")} for k, v in best_cfg.items()}, indent=2))

# Sensitivity heatmap from ival grid (R7.M6)
sub_cd = grid_df[(grid_df["method"] == "CD-WBF") & (grid_df["skip_thr"] == best_cfg["CD-WBF"]["skip_thr"])]
if not sub_cd.empty:
    piv = sub_cd.pivot_table(index="iou_thr", columns="w_detr", values="mAP50_95")
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    im = ax.imshow(piv.values * 100.0, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([str(x) for x in piv.columns])
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([str(y) for y in piv.index])
    ax.set_xlabel("RT-DETR-L Weight (w_DETR, with w_YOLO = 1.0)")
    ax.set_ylabel("Fusion IoU Threshold")
    ax.set_title("CD-WBF Sensitivity on internal_val_1208 (mAP@50-95 %)")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]*100:.2f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, label="mAP@50-95 (%)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "Fig_Fusion_Sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

# 2. Evaluate single detectors & all fusion baselines on test_2051 across seeds
def build_fused_for_seed(method_key, iv_y, iv_d, te_y, te_d):
    cfg = best_cfg[method_key]
    iou, wd, sk = float(cfg["iou_thr"]), float(cfg["w_detr"]), float(cfg["skip_thr"])
    if method_key == "NMS":
        fn, kw = L.fuse_nms, dict(iou_thr=iou, skip_thr=sk)
    elif method_key == "Soft-NMS":
        fn, kw = L.fuse_soft_nms, dict(iou_thr=iou, skip_thr=sk)
    elif method_key == "Stock-WBF":
        fn, kw = L.fuse_wbf_stock, dict(weights=(1.0, wd), iou_thr=iou, skip_thr=sk)
    elif method_key == "v2-Deployed":
        return ({s: L.fuse_v2_deployed(iv_y[s], iv_d[s], weights=(1.0, wd), iou_thr=iou, skip_thr=0.01) for s in iv_y},
                {s: L.fuse_v2_deployed(te_y[s], te_d[s], weights=(1.0, wd), iou_thr=iou, skip_thr=0.01) for s in te_y})
    else:
        fn, kw = L.fuse_cdwbf, dict(weights=(1.0, wd), iou_thr=iou, skip_thr=sk)
    return L.fuse_split([iv_y, iv_d], fn, **kw), L.fuse_split([te_y, te_d], fn, **kw)

method_preds_test = {}
method_preds_ival = {}
for mname in ("YOLO26n", "RT-DETR-L"):
    method_preds_ival[mname] = {s: (y_preds[s][0] if mname == "YOLO26n" else d_preds[s][0]) for s in SEEDS}
    method_preds_test[mname] = {s: (y_preds[s][1] if mname == "YOLO26n" else d_preds[s][1]) for s in SEEDS}

for mkey in ("NMS", "Soft-NMS", "Stock-WBF", "v2-Deployed", "CD-WBF-Equal", "CD-WBF-Fixed15", "CD-WBF"):
    label = "CD-WBF-Tuned" if mkey == "CD-WBF" else mkey
    method_preds_ival[label], method_preds_test[label] = {}, {}
    for s in SEEDS:
        iv_f, te_f = build_fused_for_seed(mkey, y_preds[s][0], d_preds[s][0], y_preds[s][1], d_preds[s][1])
        method_preds_ival[label][s] = iv_f
        method_preds_test[label][s] = te_f

# Same-family control: YOLO26n s0 + s1
if len(SEEDS) >= 2:
    cfg_eq = best_cfg["CD-WBF-Equal"]
    iv_sf = L.fuse_split([y_preds[0][0], y_preds[1][0]], L.fuse_cdwbf, weights=(1.0, 1.0), iou_thr=float(cfg_eq["iou_thr"]), skip_thr=float(cfg_eq["skip_thr"]))
    te_sf = L.fuse_split([y_preds[0][1], y_preds[1][1]], L.fuse_cdwbf, weights=(1.0, 1.0), iou_thr=float(cfg_eq["iou_thr"]), skip_thr=float(cfg_eq["skip_thr"]))
    method_preds_ival["Same-Family-YOLO"] = {0: iv_sf}
    method_preds_test["Same-Family-YOLO"] = {0: te_sf}

# Larger single detectors (single seed 0)
for extra_name, job_id in (("YOLO26s", "yolo26s_s0"), ("YOLO26m", "yolo26m_s0"), ("YOLO26n@320", "yolo26n_320_s0")):
    try:
        iv_e, te_e = load_job_preds(job_id)
        method_preds_ival[extra_name] = {0: iv_e}
        method_preds_test[extra_name] = {0: te_e}
    except FileNotFoundError:
        print(f"Optional job {job_id} not attached; skipping {extra_name}.")

summary_rows, class_rows, scale_rows = [], [], []
eval_cache = {}
for mname, seed_dict in method_preds_test.items():
    s_list = sorted(seed_dict.keys())
    best_conf, _ = L.tune_conf_on_ival(gt_ival, method_preds_ival[mname][s_list[0]])
    for op_name, conf_val in (("conf025", 0.25), ("tuned", best_conf)):
        coco_res = [L.coco_eval(gt_test, seed_dict[s]) for s in s_list]
        prf_res = [L.prf_at_conf(gt_test, seed_dict[s], conf=conf_val) for s in s_list]
        eval_cache[(mname, op_name)] = (coco_res, prf_res, conf_val)
        m50 = L.seed_summary([r["mAP50"] for r in coco_res])
        m59 = L.seed_summary([r["mAP50_95"] for r in coco_res])
        ps = L.seed_summary([r["precision"] for r in prf_res])
        rs = L.seed_summary([r["recall"] for r in prf_res])
        f1s = L.seed_summary([r["f1"] for r in prf_res])
        summary_rows.append({
            "method": mname, "n_seeds": len(s_list), "operating_point": op_name, "conf_thr": conf_val,
            "mAP50_mean": round(m50["mean"], 4), "mAP50_std": round(m50["std"], 4),
            "mAP50_95_mean": round(m59["mean"], 4), "mAP50_95_std": round(m59["std"], 4),
            "precision_mean": round(ps["mean"], 4), "recall_mean": round(rs["mean"], 4),
            "f1_mean": round(f1s["mean"], 4), "f1_std": round(f1s["std"], 4),
            "tp_mean": round(float(np.mean([r["tp"] for r in prf_res])), 1),
            "fp_mean": round(float(np.mean([r["fp"] for r in prf_res])), 1),
            "fn_mean": round(float(np.mean([r["fn"] for r in prf_res])), 1),
            "gt_total": prf_res[0]["gt"],
        })
        if op_name == "tuned":
            for c in range(9):
                cn = L.CLASS_NAMES[c]
                class_rows.append({
                    "method": mname, "class_code": cn,
                    "ap50_mean": round(float(np.mean([r["per_class"][cn]["ap50"] for r in coco_res])), 4),
                    "ap50_std": round(float(np.std([r["per_class"][cn]["ap50"] for r in coco_res], ddof=1)) if len(s_list) > 1 else 0.0, 4),
                    "ap50_95_mean": round(float(np.mean([r["per_class"][cn]["ap50_95"] for r in coco_res])), 4),
                })
            for sc in ("micro", "meso", "macro", "all"):
                scale_rows.append({
                    "method": mname, "scale": sc,
                    "ap50_mean": round(float(np.mean([r["per_scale"][sc]["ap50"] for r in coco_res])), 4),
                    "ap50_95_mean": round(float(np.mean([r["per_scale"][sc]["ap50_95"] for r in coco_res])), 4),
                    "ar_mean": round(float(np.mean([r["per_scale"][sc]["ar"] for r in coco_res])), 4),
                })

pd.DataFrame(summary_rows).to_csv(OUT_DIR / "summary_single_and_fusion.csv", index=False)
pd.DataFrame(class_rows).to_csv(OUT_DIR / "per_class_metrics.csv", index=False)
pd.DataFrame(scale_rows).to_csv(OUT_DIR / "scale_wise_metrics.csv", index=False)

# 3. Statistical Tests: CD-WBF-Tuned vs baselines (R1.8, R3.5, R7.M11)
cd_coco, cd_prf, _ = eval_cache[("CD-WBF-Tuned", "tuned")]
stat_rows = []
raw_mc_p = []
for base in ("YOLO26n", "RT-DETR-L", "NMS", "Soft-NMS", "Stock-WBF", "CD-WBF-Equal", "YOLO26s", "YOLO26m"):
    if (base, "tuned") not in eval_cache:
        continue
    bc, bp, _ = eval_cache[(base, "tuned")]
    n_pair = min(len(cd_coco), len(bc))
    tt_map = L.paired_t([r["mAP50"] for r in cd_coco[:n_pair]], [r["mAP50"] for r in bc[:n_pair]]) if n_pair >= 2 else {"t_stat": np.nan, "p_value": np.nan, "mean_diff": cd_coco[0]["mAP50"] - bc[0]["mAP50"]}
    boot = L.paired_bootstrap_f1(cd_prf[0]["per_img_counts"], bp[0]["per_img_counts"])
    mc = L.mcnemar_test(cd_prf[0]["gt_hits"], bp[0]["gt_hits"])
    raw_mc_p.append(mc["p_value"])
    stat_rows.append({
        "comparison": f"CD-WBF-Tuned vs {base}",
        "map50_diff": round(tt_map["mean_diff"], 4),
        "map50_p_ttest": tt_map["p_value"],
        "f1_diff_s0": round(boot["diff"], 4),
        "f1_ci95": f"[{boot['ci95_lo']:.4f}, {boot['ci95_hi']:.4f}]",
        "f1_p_boot": boot["p_value"],
        "mcnemar_p_raw": mc["p_value"],
    })
holm_p = L.holm_correct(raw_mc_p)
for r, hp in zip(stat_rows, holm_p):
    r["mcnemar_p_holm"] = hp
pd.DataFrame(stat_rows).to_csv(OUT_DIR / "stat_tests.csv", index=False)

# 4. Confusion matrix & CS/CFO failure analysis (R3.6, R7.m8)
cd_s0 = method_preds_test["CD-WBF-Tuned"][0]
conf_cd = eval_cache[("CD-WBF-Tuned", "tuned")][2]
cmat = L.class_confusion_iou50(gt_test, cd_s0, conf=conf_cd)
cols = [L.CLASS_NAMES[i] for i in range(9)] + ["FN_missed"]
rows_idx = [L.CLASS_NAMES[i] for i in range(9)] + ["FP_bg"]
pd.DataFrame(cmat, index=rows_idx, columns=cols).to_csv(OUT_DIR / "confusion_matrix_iou50.csv")

# Select worst CS (6) and CFO (7) images by FP+FN count
fail_records = []
for p in splits["test"]:
    g = gt_test[p.stem][2]
    pr = cd_s0.get(p.stem, np.zeros((0, 6)))
    pr = pr[pr[:, 4] >= conf_cd] if len(pr) else pr
    has_cs_cfo = any(int(x[0]) in (6, 7) for x in g) or any(int(x[5]) in (6, 7) for x in pr)
    if has_cs_cfo:
        res_img = L.prf_at_conf({p.stem: gt_test[p.stem]}, {p.stem: pr}, conf=conf_cd)
        err = res_img["fp"] + res_img["fn"]
        if err > 0:
            fail_records.append((err, res_img["fp"], res_img["fn"], p))
fail_records.sort(key=lambda x: -x[0])
top_paths = [x[3] for x in fail_records[:6]]
if top_paths:
    titles = [f"{x[3].stem} (FP={x[1]}, FN={x[2]})" for x in fail_records[:6]]
    L.draw_failures(top_paths, gt_test, cd_s0, OUT_DIR / "Fig_Failure_CS_CFO.png", conf=conf_cd, cols=3, titles=titles)
(OUT_DIR / "failure_cases_cs_cfo.json").write_text(
    json.dumps([{"stem": x[3].stem, "fp": x[1], "fn": x[2]} for x in fail_records[:20]], indent=2),
    encoding="utf-8",
)
print("NB02 complete.")
"""
    return _make_nb(title, ["pycocotools", "ensemble-boxes"], "NB02_eval_fusion_cpu",
                    [("code", cfg), ("code", eval_code)])


def build_nb03() -> Path:
    title = (
        "# NB03: Pretrained SwinIR-light x2, 5-Way ARR/SR Ablation, Resolution Ladder & SAHI\n"
        "- **Accelerator:** GPU T4 | **Internet:** On (downloads SwinIR repo & DIV2K weights)\n"
        "- **Inputs:** `enisteper1/dataset-of-pcb-surface-defects-dspcbsd` + `NB01a (S1)` + `NB01b (S2)` + `NB02` `tuned_fusion_params.json`\n"
        "- **Reviewer Comments:** `R1.2`, `R1.7`, `R2.M1`, `R2.M2`, `R2.M4`, `R3.4`, `R3.8`, `R3.9`, `R3.13`, `R4.2`, `R5.1`, `R5.2`, `R7.M2`, `R7.M3`"
    )
    cfg = (
        "# CONFIG\n"
        "SEEDS = [0, 1, 2]\n"
        "SMOKE = L.is_smoke()\n"
        "if SMOKE: SEEDS = [0]\n"
    )
    ablation_code = """import cv2, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from ultralytics import YOLO, RTDETR

data_root = L.find_data_root()
splits = L.get_splits(data_root)
gt_ival = L.read_gt(splits["ival"])
gt_test = L.read_gt(splits["test"])
dev = 0 if torch.cuda.is_available() else "cpu"

swinir = L.SwinIRx2(WORK_ROOT / "swinir_cache", device="cuda" if torch.cuda.is_available() else "cpu")

# Load tuned fusion params from NB02 if available
try:
    fuse_cfg = json.loads(L.find_input_artifact("tuned_fusion_params.json").read_text(encoding="utf-8"))["CD-WBF"]
except FileNotFoundError:
    fuse_cfg = {"iou_thr": 0.5, "w_detr": 1.5, "skip_thr": 0.001, "best_conf": 0.25}

# Cache SR images on disk & measure exact preprocessing timings
sr_cache = WORK_ROOT / "sr_cache"
for sub in ("bicubic_test", "enh_bicubic_test", "swinir_test", "swinir_ival", "bicubic_ival"):
    (sr_cache / sub).mkdir(parents=True, exist_ok=True)

def _time_fn(fn, imgs, sync_cuda=False):
    for im in imgs[:5]:
        _ = fn(im)
    if sync_cuda and torch.cuda.is_available(): torch.cuda.synchronize()
    t0 = time.perf_counter()
    for im in imgs[:50]:
        _ = fn(im)
    if sync_cuda and torch.cuda.is_available(): torch.cuda.synchronize()
    return ((time.perf_counter() - t0) * 1000.0) / min(50, len(imgs))

sample_test_imgs = [cv2.imread(str(p)) for p in splits["test"][:50]]
sr_timing = {
    "arr_cpu_ms": round(_time_fn(L.arr_features, sample_test_imgs), 3),
    "bicubic_cpu_ms": round(_time_fn(L.bicubic_unsharp_x2, sample_test_imgs), 3),
    "enhanced_bicubic_cpu_ms": round(_time_fn(L.enhanced_bicubic_x2, sample_test_imgs), 3),
    "swinir_gpu_ms": round(_time_fn(swinir, sample_test_imgs, sync_cuda=True), 3),
}
(OUT_DIR / "sr_timing.json").write_text(json.dumps(sr_timing, indent=2), encoding="utf-8")
print("SR timing:", sr_timing)

# Generate SR images for test (and ival for gate calibration)
def ensure_sr(paths, folder, fn):
    out_paths = []
    for p in paths:
        dp = folder / f"{p.stem}.png"
        if not dp.exists():
            cv2.imwrite(str(dp), fn(cv2.imread(str(p))))
        out_paths.append(dp)
    return out_paths

test_bic = ensure_sr(splits["test"], sr_cache / "bicubic_test", L.bicubic_unsharp_x2)
test_enh = ensure_sr(splits["test"], sr_cache / "enh_bicubic_test", L.enhanced_bicubic_x2)
test_swin = ensure_sr(splits["test"], sr_cache / "swinir_test", swinir)
ival_swin = ensure_sr(splits["ival"], sr_cache / "swinir_ival", swinir)

# Predict per seed on direct, bicubic, swinir (+ enhanced_bicubic for seed 0)
preds = {"direct": {}, "bicubic": {}, "swinir": {}, "enh_bicubic": {}}
for s in SEEDS:
    yw = L.find_input_artifact(f"yolo26n_s{s}_best.pt")
    ym = YOLO(str(yw))
    try:
        dw = L.find_input_artifact(f"rtdetr_l_s{s}_best.pt")
        dm = RTDETR(str(dw))
    except FileNotFoundError:
        dm = None
    for reg_name, path_list in (("direct", splits["test"]), ("bicubic", test_bic), ("swinir", test_swin)):
        yp = L.predict_split(ym, path_list, imgsz=640, conf=0.001, max_det=300, device=dev)
        dp = L.predict_split(dm, path_list, imgsz=640, conf=0.001, max_det=300, device=dev) if dm else {k: v.copy() for k, v in yp.items()}
        fp = L.fuse_split([yp, dp], L.fuse_cdwbf, weights=(1.0, float(fuse_cfg["w_detr"])), iou_thr=float(fuse_cfg["iou_thr"]), skip_thr=float(fuse_cfg["skip_thr"]))
        preds[reg_name][s] = {"YOLO26n": yp, "RT-DETR-L": dp, "CD-WBF": fp}
    if s == 0:
        yp_e = L.predict_split(ym, test_enh, imgsz=640, conf=0.001, max_det=300, device=dev)
        dp_e = L.predict_split(dm, test_enh, imgsz=640, conf=0.001, max_det=300, device=dev) if dm else {k: v.copy() for k, v in yp_e.items()}
        fp_e = L.fuse_split([yp_e, dp_e], L.fuse_cdwbf, weights=(1.0, float(fuse_cfg["w_detr"])), iou_thr=float(fuse_cfg["iou_thr"]), skip_thr=float(fuse_cfg["skip_thr"]))
        preds["enh_bicubic"][0] = {"YOLO26n": yp_e, "RT-DETR-L": dp_e, "CD-WBF": fp_e}

# Fit learned logistic gate on train_7000 -> calibrate threshold on internal_val_1208 -> test on test_2051
def extract_X_y(paths, gt_map):
    X, y = [], []
    for p in paths:
        ft = L.arr_features(cv2.imread(str(p)))
        X.append([ft["d_edge"], ft["sigma_contrast"], ft["eta_hf"], np.log1p(ft["lap_var"])])
        y.append(int(L.oracle_route(gt_map[p.stem][2])))
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=int)

gt_train = L.read_gt(splits["train"])
X_tr, y_tr = extract_X_y(splits["train"], gt_train)
X_iv, y_iv = extract_X_y(splits["ival"], gt_ival)
X_te, y_te = extract_X_y(splits["test"], gt_test)

clf = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
p_iv = clf.predict_proba(X_iv)[:, 1]
p_te = clf.predict_proba(X_te)[:, 1]
oracle_rate_iv = float(np.mean(y_iv))
thr_learned = float(np.quantile(p_iv, 1.0 - oracle_rate_iv))
learned_flags = (p_te >= thr_learned).tolist()
v2_flags = [L.arr_route_v2({"d_edge": r[0], "sigma_contrast": r[1], "eta_hf": r[2]}) for r in X_te]
orc_flags = y_te.astype(bool).tolist()

def gate_metrics(name, flags, scores):
    yt, yp = np.asarray(orc_flags, int), np.asarray(flags, int)
    tp = int(np.sum((yt == 1) & (yp == 1))); fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0))); tn = int(np.sum((yt == 0) & (yp == 0)))
    pr = tp / (tp + fp) if (tp + fp) else 0.0
    rc = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
    return {
        "gate_name": name, "test_sr_rate": round(float(np.mean(yp)), 4), "oracle_sr_rate": round(float(np.mean(yt)), 4),
        "accuracy": round(float(np.mean(yt == yp)), 4), "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4),
        "kappa": round(L.cohens_kappa(yt, yp), 4), "roc_auc": round(L.roc_auc_safe(yt, scores), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }

gate_df = pd.DataFrame([
    gate_metrics("v2_paper_thresholds", v2_flags, [1.0 - r[2] for r in X_te]),
    gate_metrics("learned_logistic_ival_matched", learned_flags, p_te),
])
gate_df.to_csv(OUT_DIR / "arr_gate_agreement.csv", index=False)
print("\\nGate Agreement:\\n", gate_df.to_string(index=False))

# Compose routing conditions from cached predictions
stems_te = [p.stem for p in splits["test"]]
def compose_route(flags, seed, det, sr_reg="swinir"):
    return {st: (preds[sr_reg][seed][det][st] if fl else preds["direct"][seed][det][st]) for st, fl in zip(stems_te, flags)}

abl_rows = []
cond_defs = [
    ("C0_NoSR", [False] * len(stems_te), "direct", 0.0),
    ("C1a_Blanket_BicubicUnsharp", [True] * len(stems_te), "bicubic", sr_timing["bicubic_cpu_ms"]),
    ("C2_Blanket_SwinIRx2", [True] * len(stems_te), "swinir", sr_timing["swinir_gpu_ms"]),
    ("C3_v2_Gate_SwinIRx2", v2_flags, "swinir", sr_timing["arr_cpu_ms"] + np.mean(v2_flags) * sr_timing["swinir_gpu_ms"]),
    ("C4_Learned_Gate_SwinIRx2", learned_flags, "swinir", sr_timing["arr_cpu_ms"] + np.mean(learned_flags) * sr_timing["swinir_gpu_ms"]),
    ("C6_Oracle_Routing_SwinIRx2", orc_flags, "swinir", np.mean(orc_flags) * sr_timing["swinir_gpu_ms"]),
]
for cname, fl, sreg, p_ms in cond_defs:
    for det in ("YOLO26n", "RT-DETR-L", "CD-WBF"):
        evs = [L.coco_eval(gt_test, compose_route(fl, s, det, sreg)) for s in SEEDS]
        abl_rows.append({
            "condition": cname, "detector": det,
            "sr_rate_pct": round(100.0 * float(np.mean(fl)), 2),
            "preproc_gpu_ms": round(float(p_ms), 3),
            "mAP50": round(float(np.mean([e["mAP50"] for e in evs])), 4),
            "mAP50_std": round(float(np.std([e["mAP50"] for e in evs], ddof=1)) if len(SEEDS) > 1 else 0.0, 4),
            "mAP50_95": round(float(np.mean([e["mAP50_95"] for e in evs])), 4),
            "micro_ap50": round(float(np.mean([e["per_scale"]["micro"]["ap50"] for e in evs])), 4),
            "cs_ap50": round(float(np.mean([e["per_class"]["CS"]["ap50"] for e in evs])), 4),
            "cfo_ap50": round(float(np.mean([e["per_class"]["CFO"]["ap50"] for e in evs])), 4),
        })

# Extra C1b (Enhanced Bicubic w/ CLAHE) for seed 0
for det in ("YOLO26n", "RT-DETR-L", "CD-WBF"):
    e = L.coco_eval(gt_test, preds["enh_bicubic"][0][det])
    abl_rows.append({
        "condition": "C1b_Blanket_EnhancedBicubic", "detector": det, "sr_rate_pct": 100.0,
        "preproc_gpu_ms": sr_timing["enhanced_bicubic_cpu_ms"],
        "mAP50": round(e["mAP50"], 4), "mAP50_std": 0.0, "mAP50_95": round(e["mAP50_95"], 4),
        "micro_ap50": round(e["per_scale"]["micro"]["ap50"], 4),
        "cs_ap50": round(e["per_class"]["CS"]["ap50"], 4), "cfo_ap50": round(e["per_class"]["CFO"]["ap50"], 4),
    })

# C5 Random Routing at C4 rate (5 RNG seeds on seed-0 detectors)
c4_rate = float(np.mean(learned_flags))
for det in ("YOLO26n", "RT-DETR-L", "CD-WBF"):
    r_evs = []
    for rseed in range(5):
        rng = np.random.default_rng(100 + rseed)
        rflags = (rng.random(len(stems_te)) < c4_rate).tolist()
        r_evs.append(L.coco_eval(gt_test, compose_route(rflags, 0, det, "swinir")))
    abl_rows.append({
        "condition": "C5_Random_Routing_5seed", "detector": det,
        "sr_rate_pct": round(100.0 * c4_rate, 2),
        "preproc_gpu_ms": round(c4_rate * sr_timing["swinir_gpu_ms"], 3),
        "mAP50": round(float(np.mean([e["mAP50"] for e in r_evs])), 4),
        "mAP50_std": round(float(np.std([e["mAP50"] for e in r_evs], ddof=1)), 4),
        "mAP50_95": round(float(np.mean([e["mAP50_95"] for e in r_evs])), 4),
        "micro_ap50": round(float(np.mean([e["per_scale"]["micro"]["ap50"] for e in r_evs])), 4),
        "cs_ap50": round(float(np.mean([e["per_class"]["CS"]["ap50"] for e in r_evs])), 4),
        "cfo_ap50": round(float(np.mean([e["per_class"]["CFO"]["ap50"] for e in r_evs])), 4),
    })

pd.DataFrame(abl_rows).to_csv(OUT_DIR / "arr_sr_ablation.csv", index=False)

# Resolution ladder: YOLO26n@320 vs @640 (R1.7)
lad_rows = []
for sz, jname in ((640, "yolo26n_s0"), (320, "yolo26n_320_s0")):
    try:
        pr = L.load_preds(L.find_input_artifact(f"{jname}_test.json.gz"))
        if SMOKE: pr = {p.stem: pr.get(p.stem, np.zeros((0, 6))) for p in splits["test"]}
        ev = L.coco_eval(gt_test, pr)
        lad_rows.append({"imgsz": sz, "mAP50": round(ev["mAP50"], 4), "mAP50_95": round(ev["mAP50_95"], 4), "micro_ap50": round(ev["per_scale"]["micro"]["ap50"], 4)})
    except FileNotFoundError:
        pass
pd.DataFrame(lad_rows).to_csv(OUT_DIR / "resolution_ladder.csv", index=False)

# Full-test SAHI (YOLO26n s0, slice=112, overlap=0.25) (R2.M2)
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
y0_pt = str(L.find_input_artifact("yolo26n_s0_best.pt"))
sahi_m = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=y0_pt, confidence_threshold=0.001, device="cuda:0" if torch.cuda.is_available() else "cpu")
sahi_preds = {}
t_sahi0 = time.perf_counter()
for p in splits["test"]:
    im = cv2.imread(str(p))
    h, w = im.shape[:2]
    res = get_sliced_prediction(str(p), sahi_m, slice_height=112, slice_width=112, overlap_height_ratio=0.25, overlap_width_ratio=0.25, perform_standard_pred=True, verbose=0)
    rows_b = [[o.bbox.minx / w, o.bbox.miny / h, o.bbox.maxx / w, o.bbox.maxy / h, o.score.value, o.category.id] for o in res.object_prediction_list]
    sahi_preds[p.stem] = np.asarray(rows_b, dtype=np.float64) if rows_b else np.zeros((0, 6), dtype=np.float64)
sahi_ms = ((time.perf_counter() - t_sahi0) * 1000.0) / len(splits["test"])
ev_sahi = L.coco_eval(gt_test, sahi_preds)
prf_sahi = L.prf_at_conf(gt_test, sahi_preds, conf=0.25)
pd.DataFrame([{
    "method": "YOLO26n_SAHI_112", "mAP50": round(ev_sahi["mAP50"], 4), "mAP50_95": round(ev_sahi["mAP50_95"], 4),
    "micro_ap50": round(ev_sahi["per_scale"]["micro"]["ap50"], 4),
    "precision": round(prf_sahi["precision"], 4), "recall": round(prf_sahi["recall"], 4), "f1": round(prf_sahi["f1"], 4),
    "gpu_ms_per_img": round(sahi_ms, 2),
}]).to_csv(OUT_DIR / "sahi_full_test.csv", index=False)
print("NB03 complete.")
"""
    return _make_nb(title, ['"ultralytics>=8.4,<8.5"', "pycocotools", "ensemble-boxes", "sahi", "timm", "scikit-learn"],
                    "NB03_arr_sr_ablation_gpu", [("code", cfg), ("code", ablation_code)])


def build_nb04() -> Path:
    title = (
        "# NB04: SR-Consistent Training (SwinIR-light x2): Case A vs Case B Decision Test\n"
        "- **Accelerator:** GPU T4 x2 | **Internet:** On\n"
        "- **Inputs:** `enisteper1/dataset-of-pcb-surface-defects-dspcbsd` + `NB01a (S1)` (`yolo26n_s{0,1}_test.json.gz`) + `NB03` (`arr_gate_agreement.csv` optional)\n"
        "- **Reviewer Comments:** `R1.2`, `R2.M1`, `R3.9`, `R4.2`, `R7.M2`, `R7.M3`"
    )
    cfg = (
        "# CONFIG\n"
        "SEEDS = [0, 1]\n"
        "SMOKE = L.is_smoke()\n"
        "if SMOKE: SEEDS = [0]\n"
    )
    code = """import shutil, subprocess
import cv2, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from ultralytics import YOLO

data_root = L.find_data_root()
splits = L.get_splits(data_root)
sr_root = WORK_ROOT / "sr_data"
dev = 0 if torch.cuda.is_available() else "cpu"

swinir = L.SwinIRx2(WORK_ROOT / "swinir_cache", device="cuda" if torch.cuda.is_available() else "cpu")

# 1. Materialize SwinIR-light x2 dataset (or subset in SMOKE) + labels
for sp_name, paths in splits.items():
    sub_dir = "train" if sp_name in ("train", "ival") else "val"
    (sr_root / "images" / sub_dir).mkdir(parents=True, exist_ok=True)
    (sr_root / "labels" / sub_dir).mkdir(parents=True, exist_ok=True)
    for p in paths:
        out_im = sr_root / "images" / sub_dir / f"{p.stem}.png"
        if not out_im.exists():
            cv2.imwrite(str(out_im), swinir(cv2.imread(str(p))))
        src_lbl = L.label_path_for_image(p)
        dst_lbl = sr_root / "labels" / sub_dir / f"{p.stem}.txt"
        if src_lbl.exists() and not dst_lbl.exists():
            shutil.copy(src_lbl, dst_lbl)

# Build yaml pointing to sr_data
sr_split_dir = WORK_ROOT / "sr_splits"
sr_split_dir.mkdir(parents=True, exist_ok=True)
for sp_name, paths in splits.items():
    sub_dir = "train" if sp_name in ("train", "ival") else "val"
    (sr_split_dir / f"{sp_name}.txt").write_text(
        "\\n".join((sr_root / "images" / sub_dir / f"{p.stem}.png").resolve().as_posix() for p in paths) + "\\n",
        encoding="utf-8",
    )
names_block = "\\n".join(f"  {i}: {L.CLASS_NAMES[i]}" for i in range(9))
sr_yaml = sr_split_dir / "data.yaml"
sr_yaml.write_text(
    f"path: {sr_split_dir.resolve().as_posix()}\\n"
    f"train: {(sr_split_dir / 'train.txt').resolve().as_posix()}\\n"
    f"val: {(sr_split_dir / 'ival.txt').resolve().as_posix()}\\n"
    f"test: {(sr_split_dir / 'test.txt').resolve().as_posix()}\\n"
    f"nc: 9\\nnames:\\n{names_block}\\n",
    encoding="utf-8",
)

# 2. Train YOLO26n seeds 0 & 1 on SR train_7000
TRAIN_SR = '''import os, shutil, sys
from pathlib import Path
import torch
sys.path.insert(0, os.getcwd())
import pcb_rev_lib as L
from ultralytics import YOLO

seed = int(sys.argv[1])
sr_yaml = sys.argv[2]
out_dir = Path(sys.argv[3])
smoke = sys.argv[4] == "1"
dev = 0 if torch.cuda.is_available() else "cpu"
m = YOLO("yolo26n.pt")
m.train(
    data=sr_yaml, epochs=1 if smoke else 80, imgsz=640, batch=4 if smoke else 16,
    seed=seed, optimizer="auto", patience=25, deterministic=True, workers=2, save_period=5,
    project=str((out_dir / "runs").resolve()), name=f"yolo26n_sr_s{seed}", exist_ok=True, device=dev,
    mosaic=1.0, close_mosaic=0 if smoke else 10, mixup=0.15,
    hsv_h=0.015, hsv_s=0.70, hsv_v=0.40, degrees=10.0, translate=0.10, scale=0.50, shear=2.0, fliplr=0.5, flipud=0.5,
)
run_dir_sr = Path(m.trainer.save_dir) if getattr(m, "trainer", None) is not None else (out_dir / "runs" / f"yolo26n_sr_s{seed}")
best = run_dir_sr / "weights" / "best.pt"
if not best.exists():
    best = run_dir_sr / "weights" / "last.pt"
(out_dir / "weights").mkdir(exist_ok=True)
shutil.copy(best, out_dir / "weights" / f"yolo26n_sr_s{seed}_best.pt")
shutil.rmtree(run_dir_sr, ignore_errors=True)
'''
(WORK_ROOT / "nb04_train_sr.py").write_text(TRAIN_SR, encoding="utf-8")

if SMOKE or torch.cuda.device_count() < 2:
    for s in SEEDS:
        subprocess.run([sys.executable, str(WORK_ROOT / "nb04_train_sr.py"), str(s), str(sr_yaml), str(OUT_DIR), "1" if SMOKE else "0"], check=True)
else:
    procs = []
    for gid, s in enumerate(SEEDS):
        env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = str(gid)
        procs.append(subprocess.Popen([sys.executable, str(WORK_ROOT / "nb04_train_sr.py"), str(s), str(sr_yaml), str(OUT_DIR), "0"], env=env))
    for p in procs:
        p.wait()
        assert p.returncode == 0

# 3. Evaluate SR-trained vs Direct-trained on test_2051
gt_ival = L.read_gt(splits["ival"])
gt_test = L.read_gt(splits["test"])
gt_train = L.read_gt(splits["train"])

sr_test_paths = [sr_root / "images" / "val" / f"{p.stem}.png" for p in splits["test"]]
direct_evs, sr_evs = [], []
sr_preds = {}
dir_preds = {}
for s in SEEDS:
    sm = YOLO(str(OUT_DIR / "weights" / f"yolo26n_sr_s{s}_best.pt"))
    sp = L.predict_split(sm, sr_test_paths, imgsz=640, conf=0.001, max_det=300, device=dev)
    L.save_preds(sp, OUT_DIR / f"yolo26n_sr_s{s}_test.json.gz")
    sr_preds[s] = sp
    sr_evs.append(L.coco_eval(gt_test, sp))

    dp = L.load_preds(L.find_input_artifact(f"yolo26n_s{s}_test.json.gz"))
    if SMOKE: dp = {p.stem: dp.get(p.stem, np.zeros((0, 6))) for p in splits["test"]}
    dir_preds[s] = dp
    direct_evs.append(L.coco_eval(gt_test, dp))

# Oracle and Learned-Gate hybrids
def _feats(paths, gmap):
    X, y = [], []
    for p in paths:
        ft = L.arr_features(cv2.imread(str(p)))
        X.append([ft["d_edge"], ft["sigma_contrast"], ft["eta_hf"], np.log1p(ft["lap_var"])])
        y.append(int(L.oracle_route(gmap[p.stem][2])))
    return np.asarray(X), np.asarray(y)

X_tr, y_tr = _feats(splits["train"], gt_train)
X_iv, y_iv = _feats(splits["ival"], gt_ival)
X_te, y_te = _feats(splits["test"], gt_test)
clf = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
thr = float(np.quantile(clf.predict_proba(X_iv)[:, 1], 1.0 - float(np.mean(y_iv))))
learned_fl = clf.predict_proba(X_te)[:, 1] >= thr
oracle_fl = y_te.astype(bool)

stems_te = [p.stem for p in splits["test"]]
orc_evs = [L.coco_eval(gt_test, {st: (sr_preds[s][st] if fl else dir_preds[s][st]) for st, fl in zip(stems_te, oracle_fl)}) for s in SEEDS]
lrn_evs = [L.coco_eval(gt_test, {st: (sr_preds[s][st] if fl else dir_preds[s][st]) for st, fl in zip(stems_te, learned_fl)}) for s in SEEDS]

def summarize(name, ev_list):
    return {
        "regime": name,
        "mAP50_mean": round(float(np.mean([e["mAP50"] for e in ev_list])), 4),
        "mAP50_95_mean": round(float(np.mean([e["mAP50_95"] for e in ev_list])), 4),
        "micro_ap50_mean": round(float(np.mean([e["per_scale"]["micro"]["ap50"] for e in ev_list])), 4),
        "meso_ap50_mean": round(float(np.mean([e["per_scale"]["meso"]["ap50"] for e in ev_list])), 4),
        "macro_ap50_mean": round(float(np.mean([e["per_scale"]["macro"]["ap50"] for e in ev_list])), 4),
        "cs_ap50_mean": round(float(np.mean([e["per_class"]["CS"]["ap50"] for e in ev_list])), 4),
        "cfo_ap50_mean": round(float(np.mean([e["per_class"]["CFO"]["ap50"] for e in ev_list])), 4),
    }

df_res = pd.DataFrame([
    summarize("Direct_Trained_Direct_Test", direct_evs),
    summarize("SwinIR_Trained_SR_Test", sr_evs),
    summarize("Hybrid_Oracle_SwinIR_Direct", orc_evs),
    summarize("Hybrid_LearnedGate_SwinIR_Direct", lrn_evs),
])
df_res.to_csv(OUT_DIR / "sr_consistent_results.csv", index=False)
print(df_res.to_string(index=False))

cond1 = all((sr_evs[i]["per_scale"]["micro"]["ap50"] - direct_evs[i]["per_scale"]["micro"]["ap50"]) >= 0.01 and (sr_evs[i]["mAP50"] >= direct_evs[i]["mAP50"]) for i in range(len(SEEDS)))
(OUT_DIR / "case_decision_metrics.json").write_text(json.dumps({
    "cond1_sr_beats_direct_micro_1pt_both_seeds": bool(cond1),
    "per_seed_micro_diff_pt": [round((sr_evs[i]["per_scale"]["micro"]["ap50"] - direct_evs[i]["per_scale"]["micro"]["ap50"]) * 100.0, 2) for i in range(len(SEEDS))],
    "per_seed_map50_diff_pt": [round((sr_evs[i]["mAP50"] - direct_evs[i]["mAP50"]) * 100.0, 2) for i in range(len(SEEDS))],
}, indent=2), encoding="utf-8")
shutil.rmtree(OUT_DIR / "runs", ignore_errors=True)
shutil.rmtree(sr_root, ignore_errors=True)
"""
    return _make_nb(title, ['"ultralytics>=8.4,<8.5"', "pycocotools", "timm", "scikit-learn"],
                    "NB04_sr_consistent_training_gpu", [("code", cfg), ("code", code)])


def build_nb05() -> Path:
    title = (
        "# NB05: End-to-End GPU Latency, Concurrency, VRAM & Power Profiling\n"
        "- **Accelerator:** GPU T4 x2 (or local RTX 2050) | **Internet:** On (for SwinIR weights)\n"
        "- **Inputs:** `enisteper1/dataset-of-pcb-surface-defects-dspcbsd` + `NB01a (S1)` + `NB01b (S2)` + `NB01c (S3)` (`yolo26n_s0`, `rtdetr_l_s0`, `yolo26s_s0`, `yolo26m_s0`)\n"
        "- **Reviewer Comments:** `R1.5`, `R2.M5`, `R3.11`, `R4.5`, `R5.3`, `R6.m2`, `R7.M7`, `R7.M9`, `R7.M10`, `R7.m2`"
    )
    cfg = (
        "# CONFIG\n"
        "WARMUP = 20\n"
        "RUNS = 300\n"
        "SUSTAINED_N = 1000\n"
        "ROUTING_SR_RATE = 0.4487  # Updated in NB08 from NB03 observed C4 rate\n"
        "SMOKE = L.is_smoke()\n"
        "if SMOKE: WARMUP, RUNS, SUSTAINED_N = 2, 10, 20\n"
    )
    code = """import threading, subprocess
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, pandas as pd
from ultralytics import YOLO, RTDETR

data_root = L.find_data_root()
splits = L.get_splits(data_root)
sample_imgs = [cv2.imread(str(p)) for p in splits["test"][:50]]
dev = 0 if torch.cuda.is_available() else "cpu"
n_gpus = torch.cuda.device_count()
gpu_name = torch.cuda.get_device_name(0) if n_gpus else "CPU"

y0_p = str(L.find_input_artifact("yolo26n_s0_best.pt"))
d0_p = str(L.find_input_artifact("rtdetr_l_s0_best.pt"))
swinir = L.SwinIRx2(WORK_ROOT / "swinir_cache", device="cuda" if n_gpus else "cpu")

def stats_ms(arr_ms, vram_mb=0.0):
    a = np.asarray(arr_ms, dtype=np.float64)
    m = float(np.mean(a))
    return {
        "mean_ms": round(m, 3), "std_ms": round(float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, 3),
        "p50_ms": round(float(np.percentile(a, 50)), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
        "fps": round(1000.0 / m, 2) if m > 0 else 0.0, "vram_mb": round(vram_mb, 1),
    }

def bench_fn(fn, warmup=WARMUP, runs=RUNS):
    for i in range(warmup):
        fn(sample_imgs[i % len(sample_imgs)])
    if n_gpus:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    ts = []
    for i in range(runs):
        t0 = time.perf_counter()
        fn(sample_imgs[i % len(sample_imgs)])
        if n_gpus:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    vram = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if n_gpus else 0.0
    return stats_ms(ts, vram)

# 1. Stage-wise timings
y_fp32 = YOLO(y0_p)
d_fp32 = RTDETR(d0_p)
stage_rows = [
    {"stage": "ARR_Gate", "device": "CPU", "precision": "FP32", "batch": 1, "warmup": WARMUP, "runs": RUNS, **bench_fn(L.arr_features)},
    {"stage": "Resize_640", "device": "CPU", "precision": "UINT8", "batch": 1, "warmup": WARMUP, "runs": RUNS, **bench_fn(lambda im: cv2.resize(im, (640, 640)))},
    {"stage": "Bicubic_Unsharp_2x", "device": "CPU", "precision": "UINT8", "batch": 1, "warmup": WARMUP, "runs": RUNS, **bench_fn(L.bicubic_unsharp_x2)},
    {"stage": "SwinIR_light_2x", "device": gpu_name, "precision": "FP32", "batch": 1, "warmup": WARMUP, "runs": RUNS, **bench_fn(swinir)},
]

imgs640 = [cv2.resize(im, (640, 640)) for im in sample_imgs]
def run_det(m, half=False, d_idx=0):
    use_dev = d_idx if n_gpus else "cpu"
    def _f(im):
        im640 = cv2.resize(im, (640, 640)) if im.shape[:2] != (640, 640) else im
        return m.predict(source=im640, imgsz=640, conf=0.001, max_det=300, device=use_dev, half=half, verbose=False)[0].boxes
    return _f

stage_rows.append({"stage": "YOLO26n", "device": gpu_name, "precision": "FP32", "batch": 1, "warmup": WARMUP, "runs": RUNS, **bench_fn(run_det(y_fp32, False))})
stage_rows.append({"stage": "RT-DETR-L", "device": gpu_name, "precision": "FP32", "batch": 1, "warmup": WARMUP, "runs": RUNS, **bench_fn(run_det(d_fp32, False))})
if n_gpus:
    stage_rows.append({"stage": "YOLO26n", "device": gpu_name, "precision": "FP16", "batch": 1, "warmup": WARMUP, "runs": RUNS, **bench_fn(run_det(y_fp32, True))})
    stage_rows.append({"stage": "RT-DETR-L", "device": gpu_name, "precision": "FP16", "batch": 1, "warmup": WARMUP, "runs": RUNS, **bench_fn(run_det(d_fp32, True))})

for extra in ("yolo26s_s0_best.pt", "yolo26m_s0_best.pt"):
    try:
        ep = str(L.find_input_artifact(extra))
        em = YOLO(ep)
        stage_rows.append({"stage": extra.split("_")[0].upper(), "device": gpu_name, "precision": "FP32", "batch": 1, "warmup": WARMUP, "runs": RUNS, **bench_fn(run_det(em, False))})
    except FileNotFoundError:
        pass

pd.DataFrame(stage_rows).to_csv(OUT_DIR / "latency_stages.csv", index=False)

# 2. E2E Routes with 10 Hz nvidia-smi power sampler
power_samples = []
stop_pwr = threading.Event()
def pwr_sampler():
    while not stop_pwr.is_set():
        try:
            out = subprocess.check_output(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True, timeout=1)
            for line in out.strip().splitlines():
                power_samples.append(float(line.strip()))
        except Exception:
            break
        time.sleep(0.1)

if n_gpus:
    threading.Thread(target=pwr_sampler, daemon=True).start()

# Separate model instances for thread safety
y_inst = YOLO(y0_p)
d_inst = RTDETR(d0_p)
s1 = torch.cuda.Stream(device=0) if n_gpus else None
s2 = torch.cuda.Stream(device=0) if n_gpus else None

def _to_arr(boxes):
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 6))
    return np.column_stack([boxes.xyxyn.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()])

def prep_route(im, route):
    _ = L.arr_features(im)
    if route == "Direct":
        return im
    if route == "Bicubic_SR":
        return L.bicubic_unsharp_x2(im)
    return swinir(im)

def e2e_seq(im, route):
    inp = prep_route(im, route)
    yb = y_inst.predict(source=inp, imgsz=640, conf=0.001, max_det=300, device=dev, verbose=False)[0].boxes
    db = d_inst.predict(source=inp, imgsz=640, conf=0.001, max_det=300, device=dev, verbose=False)[0].boxes
    return L.fuse_cdwbf([_to_arr(yb), _to_arr(db)])

def e2e_concurrent_1gpu(im, route):
    inp = prep_route(im, route)
    def run_y():
        with torch.cuda.stream(s1):
            return _to_arr(y_inst.predict(source=inp, imgsz=640, conf=0.001, max_det=300, device=0, verbose=False)[0].boxes)
    def run_d():
        with torch.cuda.stream(s2):
            return _to_arr(d_inst.predict(source=inp, imgsz=640, conf=0.001, max_det=300, device=0, verbose=False)[0].boxes)
    with ThreadPoolExecutor(max_workers=2) as ex:
        fy = ex.submit(run_y); fd = ex.submit(run_d)
        ya, da = fy.result(), fd.result()
    torch.cuda.synchronize()
    return L.fuse_cdwbf([ya, da])

e2e_rows = []
for route in ("Direct", "Bicubic_SR", "SwinIR_SR"):
    e2e_rows.append({"route": route, "mode": "sequential", **bench_fn(lambda im, r=route: e2e_seq(im, r))})
    if n_gpus:
        e2e_rows.append({"route": route, "mode": "concurrent_1gpu", **bench_fn(lambda im, r=route: e2e_concurrent_1gpu(im, r))})

if n_gpus >= 2:
    y_g0 = YOLO(y0_p); d_g1 = RTDETR(d0_p)
    def e2e_concurrent_2gpu(im, route):
        inp = prep_route(im, route)
        with ThreadPoolExecutor(max_workers=2) as ex:
            fy = ex.submit(lambda: _to_arr(y_g0.predict(source=inp, imgsz=640, conf=0.001, max_det=300, device=0, verbose=False)[0].boxes))
            fd = ex.submit(lambda: _to_arr(d_g1.predict(source=inp, imgsz=640, conf=0.001, max_det=300, device=1, verbose=False)[0].boxes))
            ya, da = fy.result(), fd.result()
        torch.cuda.synchronize(0); torch.cuda.synchronize(1)
        return L.fuse_cdwbf([ya, da])
    for route in ("Direct", "Bicubic_SR", "SwinIR_SR"):
        e2e_rows.append({"route": route, "mode": "concurrent_2gpu", **bench_fn(lambda im, r=route: e2e_concurrent_2gpu(im, r))})

# Sustained 1000-frame stream on best available Direct mode
t_sus0 = time.perf_counter()
for i in range(SUSTAINED_N):
    im = sample_imgs[i % len(sample_imgs)]
    if n_gpus: e2e_concurrent_1gpu(im, "Direct")
    else: e2e_seq(im, "Direct")
sus_fps = SUSTAINED_N / (time.perf_counter() - t_sus0)
stop_pwr.set()

e2e_df = pd.DataFrame(e2e_rows)
e2e_df.to_csv(OUT_DIR / "latency_e2e_routes.csv", index=False)

# Weighted throughput
mode_best = "concurrent_2gpu" if n_gpus >= 2 else ("concurrent_1gpu" if n_gpus else "sequential")
dir_ms = float(e2e_df[(e2e_df["route"] == "Direct") & (e2e_df["mode"] == mode_best)]["mean_ms"].iloc[0])
sr_ms = float(e2e_df[(e2e_df["route"] == "SwinIR_SR") & (e2e_df["mode"] == mode_best)]["mean_ms"].iloc[0])
w_ms = (1.0 - ROUTING_SR_RATE) * dir_ms + ROUTING_SR_RATE * sr_ms

sustained = {
    "gpu_name": gpu_name, "n_gpus": n_gpus, "best_mode": mode_best,
    "sustained_frames": SUSTAINED_N, "sustained_fps_1000": round(sus_fps, 2),
    "weighted_mean_ms": round(w_ms, 2), "weighted_fps": round(1000.0 / w_ms, 2),
    "peak_vram_mb": round(float(e2e_df["vram_mb"].max()), 1),
    "mean_power_w": round(float(np.mean(power_samples)), 1) if power_samples else None,
    "peak_power_w": round(float(np.max(power_samples)), 1) if power_samples else None,
}
(OUT_DIR / "sustained_throughput.json").write_text(json.dumps(sustained, indent=2), encoding="utf-8")
print("Sustained:", json.dumps(sustained, indent=2))
"""
    return _make_nb(title, ['"ultralytics>=8.4,<8.5"', "pycocotools", "ensemble-boxes", "timm", "pynvml"],
                    "NB05_latency_gpu", [("code", cfg), ("code", code)])


def build_nb06() -> Path:
    title = (
        "# NB06: Compression, Full-Set Post-Quantization Accuracy, Peak RSS & ONNX Op Profiling\n"
        "- **Accelerator:** CPU | **Internet:** On (for pip)\n"
        "- **Inputs:** `enisteper1/dataset-of-pcb-surface-defects-dspcbsd` + `NB01a (S1)` + `NB01b (S2)` (`yolo26n_s0_best.pt`, `rtdetr_l_s0_best.pt`)\n"
        "- **Reviewer Comments:** `R2.M1`, `R2.M5`, `R2.m1`, `R3.12`, `R4.6`, `R5.4`, `R5.5`, `R6.M2`, `R7.M8`, `R7.m6`"
    )
    cfg = (
        "# CONFIG\n"
        "CPU_THREADS = 4\n"
        "LAT_WARMUP = 10\n"
        "LAT_RUNS = 100\n"
        "SMOKE = L.is_smoke()\n"
        "if SMOKE: LAT_WARMUP, LAT_RUNS = 2, 10\n"
    )
    code = """import gzip, subprocess
import torchvision
import cv2, numpy as np, pandas as pd
import onnx, onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static
import torch.nn.utils.prune as prune
from ultralytics import YOLO, RTDETR

data_root = L.find_data_root()
splits = L.get_splits(data_root)
gt_test = L.read_gt(splits["test"])
yaml_path = L.write_split_yaml(WORK_ROOT / "comp_splits", data_root=data_root)

y_pt_ro = L.find_input_artifact("yolo26n_s0_best.pt")
d_pt_ro = L.find_input_artifact("rtdetr_l_s0_best.pt")
comp_dir = WORK_ROOT / "comp_artifacts"
comp_dir.mkdir(parents=True, exist_ok=True)
y_pt = Path(shutil.copy2(y_pt_ro, comp_dir / y_pt_ro.name))
d_pt = Path(shutil.copy2(d_pt_ro, comp_dir / d_pt_ro.name))

def gzip_mb(p: Path) -> float:
    gz = comp_dir / f"{p.name}.gz"
    with open(p, "rb") as src, gzip.open(gz, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return gz.stat().st_size / (1024 ** 2)

def measure_peak_rss_isolated(loader_code: str) -> float:
    script = f"import psutil, os; {loader_code}; print(psutil.Process(os.getpid()).memory_info().rss / (1024**2))"
    out = subprocess.check_output([sys.executable, "-c", script], text=True)
    return float(out.strip().splitlines()[-1])

def letterbox_640_nchw(img_bgr):
    h, w = img_bgr.shape[:2]
    r = min(640.0 / h, 640.0 / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    dw, dh = (640 - nw) // 2, (640 - nh) // 2
    canvas[dh:dh + nh, dw:dw + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))[None, ...], (dw, dh, r, w, h)

def decode_onnx_out(out0, meta):
    dw, dh, r, w, h = meta
    arr = np.squeeze(out0, axis=0)
    if arr.ndim == 2 and arr.shape[0] == 13 and arr.shape[1] > 100:
        # YOLO raw [4+nc, 8400] with cx,cy,bw,bh in 640px and class probabilities [4:]
        arr = arr.T
        cls_sc = arr[:, 4:]
        scores = cls_sc.max(axis=1)
        cls = cls_sc.argmax(axis=1)
        keep = scores >= 0.001
        if not np.any(keep):
            return np.zeros((0, 6), dtype=np.float64)
        a = arr[keep]; sc = scores[keep]; cl = cls[keep]
        x1_640 = a[:, 0] - a[:, 2] / 2.0
        y1_640 = a[:, 1] - a[:, 3] / 2.0
        x2_640 = a[:, 0] + a[:, 2] / 2.0
        y2_640 = a[:, 1] + a[:, 3] / 2.0
        b_640 = torch.tensor(np.column_stack([x1_640, y1_640, x2_640, y2_640]), dtype=torch.float32)
        idx = torchvision.ops.batched_nms(b_640, torch.tensor(sc, dtype=torch.float32), torch.tensor(cl, dtype=torch.int64), 0.7)[:300].numpy()
        boxes = np.column_stack([
            (x1_640[idx] - dw) / r / w, (y1_640[idx] - dh) / r / h,
            (x2_640[idx] - dw) / r / w, (y2_640[idx] - dh) / r / h,
        ])
        return np.column_stack([np.clip(boxes, 0.0, 1.0), sc[idx], cl[idx]]).astype(np.float64)
    if arr.ndim == 2 and arr.shape[1] == 6:
        keep = arr[:, 4] >= 0.001
        if not np.any(keep):
            return np.zeros((0, 6), dtype=np.float64)
        a = arr[keep]
        if float(a[:, :4].max()) <= 2.0:
            # RT-DETR outputs normalized [cx, cy, bw, bh] in [0, 1] over 640x640
            cx, cy, bw, bh = a[:, 0] * 640.0, a[:, 1] * 640.0, a[:, 2] * 640.0, a[:, 3] * 640.0
            x1, y1, x2, y2 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
        else:
            x1, y1, x2, y2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        boxes = np.column_stack([(x1 - dw) / r / w, (y1 - dh) / r / h, (x2 - dw) / r / w, (y2 - dh) / r / h])
        return np.column_stack([np.clip(boxes, 0.0, 1.0), a[:, 4], a[:, 5]]).astype(np.float64)
    if arr.ndim == 2 and arr.shape[1] > 6:
        scores = arr[:, 4:].max(axis=1)
        cls = arr[:, 4:].argmax(axis=1)
        keep = scores >= 0.001
        if not np.any(keep):
            return np.zeros((0, 6), dtype=np.float64)
        a = arr[keep]
        cx, cy, bw, bh = a[:, 0] * 640.0, a[:, 1] * 640.0, a[:, 2] * 640.0, a[:, 3] * 640.0
        boxes = np.column_stack([(cx - bw / 2 - dw) / r / w, (cy - bh / 2 - dh) / r / h, (cx + bw / 2 - dw) / r / w, (cy + bh / 2 - dh) / r / h])
        return np.column_stack([np.clip(boxes, 0.0, 1.0), scores[keep], cls[keep]]).astype(np.float64)
    return np.zeros((0, 6), dtype=np.float64)

def eval_ort(onnx_path: Path, profile_out: Path = None):
    print(f"[NB06] Evaluating {onnx_path.name}...", flush=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = CPU_THREADS
    if profile_out is not None:
        so.enable_profiling = True
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    # Latency
    dummy, _ = letterbox_640_nchw(cv2.imread(str(splits["test"][0])))
    for _ in range(LAT_WARMUP): sess.run(None, {in_name: dummy})
    ts = []
    for _ in range(LAT_RUNS):
        t0 = time.perf_counter(); sess.run(None, {in_name: dummy}); ts.append((time.perf_counter() - t0) * 1000.0)

    if profile_out is not None:
        prof_file = sess.end_profiling()
        shutil.move(prof_file, profile_out)

    # Full test evaluation with periodic IOPub heartbeat
    preds, nan_cnt = {}, 0
    for idx, p in enumerate(splits["test"]):
        x, meta = letterbox_640_nchw(cv2.imread(str(p)))
        out = sess.run(None, {in_name: x})[0]
        if np.isnan(out).any():
            nan_cnt += 1
            preds[p.stem] = np.zeros((0, 6))
        else:
            preds[p.stem] = decode_onnx_out(out, meta)
        if (idx + 1) % 250 == 0 or (idx + 1) == len(splits["test"]):
            print(f"[ORT {onnx_path.name}] {idx+1}/{len(splits['test'])}", flush=True)
    ev = L.coco_eval(gt_test, preds)
    prf = L.prf_at_conf(gt_test, preds, conf=0.25)
    return ev, prf, nan_cnt, float(np.mean(ts)), float(np.percentile(ts, 95))

class CalibReader(CalibrationDataReader):
    def __init__(self, in_name, paths):
        self.in_name = in_name
        self.iter = iter(paths)
    def get_next(self):
        p = next(self.iter, None)
        if p is None: return None
        x, _ = letterbox_640_nchw(cv2.imread(str(p)))
        return {self.in_name: x}

rows, prof_rows, audit_info = [], [], {}
for mname, cls_fn, pt_p in (("YOLO26n", YOLO, y_pt), ("RT-DETR-L", RTDETR, d_pt)):
    m = cls_fn(str(pt_p))
    unfused = sum(p.numel() for p in m.model.parameters())
    m.fuse()
    fused = sum(p.numel() for p in m.model.parameters())
    audit_info[mname] = {"pt_disk_mb": round(pt_p.stat().st_size / (1024**2), 3), "fused_params": int(fused), "unfused_params": int(unfused)}

    # 1. PyTorch FP32 baseline
    preds_pt = L.predict_split(m, splits["test"], imgsz=640, conf=0.001, max_det=300, device="cpu")
    ev_pt = L.coco_eval(gt_test, preds_pt); prf_pt = L.prf_at_conf(gt_test, preds_pt, conf=0.25)
    im0 = str(splits["test"][0])
    for _ in range(LAT_WARMUP): m.predict(im0, imgsz=640, device="cpu", verbose=False)
    ts_pt = []
    for _ in range(LAT_RUNS):
        t0 = time.perf_counter(); m.predict(im0, imgsz=640, device="cpu", verbose=False); ts_pt.append((time.perf_counter()-t0)*1000.0)
    rss_pt = measure_peak_rss_isolated(f"from ultralytics import {cls_fn.__name__}; {cls_fn.__name__}({repr(str(pt_p))})")
    rows.append({
        "model": mname, "format": "PyTorch_FP32", "eval_scope": f"{len(splits['test'])}_imgs",
        "disk_mb": round(pt_p.stat().st_size/(1024**2), 3), "gzip_mb": round(gzip_mb(pt_p), 3),
        "fused_params": fused, "unfused_params": unfused, "nonzero_params": fused,
        "peak_rss_mb": round(rss_pt, 1), "delta_rss_mb": 0.0, "cpu_threads": CPU_THREADS,
        "mean_ms": round(float(np.mean(ts_pt)), 2), "p95_ms": round(float(np.percentile(ts_pt, 95)), 2),
        "fps": round(1000.0 / float(np.mean(ts_pt)), 2), "nan_images": 0,
        "precision": round(prf_pt["precision"], 4), "recall": round(prf_pt["recall"], 4), "f1": round(prf_pt["f1"], 4),
        "mAP50": round(ev_pt["mAP50"], 4), "mAP50_95": round(ev_pt["mAP50_95"], 4),
    })

    # 2. Export ONNX FP32 + Dynamic QUInt8 + Dynamic MatMul/Gemm QInt8 + Static QDQ
    exp_p = Path(cls_fn(str(pt_p)).export(format="onnx", imgsz=640, opset=17, simplify=True))
    fp32_p = comp_dir / f"{mname}_fp32.onnx"
    shutil.copy(exp_p, fp32_p)
    dyn_all = comp_dir / f"{mname}_dyn_quint8.onnx"
    quantize_dynamic(str(fp32_p), str(dyn_all), weight_type=QuantType.QUInt8)
    dyn_mm = comp_dir / f"{mname}_dyn_qint8_matmul.onnx"
    quantize_dynamic(str(fp32_p), str(dyn_mm), op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8)

    in_name = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    calib_n = 20 if SMOKE else 200
    stat_p = comp_dir / f"{mname}_static_qdq.onnx"
    try:
        quantize_static(str(fp32_p), str(stat_p), CalibReader(in_name, splits["ival"][:calib_n]),
                        quant_format=QuantFormat.QDQ, per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
    except Exception as e:
        print(f"Static QDQ failed for {mname}: {e}")
        stat_p = None

    onnx_variants = [("ONNX_FP32", fp32_p), ("ONNX_Dyn_QUInt8", dyn_all), ("ONNX_Dyn_QInt8_MatMul", dyn_mm)]
    if stat_p and stat_p.exists():
        onnx_variants.append(("ONNX_Static_QDQ", stat_p))

    for fmt, opath in onnx_variants:
        prof_file = comp_dir / f"{mname}_{fmt}_prof.json" if fmt in ("ONNX_FP32", "ONNX_Dyn_QUInt8", "ONNX_Dyn_QInt8_MatMul") else None
        ev, prf, nans, mms, p95 = eval_ort(opath, profile_out=prof_file)
        if fmt == "ONNX_FP32":
            print(f"[CHECK] {mname} PT mAP50={ev_pt['mAP50']:.4f} vs ONNX_FP32 mAP50={ev['mAP50']:.4f}", flush=True)
            assert abs(ev["mAP50"] - ev_pt["mAP50"]) < 0.03, f"ONNX_FP32 mismatch: PT={ev_pt['mAP50']:.4f} vs ONNX={ev['mAP50']:.4f}"
        rss = measure_peak_rss_isolated(f"import onnxruntime as ort; ort.InferenceSession({repr(str(opath))}, providers=['CPUExecutionProvider'])")
        rows.append({
            "model": mname, "format": fmt, "eval_scope": f"{len(splits['test'])}_imgs",
            "disk_mb": round(opath.stat().st_size/(1024**2), 3), "gzip_mb": round(gzip_mb(opath), 3),
            "fused_params": fused, "unfused_params": unfused, "nonzero_params": fused,
            "peak_rss_mb": round(rss, 1), "delta_rss_mb": round(rss - rss_pt, 1), "cpu_threads": CPU_THREADS,
            "mean_ms": round(mms, 2), "p95_ms": round(p95, 2), "fps": round(1000.0 / mms, 2), "nan_images": nans,
            "precision": round(prf["precision"], 4), "recall": round(prf["recall"], 4), "f1": round(prf["f1"], 4),
            "mAP50": round(ev["mAP50"], 4), "mAP50_95": round(ev["mAP50_95"], 4),
        })
        if prof_file and prof_file.exists():
            events = json.loads(prof_file.read_text(encoding="utf-8"))
            op_dur = {}
            op_cnt = {}
            for e in events:
                if e.get("cat") == "Node":
                    ot = e.get("args", {}).get("op_name", "Other")
                    op_dur[ot] = op_dur.get(ot, 0) + e.get("dur", 0)
                    op_cnt[ot] = op_cnt.get(ot, 0) + 1
            tot_us = max(1, sum(op_dur.values()))
            for ot, us in sorted(op_dur.items(), key=lambda x: -x[1])[:12]:
                prof_rows.append({"model": mname, "format": fmt, "op_type": ot, "total_us": us, "pct_time": round(100.0 * us / tot_us, 2), "count": op_cnt[ot]})

    # 3. OpenVINO FP32 & INT8
    for ov_int8, ov_fmt in ((False, "OpenVINO_FP32"), (True, "OpenVINO_INT8")):
        try:
            ov_dir = Path(cls_fn(str(pt_p)).export(format="openvino", imgsz=640, int8=ov_int8, data=str(yaml_path)))
            ov_m = cls_fn(str(ov_dir), task="detect")
            pr_ov = L.predict_split(ov_m, splits["test"], imgsz=640, conf=0.001, max_det=300, device="cpu")
            ev_ov = L.coco_eval(gt_test, pr_ov); prf_ov = L.prf_at_conf(gt_test, pr_ov, conf=0.25)
            for _ in range(LAT_WARMUP): ov_m.predict(im0, imgsz=640, device="cpu", verbose=False)
            ts_ov = []
            for _ in range(LAT_RUNS):
                t0 = time.perf_counter(); ov_m.predict(im0, imgsz=640, device="cpu", verbose=False); ts_ov.append((time.perf_counter()-t0)*1000.0)
            ov_size = sum(f.stat().st_size for f in ov_dir.rglob("*") if f.is_file()) / (1024 ** 2)
            rows.append({
                "model": mname, "format": ov_fmt, "eval_scope": f"{len(splits['test'])}_imgs",
                "disk_mb": round(ov_size, 3), "gzip_mb": np.nan,
                "fused_params": fused, "unfused_params": unfused, "nonzero_params": fused,
                "peak_rss_mb": np.nan, "delta_rss_mb": np.nan, "cpu_threads": CPU_THREADS,
                "mean_ms": round(float(np.mean(ts_ov)), 2), "p95_ms": round(float(np.percentile(ts_ov, 95)), 2),
                "fps": round(1000.0 / float(np.mean(ts_ov)), 2), "nan_images": 0,
                "precision": round(prf_ov["precision"], 4), "recall": round(prf_ov["recall"], 4), "f1": round(prf_ov["f1"], 4),
                "mAP50": round(ev_ov["mAP50"], 4), "mAP50_95": round(ev_ov["mAP50_95"], 4),
            })
        except Exception as e:
            print(f"{ov_fmt} skipped for {mname}: {e}")

# 4. YOLO26n L1-Unstructured Pruning (20%, 30%)
for ratio in (0.20, 0.30):
    pm = YOLO(str(y_pt))
    for _, mod in pm.model.named_modules():
        if isinstance(mod, torch.nn.Conv2d):
            prune.l1_unstructured(mod, name="weight", amount=ratio)
            prune.remove(mod, "weight")
    nz = sum(int(torch.count_nonzero(p).item()) for p in pm.model.parameters())
    tot_p = sum(int(p.numel()) for p in pm.model.parameters())
    pr_pt = comp_dir / f"yolo26n_pruned_{int(ratio*100)}.pt"
    torch.save({"model": pm.model}, pr_pt)
    pr_preds = L.predict_split(pm, splits["test"], imgsz=640, conf=0.001, max_det=300, device="cpu")
    ev_pr = L.coco_eval(gt_test, pr_preds); prf_pr = L.prf_at_conf(gt_test, pr_preds, conf=0.25)
    rows.append({
        "model": "YOLO26n", "format": f"L1_Pruned_{int(ratio*100)}pct", "eval_scope": f"{len(splits['test'])}_imgs",
        "disk_mb": round(pr_pt.stat().st_size/(1024**2), 3), "gzip_mb": round(gzip_mb(pr_pt), 3),
        "fused_params": tot_p, "unfused_params": tot_p, "nonzero_params": nz,
        "peak_rss_mb": np.nan, "delta_rss_mb": np.nan, "cpu_threads": CPU_THREADS,
        "mean_ms": np.nan, "p95_ms": np.nan, "fps": np.nan, "nan_images": 0,
        "precision": round(prf_pr["precision"], 4), "recall": round(prf_pr["recall"], 4), "f1": round(prf_pr["f1"], 4),
        "mAP50": round(ev_pr["mAP50"], 4), "mAP50_95": round(ev_pr["mAP50_95"], 4),
    })

pd.DataFrame(rows).to_csv(OUT_DIR / "compression_full.csv", index=False)
pd.DataFrame(prof_rows).to_csv(OUT_DIR / "onnx_op_profile.csv", index=False)
(OUT_DIR / "param_size_audit.json").write_text(json.dumps(audit_info, indent=2), encoding="utf-8")
shutil.rmtree(comp_dir, ignore_errors=True)
print("NB06 complete.")
"""
    return _make_nb(title, ['"ultralytics>=8.4,<8.5"', "pycocotools", "onnx", "onnxruntime", "openvino", "psutil"],
                    "NB06_compression_cpu", [("code", cfg), ("code", code)])


def build_nb07() -> Path:
    title = (
        "# NB07: Cross-Dataset Generalization on PKU-Market-PCB (Green Solder-Mask Domain)\n"
        "- **Accelerator:** GPU T4 | **Internet:** On\n"
        "- **Inputs:** `akhatova/pcb-defects` (PKU-Market-PCB) + `NB01` seed-0 weights (`yolo26n_s0_best.pt`, `rtdetr_l_s0_best.pt`)\n"
        "- **Reviewer Comments:** `R2.m4`, `R3.7`"
    )
    cfg = (
        "# CONFIG\n"
        "CROP_SIZE = 640\n"
        "OVERLAP = 0.20\n"
        "NEG_KEEP_FRAC = 0.10\n"
        "SMOKE = L.is_smoke()\n"
    )
    code = """import xml.etree.ElementTree as ET
import cv2, numpy as np, pandas as pd
from ultralytics import YOLO, RTDETR

PKU_MAP = {"mouse_bite": 4, "open_circuit": 3, "short": 0, "spur": 1, "spurious_copper": 2}
# Excluded: missing_hole (not in DsPCBSD+ 9 classes; closest is Hole Breakout HB which is drilling breakout, distinct defect)

pku_root = None
for cand in sorted(Path("/kaggle/input").glob("**/Annotations")):
    pku_root = cand.parent
    break
if pku_root is None:
    print("PKU-Market-PCB ('akhatova/pcb-defects') not attached. Attach it via Kaggle Add Input and re-run.")
else:
    xml_files = sorted(pku_root.rglob("*.xml"))
    img_root = pku_root / "images" if (pku_root / "images").is_dir() else pku_root
    # Group by source image stem to split 70/10/20 without crop leakage (strictly unrotated images)
    boards = {}
    for xf in xml_files:
        root = ET.parse(xf).getroot()
        xml_w = int(float(root.findtext("size/width", "0")))
        xml_h = int(float(root.findtext("size/height", "0")))
        img_hits = sorted(
            h for h in img_root.rglob(f"{xf.stem}.*")
            if "rotation" not in str(h).lower() and h.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        img_p = img_hits[0] if img_hits else None
        if img_p is None: continue
        boxes = []
        for obj in root.findall("object"):
            cname = obj.findtext("name", "").strip().lower().replace(" ", "_")
            if cname not in PKU_MAP: continue
            bb = obj.find("bndbox")
            boxes.append([PKU_MAP[cname], float(bb.findtext("xmin")), float(bb.findtext("ymin")), float(bb.findtext("xmax")), float(bb.findtext("ymax"))])
        boards[xf.stem] = (img_p, boxes, xml_w, xml_h)

    stems = sorted(boards.keys())
    rng = np.random.default_rng(0)
    rng.shuffle(stems)
    n = len(stems)
    n_tr, n_va = int(0.7 * n), int(0.1 * n)
    sp_stems = {"train": stems[:n_tr], "val": stems[n_tr:n_tr + n_va], "test": stems[n_tr + n_va:]}

    pku_work = WORK_ROOT / "pku_tiled"
    step = int(CROP_SIZE * (1.0 - OVERLAP))
    stat_rows = []
    for sp, s_list in sp_stems.items():
        (pku_work / "images" / sp).mkdir(parents=True, exist_ok=True)
        (pku_work / "labels" / sp).mkdir(parents=True, exist_ok=True)
        crop_cnt, inst_cnt = 0, 0
        for st in s_list:
            img_p, boxes, xml_w, xml_h = boards[st]
            im = cv2.imread(str(img_p))
            H, W = im.shape[:2]
            if xml_w > 0 and xml_h > 0:
                assert abs(W - xml_w) <= 2 and abs(H - xml_h) <= 2, f"Size mismatch for {img_p}: img=({W},{H}) vs xml=({xml_w},{xml_h})"
            for y0 in range(0, max(1, H - CROP_SIZE + 1), step):
                for x0 in range(0, max(1, W - CROP_SIZE + 1), step):
                    x1, y1 = min(W, x0 + CROP_SIZE), min(H, y0 + CROP_SIZE)
                    x0_a, y0_a = max(0, x1 - CROP_SIZE), max(0, y1 - CROP_SIZE)
                    crop_lbls = []
                    for c, bx1, by1, bx2, by2 in boxes:
                        ix1, iy1 = max(x0_a, bx1), max(y0_a, by1)
                        ix2, iy2 = min(x1, bx2), min(y1, by2)
                        if ix2 > ix1 + 4 and iy2 > iy1 + 4:
                            xc = ((ix1 + ix2) / 2.0 - x0_a) / CROP_SIZE
                            yc = ((iy1 + iy2) / 2.0 - y0_a) / CROP_SIZE
                            bw = (ix2 - ix1) / CROP_SIZE
                            bh = (iy2 - iy1) / CROP_SIZE
                            crop_lbls.append(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                    if not crop_lbls and rng.random() > NEG_KEEP_FRAC:
                        continue
                    cname = f"{st}_{x0_a}_{y0_a}"
                    cv2.imwrite(str(pku_work / "images" / sp / f"{cname}.jpg"), im[y0_a:y1, x0_a:x1])
                    (pku_work / "labels" / sp / f"{cname}.txt").write_text("\\n".join(crop_lbls) + ("\\n" if crop_lbls else ""))
                    crop_cnt += 1; inst_cnt += len(crop_lbls)
        stat_rows.append({"split": sp, "source_boards": len(s_list), "tiled_crops": crop_cnt, "total_instances": inst_cnt})
    pd.DataFrame(stat_rows).to_csv(OUT_DIR / "pku_split_stats.csv", index=False)

    pku_yaml = pku_work / "data.yaml"
    names_block = "\\n".join(f"  {i}: {L.CLASS_NAMES[i]}" for i in range(9))
    pku_yaml.write_text(f"path: {pku_work.resolve().as_posix()}\\ntrain: images/train\\nval: images/val\\ntest: images/test\\nnc: 9\\nnames:\\n{names_block}\\n")

    val_paths = sorted((pku_work / "images" / "val").glob("*.jpg"))
    test_paths = sorted((pku_work / "images" / "test").glob("*.jpg"))
    gt_val = L.read_gt(val_paths)
    gt_test = L.read_gt(test_paths)
    dev = 0 if torch.cuda.is_available() else "cpu"

    y0_pt = str(L.find_input_artifact("yolo26n_s0_best.pt"))
    d0_pt = str(L.find_input_artifact("rtdetr_l_s0_best.pt"))

    res_rows = []
    # (a) Zero-shot evaluation
    ym_zs, dm_zs = YOLO(y0_pt), RTDETR(d0_pt)
    yp_zs = L.predict_split(ym_zs, test_paths, imgsz=640, conf=0.001, device=dev)
    dp_zs = L.predict_split(dm_zs, test_paths, imgsz=640, conf=0.001, device=dev)
    fp_zs = L.fuse_split([yp_zs, dp_zs], L.fuse_cdwbf, weights=(1.0, 1.5), iou_thr=0.5, skip_thr=0.001)
    for mn, pd_m in (("YOLO26n", yp_zs), ("RT-DETR-L", dp_zs), ("CD-WBF", fp_zs)):
        ev = L.coco_eval(gt_test, pd_m); prf = L.prf_at_conf(gt_test, pd_m, conf=0.25)
        res_rows.append({"regime": "zero_shot", "method": mn, "mAP50": round(ev["mAP50"], 4), "mAP50_95": round(ev["mAP50_95"], 4),
                         "precision": round(prf["precision"], 4), "recall": round(prf["recall"], 4), "f1": round(prf["f1"], 4)})

    # (b) Fine-tuned (single seed 0)
    ym_ft = YOLO(y0_pt); ym_ft.train(data=str(pku_yaml), epochs=1 if SMOKE else 80, imgsz=640, batch=16, seed=0, project=str((OUT_DIR/"runs").resolve()), name="pku_yolo", device=dev, verbose=False)
    dm_ft = RTDETR(d0_pt); dm_ft.train(data=str(pku_yaml), epochs=1 if SMOKE else 40, imgsz=640, batch=8, optimizer="AdamW", lr0=1e-4, lrf=0.01, seed=0, project=str((OUT_DIR/"runs").resolve()), name="pku_detr", device=dev, verbose=False)
    y_ft = YOLO(str(Path(ym_ft.trainer.save_dir) / "weights" / "best.pt"))
    d_ft = RTDETR(str(Path(dm_ft.trainer.save_dir) / "weights" / "best.pt"))

    yv, dv = L.predict_split(y_ft, val_paths, imgsz=640, conf=0.001, device=dev), L.predict_split(d_ft, val_paths, imgsz=640, conf=0.001, device=dev)
    best_pku, _ = L.tune_fusion_on_ival(gt_val, yv, dv, iou_grid=(0.4, 0.5, 0.6), w_detr_grid=(1.0, 1.5), skip_grid=(0.001, 0.01))
    cd_cfg = best_pku["CD-WBF"]

    yt, dt = L.predict_split(y_ft, test_paths, imgsz=640, conf=0.001, device=dev), L.predict_split(d_ft, test_paths, imgsz=640, conf=0.001, device=dev)
    ft_f = L.fuse_split([yt, dt], L.fuse_cdwbf, weights=(1.0, float(cd_cfg["w_detr"])), iou_thr=float(cd_cfg["iou_thr"]), skip_thr=float(cd_cfg["skip_thr"]))
    for mn, pd_m in (("YOLO26n", yt), ("RT-DETR-L", dt), ("CD-WBF", ft_f)):
        ev = L.coco_eval(gt_test, pd_m); prf = L.prf_at_conf(gt_test, pd_m, conf=0.25)
        res_rows.append({"regime": "fine_tuned", "method": mn, "mAP50": round(ev["mAP50"], 4), "mAP50_95": round(ev["mAP50_95"], 4),
                         "precision": round(prf["precision"], 4), "recall": round(prf["recall"], 4), "f1": round(prf["f1"], 4)})
    pd.DataFrame(res_rows).to_csv(OUT_DIR / "pku_results.csv", index=False)
    print(pd.DataFrame(res_rows).to_string(index=False))
    shutil.rmtree(OUT_DIR / "runs", ignore_errors=True)
    shutil.rmtree(pku_work, ignore_errors=True)
"""
    return _make_nb(title, ['"ultralytics>=8.4,<8.5"', "pycocotools", "ensemble-boxes"],
                    "NB07_cross_dataset_pku_gpu", [("code", cfg), ("code", code)])


def build_nb08() -> Path:
    title = (
        "# NB08: Aggregate Local Results (`04_Results/`) into Final Tables, Figures & `registry.json`\n"
        "- **Accelerator:** Local CPU\n"
        "- Wraps `NB08_aggregate_tables_figures.py` directly."
    )
    src = (NB_DIR / "NB08_aggregate_tables_figures.py").read_text(encoding="utf-8")
    return _make_nb(title, [], "NB08_aggregate_tables_figures", [("code", src)], embed_lib=False)


def main() -> None:
    assert LIB_PATH.exists(), f"Missing {LIB_PATH}"
    built = [
        build_nb00(),
        build_nb01("S1", "NB01a_train_S1_gpu", "~5 h"),
        build_nb01("S2", "NB01b_train_S2_gpu", "~6 h"),
        build_nb01("S3", "NB01c_train_S3_gpu", "~6 h"),
        build_nb02(),
        build_nb03(),
        build_nb04(),
        build_nb05(),
        build_nb06(),
        build_nb07(),
        build_nb08(),
    ]
    for p in built:
        nb = nbformat.read(str(p), as_version=4)
        nbformat.validate(nb)
        print(f"[VALIDATED] {p.name} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
