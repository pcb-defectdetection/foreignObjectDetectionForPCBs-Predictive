"""NB08: Aggregate all Kaggle outputs in 04_Results/ into final tables, figures, and registry.json.

Run locally after unzipping NB00-NB07 outputs into 04_Results/:
    python 03_Kaggle_Notebooks/NB08_aggregate_tables_figures.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REV_ROOT = HERE.parent
RESULTS_DIR = REV_ROOT / "04_Results"
TABLES_DIR = RESULTS_DIR / "final_tables"
FIGURES_DIR = RESULTS_DIR / "final_figures"


def _find_file(rel_candidates: list[str]) -> Optional[Path]:
    for rel in rel_candidates:
        p = RESULTS_DIR / rel
        if p.exists():
            return p
    name = Path(rel_candidates[0]).name
    hits = sorted(RESULTS_DIR.glob(f"**/{name}"))
    return hits[0] if hits else None


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines) + "\n"


def _fmt(v: Any, digits: int = 2, scale: float = 1.0) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    return f"{float(v) * scale:.{digits}f}"


def _fmt_p(p: Any) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "N/A"
    p = float(p)
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.4f}"


def _draw_fig1_architecture(out_path: Path, meta: Dict[str, Any], lat_info: Dict[str, Any]) -> None:
    """Redraw Fig. 1 showing explicit data flow and tensor dimensions (R7.m3)."""
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=300)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#F4F6F9", ec="#2C3E50"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1A252F")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.8, color="#34495E")

    def arrow(x1, y1, x2, y2, lbl=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2C3E50"))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.16, lbl, ha="center", va="bottom", fontsize=7.5, color="#2C3E50")

    box(0.2, 2.0, 1.8, 1.2, "Input PCB Crop", "~226 x 226 x 3\n(Native DsPCBSD+)", fc="#EBF5FB", ec="#2471A3")
    box(2.5, 2.0, 2.0, 1.2, "ARR Gate", "Canny, Contrast, FFT\nO(HW log HW)", fc="#FEF9E7", ec="#B7950B")
    box(5.1, 3.3, 2.2, 1.15, "SR Branch (p)", "2x SR (~452 x 452)\n-> Letterbox 640x640", fc="#FDEDEC", ec="#C0392B")
    box(5.1, 0.75, 2.2, 1.15, "Direct Branch (1-p)", "Bypass SR\n-> Letterbox 640x640", fc="#EAFAF1", ec="#1E8449")
    box(7.9, 3.3, 2.1, 1.15, "Track 1: YOLO26n", "640x640x3 -> Boxes B_Y\nNMS-free CNN", fc="#EBF5FB", ec="#2874A6")
    box(7.9, 0.75, 2.1, 1.15, "Track 2: RT-DETR-L", "640x640x3 -> Boxes B_D\n300 Queries", fc="#F5EEF8", ec="#7D3C98")
    box(10.6, 2.0, 2.1, 1.2, "CD-WBF (Eq. 9)", "|C| <= 2, 1/2 Discount\nFused Boxes B_f", fc="#F2F4F4", ec="#1F2D3D")

    arrow(2.0, 2.6, 2.5, 2.6)
    arrow(4.5, 2.85, 5.1, 3.85, "SR=1")
    arrow(4.5, 2.35, 5.1, 1.3, "SR=0")
    arrow(7.3, 3.85, 7.9, 3.3 + 0.8)
    arrow(7.3, 3.65, 7.9, 1.55)
    arrow(7.3, 1.55, 7.9, 3.55)
    arrow(7.3, 1.3, 7.9, 1.3)
    arrow(10.0, 3.85, 10.6, 2.8)
    arrow(10.0, 1.3, 10.6, 2.4)

    ax.set_title("Dual-Track PCB Inspection Data Flow and Tensor Dimensions", fontsize=11.5, fontweight="bold", pad=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _draw_fig2_routing(out_path: Path, abl_df: Optional[pd.DataFrame], gate_df: Optional[pd.DataFrame]) -> None:
    """Plot ARR routing ablation and gate agreement with explicit axis labels and units (R7.m4)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    if abl_df is not None and not abl_df.empty:
        sub = abl_df[abl_df["detector"] == "YOLO26n"] if "detector" in abl_df.columns else abl_df
        x = np.arange(len(sub))
        axes[0].bar(x, sub["mAP50"] * 100.0, color="#2E86C1", width=0.55)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(sub["condition"], rotation=30, ha="right", fontsize=8)
        axes[0].set_ylabel("mAP@50 (%)")
        axes[0].set_xlabel("Routing / SR Configuration")
        axes[0].set_title("YOLO26n Detection mAP@50 vs. Routing Strategy")
        axes[0].set_ylim(0, 100)
        axes[0].grid(axis="y", alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, "Pending NB03", ha="center", va="center")
        axes[0].axis("off")

    if abl_df is not None and not abl_df.empty and "preproc_gpu_ms" in abl_df.columns:
        sub = abl_df[abl_df["detector"] == "YOLO26n"] if "detector" in abl_df.columns else abl_df
        axes[1].scatter(sub["preproc_gpu_ms"], sub["mAP50"] * 100.0, s=70, color="#C0392B")
        for _, r in sub.iterrows():
            axes[1].annotate(str(r["condition"]), (r["preproc_gpu_ms"], r["mAP50"] * 100.0), fontsize=7.5, xytext=(4, 4), textcoords="offset points")
        axes[1].set_xlabel("Mean Preprocessing Latency per Image on GPU (ms)")
        axes[1].set_ylabel("mAP@50 (%)")
        axes[1].set_title("Accuracy vs. Preprocessing Latency Trade-off")
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "Pending NB03", ha="center", va="center")
        axes[1].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _draw_fig_fusion(out_path: Path, sum_df: Optional[pd.DataFrame], scale_df: Optional[pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=300)
    if sum_df is not None and not sum_df.empty:
        sub = sum_df[sum_df["operating_point"] == "tuned"].copy() if "operating_point" in sum_df.columns else sum_df.copy()
        x = np.arange(len(sub))
        w = 0.35
        axes[0].bar(x - w / 2, sub["mAP50_mean"] * 100.0, w, label="mAP@50 (%)", color="#2874A6")
        axes[0].bar(x + w / 2, sub["mAP50_95_mean"] * 100.0, w, label="mAP@50-95 (%)", color="#1E8449")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(sub["method"], rotation=30, ha="right", fontsize=8)
        axes[0].set_ylabel("Score (%)")
        axes[0].set_xlabel("Detector / Fusion Baseline")
        axes[0].set_title("Held-Out Test Set (2,051 Images) Comparison")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.3)
    else:
        axes[0].axis("off")

    if scale_df is not None and not scale_df.empty:
        piv = scale_df.pivot_table(index="scale", columns="method", values="ap50_mean")
        piv = piv.reindex([s for s in ("micro", "meso", "macro") if s in piv.index])
        piv.mul(100.0).plot(kind="bar", ax=axes[1])
        axes[1].set_ylabel("AP@50 (%)")
        axes[1].set_xlabel("Defect Scale Group")
        axes[1].set_title("Scale-Wise AP@50 Across Fusion Baselines")
        axes[1].legend(fontsize=7, ncol=2)
        axes[1].grid(axis="y", alpha=0.3)
    else:
        axes[1].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _draw_fig_compression(out_path: Path, comp_df: Optional[pd.DataFrame]) -> None:
    if comp_df is None or comp_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    for ax, mname in zip(axes, ("YOLO26n", "RT-DETR-L")):
        sub = comp_df[comp_df["model"] == mname]
        if sub.empty:
            ax.axis("off")
            continue
        x = np.arange(len(sub))
        ax.bar(x, sub["mAP50"] * 100.0, color="#2E86C1", width=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["format"], rotation=30, ha="right", fontsize=7.5)
        ax.set_ylabel("mAP@50 (%)")
        ax.set_xlabel("Model Format")
        ax.set_title(f"{mname}: Post-Compression mAP@50 (test_2051)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    reg: Dict[str, Any] = {}

    # 1. NB00 Data Audit
    p_dist = _find_file(["NB00_data_audit_cpu/dataset_distribution.csv"])
    p_meta = _find_file(["NB00_data_audit_cpu/arr_gate_audit.json"])
    if p_dist:
        dist_df = pd.read_csv(p_dist)
        dist_df.to_csv(TABLES_DIR / "Table_Dataset_Distribution.csv", index=False)
        (TABLES_DIR / "Table_Dataset_Distribution.md").write_text(_df_to_md(dist_df), encoding="utf-8")
    meta = json.loads(p_meta.read_text(encoding="utf-8")) if p_meta else {}
    for k in (
        "total_images", "native_w_min", "native_w_med", "native_w_max",
        "native_h_min", "native_h_med", "native_h_max",
        "v2_gate_sr_count", "v2_gate_sr_pct", "oracle_sr_count", "oracle_sr_pct",
        "v2_vs_oracle_kappa", "total_gt_instances", "test_gt_instances", "ival_gt_instances", "train_gt_instances",
    ):
        if k in meta:
            reg[f"data.{k}"] = str(meta[k])

    # 2. NB02 Fusion & Multi-Seed Summary
    p_sum = _find_file(["NB02_eval_fusion_cpu/summary_single_and_fusion.csv"])
    p_cls = _find_file(["NB02_eval_fusion_cpu/per_class_metrics.csv"])
    p_scl = _find_file(["NB02_eval_fusion_cpu/scale_wise_metrics.csv"])
    p_stat = _find_file(["NB02_eval_fusion_cpu/stat_tests.csv"])
    p_tune = _find_file(["NB02_eval_fusion_cpu/tuned_fusion_params.json"])

    sum_df = pd.read_csv(p_sum) if p_sum else None
    scl_df = pd.read_csv(p_scl) if p_scl else None
    if sum_df is not None:
        sum_df.to_csv(TABLES_DIR / "Table_Single_and_Fusion.csv", index=False)
        (TABLES_DIR / "Table_Single_and_Fusion.md").write_text(_df_to_md(sum_df), encoding="utf-8")
        for _, r in sum_df.iterrows():
            slug = str(r["method"]).lower().replace("-", "_").replace("@", "_").replace(" ", "_")
            op = str(r.get("operating_point", "conf025"))
            reg[f"test.{slug}.{op}.map50.mean"] = _fmt(r["mAP50_mean"], 2, 100.0)
            reg[f"test.{slug}.{op}.map50.std"] = _fmt(r.get("mAP50_std", 0.0), 2, 100.0)
            reg[f"test.{slug}.{op}.map50_95.mean"] = _fmt(r["mAP50_95_mean"], 2, 100.0)
            reg[f"test.{slug}.{op}.map50_95.std"] = _fmt(r.get("mAP50_95_std", 0.0), 2, 100.0)
            reg[f"test.{slug}.{op}.p.mean"] = _fmt(r["precision_mean"], 4, 1.0)
            reg[f"test.{slug}.{op}.r.mean"] = _fmt(r["recall_mean"], 4, 1.0)
            reg[f"test.{slug}.{op}.f1.mean"] = _fmt(r["f1_mean"], 4, 1.0)
            reg[f"test.{slug}.{op}.f1.std"] = _fmt(r.get("f1_std", 0.0), 4, 1.0)
            reg[f"test.{slug}.{op}.tp"] = str(int(round(r.get("tp_mean", 0))))
            reg[f"test.{slug}.{op}.fp"] = str(int(round(r.get("fp_mean", 0))))
            reg[f"test.{slug}.{op}.fn"] = str(int(round(r.get("fn_mean", 0))))
            if op == "tuned":
                reg[f"ival.{slug}.best_conf"] = _fmt(r.get("conf_thr"), 2, 1.0)

    if p_tune:
        tune_d = json.loads(p_tune.read_text(encoding="utf-8"))
        for mname, d in tune_d.items():
            slug = mname.lower().replace("-", "_")
            reg[f"ival.{slug}.best_iou"] = str(d.get("iou_thr", "N/A"))
            reg[f"ival.{slug}.best_w_detr"] = str(d.get("w_detr", "N/A"))
            reg[f"ival.{slug}.best_skip"] = str(d.get("skip_thr", "N/A"))
            reg[f"ival.{slug}.best_conf"] = str(d.get("best_conf", "N/A"))

    if p_cls:
        cls_df = pd.read_csv(p_cls)
        cls_df.to_csv(TABLES_DIR / "Table_Per_Class.csv", index=False)
        (TABLES_DIR / "Table_Per_Class.md").write_text(_df_to_md(cls_df), encoding="utf-8")
        for _, r in cls_df.iterrows():
            ms = str(r["method"]).lower().replace("-", "_")
            cs = str(r["class_code"]).lower()
            reg[f"test.{ms}.class_{cs}.ap50"] = _fmt(r["ap50_mean"], 2, 100.0)

    if scl_df is not None:
        scl_df.to_csv(TABLES_DIR / "Table_Scale_Wise.csv", index=False)
        (TABLES_DIR / "Table_Scale_Wise.md").write_text(_df_to_md(scl_df), encoding="utf-8")
        for _, r in scl_df.iterrows():
            ms = str(r["method"]).lower().replace("-", "_")
            sc = str(r["scale"]).lower()
            reg[f"test.{ms}.{sc}.ap50"] = _fmt(r["ap50_mean"], 2, 100.0)
            reg[f"test.{ms}.{sc}.ap50_95"] = _fmt(r["ap50_95_mean"], 2, 100.0)
            reg[f"test.{ms}.{sc}.ar"] = _fmt(r["ar_mean"], 2, 100.0)

    if p_stat:
        stat_df = pd.read_csv(p_stat)
        stat_df.to_csv(TABLES_DIR / "Table_Stat_Tests.csv", index=False)
        (TABLES_DIR / "Table_Stat_Tests.md").write_text(_df_to_md(stat_df), encoding="utf-8")
        for _, r in stat_df.iterrows():
            comp = str(r["comparison"]).lower().replace("-", "_").replace(" ", "_")
            reg[f"stat.{comp}.map50_p_ttest"] = _fmt_p(r.get("map50_p_ttest"))
            reg[f"stat.{comp}.f1_p_boot"] = _fmt_p(r.get("f1_p_boot"))
            reg[f"stat.{comp}.mcnemar_p_holm"] = _fmt_p(r.get("mcnemar_p_holm"))

    # 3. NB03 ARR & SR Ablation + SAHI + Resolution Ladder
    p_abl = _find_file(["NB03_arr_sr_ablation_gpu/arr_sr_ablation.csv"])
    p_gate = _find_file(["NB03_arr_sr_ablation_gpu/arr_gate_agreement.csv"])
    p_sahi = _find_file(["NB03_arr_sr_ablation_gpu/sahi_full_test.csv"])
    p_lad = _find_file(["NB03_arr_sr_ablation_gpu/resolution_ladder.csv"])

    abl_df = pd.read_csv(p_abl) if p_abl else None
    gate_df = pd.read_csv(p_gate) if p_gate else None
    if abl_df is not None:
        abl_df.to_csv(TABLES_DIR / "Table_ARR_SR_Ablation.csv", index=False)
        (TABLES_DIR / "Table_ARR_SR_Ablation.md").write_text(_df_to_md(abl_df), encoding="utf-8")
        for _, r in abl_df.iterrows():
            cond = str(r["condition"]).lower().replace("-", "_")
            det = str(r["detector"]).lower().replace("-", "_")
            reg[f"ablation.{cond}.{det}.sr_rate"] = _fmt(r["sr_rate_pct"], 2, 1.0)
            reg[f"ablation.{cond}.{det}.map50"] = _fmt(r["mAP50"], 2, 100.0)
            reg[f"ablation.{cond}.{det}.micro_ap50"] = _fmt(r["micro_ap50"], 2, 100.0)
            reg[f"ablation.{cond}.{det}.cs_ap50"] = _fmt(r["cs_ap50"], 2, 100.0)
            reg[f"ablation.{cond}.{det}.cfo_ap50"] = _fmt(r["cfo_ap50"], 2, 100.0)
            reg[f"ablation.{cond}.{det}.preproc_gpu_ms"] = _fmt(r.get("preproc_gpu_ms"), 2, 1.0)

    if gate_df is not None:
        gate_df.to_csv(TABLES_DIR / "Table_Gate_Agreement.csv", index=False)
        for _, r in gate_df.iterrows():
            gn = str(r["gate_name"]).lower().replace("-", "_")
            reg[f"gate.{gn}.sr_rate"] = _fmt(r["test_sr_rate"] * 100.0, 2, 1.0)
            reg[f"gate.{gn}.kappa"] = _fmt(r["kappa"], 4, 1.0)
            reg[f"gate.{gn}.auc"] = _fmt(r["roc_auc"], 4, 1.0)

    if p_sahi:
        sahi_df = pd.read_csv(p_sahi)
        sahi_df.to_csv(TABLES_DIR / "Table_SAHI.csv", index=False)
        for _, r in sahi_df.iterrows():
            m = str(r["method"]).lower().replace("-", "_").replace("+", "_")
            reg[f"sahi.{m}.map50"] = _fmt(r["mAP50"], 2, 100.0)
            reg[f"sahi.{m}.micro_ap50"] = _fmt(r.get("micro_ap50"), 2, 100.0)
            reg[f"sahi.{m}.ms_per_img"] = _fmt(r["gpu_ms_per_img"], 2, 1.0)

    if p_lad:
        lad_df = pd.read_csv(p_lad)
        for _, r in lad_df.iterrows():
            sz = str(int(r["imgsz"]))
            reg[f"ladder.yolo26n_{sz}.map50"] = _fmt(r["mAP50"], 2, 100.0)
            reg[f"ladder.yolo26n_{sz}.micro_ap50"] = _fmt(r["micro_ap50"], 2, 100.0)

    # 4. NB04 SR-Consistent Training & Case A/B Rule
    p_srtr = _find_file(["NB04_sr_consistent_training_gpu/sr_consistent_results.csv"])
    p_case = _find_file(["NB04_sr_consistent_training_gpu/case_decision_metrics.json"])
    if p_srtr:
        srtr_df = pd.read_csv(p_srtr)
        srtr_df.to_csv(TABLES_DIR / "Table_SR_Consistent_Training.csv", index=False)
        for _, r in srtr_df.iterrows():
            m = str(r["regime"]).lower().replace("-", "_")
            reg[f"sr_train.{m}.map50"] = _fmt(r["mAP50_mean"], 2, 100.0)
            reg[f"sr_train.{m}.micro_ap50"] = _fmt(r["micro_ap50_mean"], 2, 100.0)

    case_decision = "B"
    if p_case:
        cd = json.loads(p_case.read_text(encoding="utf-8"))
        cond1 = bool(cd.get("cond1_sr_beats_direct_micro_1pt_both_seeds", False))
        cond2 = False
        if gate_df is not None and not gate_df.empty:
            cond2 = float(gate_df["kappa"].max()) >= 0.40
        cond3 = False
        if abl_df is not None and not abl_df.empty:
            c2 = abl_df[(abl_df["condition"] == "C2_Blanket_SwinIRx2") & (abl_df["detector"] == "YOLO26n")]
            c4 = abl_df[(abl_df["condition"] == "C4_Learned_Gate_SwinIRx2") & (abl_df["detector"] == "YOLO26n")]
            if not c2.empty and not c4.empty:
                cond3 = (float(c4.iloc[0]["mAP50"]) >= 0.99 * float(c2.iloc[0]["mAP50"])) and (float(c4.iloc[0]["sr_rate_pct"]) < 95.0)
        case_decision = "A" if (cond1 and cond2 and cond3) else "B"
        reg["case_a_cond1"] = str(cond1)
        reg["case_a_cond2"] = str(cond2)
        reg["case_a_cond3"] = str(cond3)
    reg["case_decision"] = case_decision

    # 5. NB05 Latency
    p_lat_s = _find_file(["NB05_latency_gpu/latency_stages.csv"])
    p_lat_e = _find_file(["NB05_latency_gpu/latency_e2e_routes.csv"])
    p_lat_t = _find_file(["NB05_latency_gpu/sustained_throughput.json"])
    lat_info = json.loads(p_lat_t.read_text(encoding="utf-8")) if p_lat_t else {}
    if p_lat_s:
        ls = pd.read_csv(p_lat_s)
        ls.to_csv(TABLES_DIR / "Table_Latency_Stages.csv", index=False)
        for _, r in ls.iterrows():
            st = str(r["stage"]).lower().replace("-", "_").replace(" ", "_")
            pr = str(r["precision"]).lower()
            reg[f"latency.stage.{st}.{pr}.mean_ms"] = _fmt(r["mean_ms"], 2, 1.0)
            reg[f"latency.stage.{st}.{pr}.p95_ms"] = _fmt(r["p95_ms"], 2, 1.0)
    if p_lat_e:
        le = pd.read_csv(p_lat_e)
        le.to_csv(TABLES_DIR / "Table_Latency_E2E.csv", index=False)
        for _, r in le.iterrows():
            rt = str(r["route"]).lower().replace("-", "_")
            md = str(r["mode"]).lower()
            reg[f"latency.e2e.{rt}.{md}.mean_ms"] = _fmt(r["mean_ms"], 2, 1.0)
            reg[f"latency.e2e.{rt}.{md}.p95_ms"] = _fmt(r["p95_ms"], 2, 1.0)
            reg[f"latency.e2e.{rt}.{md}.fps"] = _fmt(r["fps"], 2, 1.0)
    for k in ("weighted_fps", "weighted_mean_ms", "sustained_fps_1000", "peak_vram_mb", "mean_power_w", "gpu_name"):
        if k in lat_info:
            reg[f"latency.{k}"] = str(lat_info[k])

    # 6. NB06 Compression & Op Profile
    p_comp = _find_file(["NB06_compression_cpu/compression_full.csv"])
    p_prof = _find_file(["NB06_compression_cpu/onnx_op_profile.csv"])
    comp_df = pd.read_csv(p_comp) if p_comp else None
    if comp_df is not None:
        comp_df.to_csv(TABLES_DIR / "Table_Compression.csv", index=False)
        (TABLES_DIR / "Table_Compression.md").write_text(_df_to_md(comp_df), encoding="utf-8")
        for _, r in comp_df.iterrows():
            ms = str(r["model"]).lower().replace("-", "_")
            fm = str(r["format"]).lower().replace(" ", "_").replace("-", "_").replace("/", "_")
            reg[f"comp.{ms}.{fm}.disk_mb"] = _fmt(r["disk_mb"], 2, 1.0)
            reg[f"comp.{ms}.{fm}.rss_mb"] = _fmt(r["peak_rss_mb"], 1, 1.0)
            reg[f"comp.{ms}.{fm}.mean_ms"] = _fmt(r["mean_ms"], 2, 1.0)
            reg[f"comp.{ms}.{fm}.p95_ms"] = _fmt(r["p95_ms"], 2, 1.0)
            reg[f"comp.{ms}.{fm}.map50"] = _fmt(r["mAP50"], 2, 100.0)
            reg[f"comp.{ms}.{fm}.nan_imgs"] = str(int(r["nan_images"]))
    if p_prof:
        pd.read_csv(p_prof).to_csv(TABLES_DIR / "Table_ONNX_Op_Profile.csv", index=False)

    # 7. NB07 Cross-Dataset PKU
    p_pku = _find_file(["NB07_cross_dataset_pku_gpu/pku_results.csv"])
    if p_pku:
        pk = pd.read_csv(p_pku)
        pk.to_csv(TABLES_DIR / "Table_PKU_CrossDataset.csv", index=False)
        for _, r in pk.iterrows():
            rg = str(r["regime"]).lower()
            md = str(r["method"]).lower().replace("-", "_")
            reg[f"pku.{rg}.{md}.map50"] = _fmt(r["mAP50"], 2, 100.0)
            reg[f"pku.{rg}.{md}.f1"] = _fmt(r["f1"], 4, 1.0)

    # Generate clean publication figures
    _draw_fig1_architecture(FIGURES_DIR / "Fig1_Architecture_DataFlow.png", meta, lat_info)
    _draw_fig2_routing(FIGURES_DIR / "Fig2_ARR_Routing_Analysis.png", abl_df, gate_df)
    _draw_fig_fusion(FIGURES_DIR / "Fig5_Fusion_and_Scale.png", sum_df, scl_df)
    _draw_fig_compression(FIGURES_DIR / "Fig6_Compression_Accuracy.png", comp_df)

    reg_path = RESULTS_DIR / "registry.json"
    reg_path.write_text(json.dumps(reg, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Aggregated {len(reg)} registry keys -> {reg_path}")
    print(f"Case decision: {case_decision}")


if __name__ == "__main__":
    main()
