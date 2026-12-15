"""Local verification tests for pcb_rev_lib.py."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

LIB_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(p for p in LIB_DIR.parents if (p / "ai_workplace").is_dir())
sys.path.insert(0, str(LIB_DIR))
sys.path.insert(0, str(REPO_ROOT / "ai_workplace" / "src"))

import pcb_rev_lib as L
from adaptive_preprocessor import DefectScaleRouter
from ultralytics import YOLO


def test_splits() -> None:
    splits = L.get_splits()
    tr, iv, te = splits["train"], splits["ival"], splits["test"]
    assert len(tr) == 7000 and len(iv) == 1208 and len(te) == 2051
    tr_s = {p.stem for p in tr}
    iv_s = {p.stem for p in iv}
    te_s = {p.stem for p in te}
    assert len(tr_s & iv_s) == 0
    assert len(tr_s & te_s) == 0
    assert len(iv_s & te_s) == 0
    with tempfile.TemporaryDirectory() as td:
        yp = L.write_split_yaml(Path(td))
        assert yp.exists()
        assert (Path(td) / "ival.txt").exists()
    print("[PASS] test_splits: 7000 / 1208 / 2051 disjoint")


def test_arr_features_match_original() -> None:
    splits = L.get_splits()
    router = DefectScaleRouter(area_threshold=0.005, edge_threshold=0.03, contrast_threshold=25.0, hf_threshold=0.7)
    for p in splits["test"][:5]:
        im = cv2.imread(str(p))
        feat = L.arr_features(im)
        ns_orig, meta_orig = router.route_single(im, None)
        assert abs(feat["d_edge"] - meta_orig["edge_density"]) < 1e-9
        assert abs(feat["sigma_contrast"] - meta_orig["contrast_var"]) < 1e-9
        assert abs(feat["eta_hf"] - meta_orig["hf_ratio"]) < 1e-9
        assert L.arr_route_v2(feat) == ns_orig
    print("[PASS] test_arr_features_match_original (5 images)")


def _v3_fuse_custom_eq9(yp: np.ndarray, dp: np.ndarray, wy: float = 1.0, wd: float = 1.5, iou_thr: float = 0.50, skip_thr: float = 0.05) -> np.ndarray:
    """Exact copy of revision_v3 Cell 3 fuse_custom_eq9 for equivalence testing."""
    pts = []
    for mid, arr in ((0, yp), (1, dp)):
        if len(arr):
            m = arr[:, 4] >= skip_thr
            if m.any():
                sub = arr[m]
                pts.append(np.column_stack([sub, np.full(len(sub), mid)]))
    if not pts:
        return np.zeros((0, 6))
    comb = np.vstack(pts)
    out = []
    for c in np.unique(comb[:, 5]):
        sub = comb[comb[:, 5] == c]
        sub = sub[np.argsort(-sub[:, 4])]
        clusters = []
        for row in sub:
            b, s, mid = row[:4], float(row[4]), int(row[6])
            w = wy if mid == 0 else wd
            best_k = -1
            if clusters:
                ious = L._box_iou_mat(b[None, :], np.asarray([cl["box"] for cl in clusters]))[0]
                elig = [ci for ci, cl in enumerate(clusters) if mid not in cl["mods"] and ious[ci] >= iou_thr]
                if elig:
                    best_k = max(elig, key=lambda ci: float(ious[ci]))
            if best_k == -1:
                clusters.append({"box": b.copy(), "swc_b": b * (w * s), "swc": w * s, "sw": w, "mods": {mid}})
            else:
                cl = clusters[best_k]
                cl["swc_b"] += b * (w * s)
                cl["swc"] += w * s
                cl["sw"] += w
                cl["mods"].add(mid)
                cl["box"] = cl["swc_b"] / max(cl["swc"], 1e-12)
        for cl in clusters:
            cf = (cl["swc"] / max(cl["sw"], 1e-12)) * (min(len(cl["mods"]), 2) / 2.0)
            out.append([*cl["box"], min(1.0, cf), c])
    return np.asarray(out) if out else np.zeros((0, 6))


def test_fusion_and_coco_eval() -> None:
    # (a) Proposition 3 synthetic checks
    y_syn = np.array([[0.1, 0.1, 0.3, 0.3, 0.80, 0.0], [0.5, 0.5, 0.7, 0.7, 0.60, 0.0]])
    d_syn = np.array([[0.1, 0.1, 0.3, 0.3, 0.80, 0.0], [0.8, 0.8, 0.9, 0.9, 0.70, 1.0]])
    fused_syn = L.fuse_cdwbf([y_syn, d_syn], weights=(1.0, 1.5), iou_thr=0.5, skip_thr=0.001)
    # Match pair with equal c=0.80 -> cf = 0.80
    c0 = fused_syn[fused_syn[:, 5] == 0]
    assert np.isclose(c0[0, 4], 0.80, atol=1e-7)
    # Singleton YOLO (0.60) -> cf = 0.30; Singleton DETR (0.70) -> cf = 0.35
    assert np.isclose(c0[1, 4], 0.30, atol=1e-7)
    c1 = fused_syn[fused_syn[:, 5] == 1]
    assert np.isclose(c1[0, 4], 0.35, atol=1e-7)
    # (c) Two overlapping boxes from the same detector stay separate
    y_dup = np.array([[0.1, 0.1, 0.3, 0.3, 0.9, 0.0], [0.11, 0.11, 0.3, 0.3, 0.7, 0.0]])
    f_dup = L.fuse_cdwbf([y_dup, np.zeros((0, 6))], weights=(1.0, 1.5), iou_thr=0.5, skip_thr=0.001)
    assert len(f_dup) == 2 and np.allclose(f_dup[:, 4], [0.45, 0.35], atol=1e-7)

    # Real predictions on 100 test images using local checkpoints
    yolo_ckpt = REPO_ROOT / "MODEL RESULTS" / "MORE TRAINING" / "YOLO" / "best.pt"
    detr_ckpt = REPO_ROOT / "MODEL RESULTS" / "MORE TRAINING" / "DETR" / "best.pt"
    assert yolo_ckpt.exists() and detr_ckpt.exists()

    splits = L.get_splits()
    sub100 = splits["test"][:100]
    gt100 = L.read_gt(sub100)

    ym = YOLO(str(yolo_ckpt))
    y_preds = L.predict_split(ym, sub100, imgsz=640, conf=0.001, max_det=300, device="cpu")

    # Compare coco_eval against Ultralytics model.val() on the exact same 100-image list
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        img_list = td_p / "sub100.txt"
        img_list.write_text("\n".join(p.as_posix() for p in sub100) + "\n", encoding="utf-8")
        yaml_p = td_p / "sub100.yaml"
        names_block = "\n".join(f"  {i}: {L.CLASS_NAMES[i]}" for i in range(9))
        yaml_p.write_text(
            f"path: {td_p.as_posix()}\ntrain: {img_list.as_posix()}\nval: {img_list.as_posix()}\nnc: 9\nnames:\n{names_block}\n",
            encoding="utf-8",
        )
        r_val = ym.val(data=str(yaml_p), split="val", imgsz=640, batch=1, rect=False, device="cpu", plots=False, verbose=False, project=str(td_p / "runs"), name="v")
        ul_map50 = float(r_val.box.map50)

    ev_lib = L.coco_eval(gt100, y_preds)
    diff_pt = abs(ev_lib["mAP50"] - ul_map50) * 100.0
    print(f"[INFO] 100-img YOLO mAP@50: lib={ev_lib['mAP50']:.4f}, ultralytics.val={ul_map50:.4f}, diff={diff_pt:.2f} pt")
    assert diff_pt <= 2.0, f"coco_eval mAP@50 differed from Ultralytics val by {diff_pt:.2f} pt (>2.0)"

    # Compare fuse_cdwbf vs v3 fuse_custom_eq9 on 20 real images (using DETR on 20 images)
    from ultralytics import RTDETR
    dm = RTDETR(str(detr_ckpt))
    sub20 = sub100[:20]
    d_preds20 = L.predict_split(dm, sub20, imgsz=640, conf=0.001, max_det=300, device="cpu")

    for p in sub20:
        ya = y_preds[p.stem]
        da = d_preds20[p.stem]
        f_lib = L.fuse_cdwbf([ya, da], weights=(1.0, 1.5), iou_thr=0.5, skip_thr=0.05)
        f_ref = _v3_fuse_custom_eq9(ya, da, wy=1.0, wd=1.5, iou_thr=0.5, skip_thr=0.05)
        assert f_lib.shape == f_ref.shape, f"Shape mismatch on {p.stem}"
        if len(f_lib):
            assert np.allclose(f_lib, f_ref, atol=1e-6), f"Value mismatch on {p.stem}"

        # Run all fusion baselines
        _ = L.fuse_nms([ya, da], iou_thr=0.5, skip_thr=0.001)
        _ = L.fuse_soft_nms([ya, da], iou_thr=0.5, skip_thr=0.001)
        _ = L.fuse_wbf_stock([ya, da], weights=(1.0, 1.5), iou_thr=0.5, skip_thr=0.001)
        _ = L.fuse_v2_deployed(ya, da, weights=(1.0, 1.5), iou_thr=0.5, skip_thr=0.01)

    print("[PASS] test_fusion_and_coco_eval (Prop 3, v3 equivalence <=1e-6 on 20 imgs, all baselines, coco_eval vs val <=2pt)")


if __name__ == "__main__":
    test_splits()
    test_arr_features_match_original()
    test_fusion_and_coco_eval()
    print("ALL LOCAL LIB TESTS PASSED")
