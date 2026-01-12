#!/usr/bin/env python3
# stereo_project/run_stereo_depth_od.py
import argparse
import csv
import glob
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from utils.crestereo_onnx import CreStereoConfig, CreStereoONNX
from utils.stereo_od_notebook_utils import (
    add_depth,
    calc_depth_map_from_P,
    compute_disparity,
    draw_mask_contours,
    draw_predictions,
    find_distances,
    find_distances_from_masks,
    get_P_rect_02_03_from_kitti_cam_to_cam,
    kitti_num_disparities_for_min_depth,
    match_and_mae,
    overlay_instance_masks,
    read_kitti_labels_xyxy_distance,
    run_obstacle_detection,
    run_obstacle_segmentation,
    visualize_depth_map,
)


def _split_csv(s: str) -> tuple[str, ...]:
    parts = [p.strip() for p in (s or "").split(",")]
    return tuple(p for p in parts if p)


def _parse_sgbm_params(s: str) -> dict:
    params = {}
    for part in (s or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid --sgbm_params entry (expected key=val): {part}")
        key, val = part.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            raise ValueError(f"Invalid --sgbm_params entry (empty key): {part}")
        if val.lower() in ("true", "false"):
            params[key] = (val.lower() == "true")
            continue
        try:
            if any(c in val for c in (".", "e", "E")):
                params[key] = float(val)
            else:
                params[key] = int(val)
        except ValueError as exc:
            raise ValueError(f"Invalid --sgbm_params value for {key}: {val}") from exc
    return params


def _normalize_stereo_method(name: str) -> str:
    m = (name or "").strip().lower()
    if m in ("deep", "crestereo"):
        return "crestereo"
    if m in ("classical", "sgbm"):
        return "sgbm"
    raise ValueError("--stereo must be one of: deep, classical, crestereo, sgbm")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="KITTI RAW seq root (image_02/image_03/calib)")
    ap.add_argument("--out_dir", default="output_pipeline", help="Output folder under data_root")
    ap.add_argument("--index", type=int, default=0, help="Index of the frame to process (ignored if --all)")
    ap.add_argument("--all", action="store_true", help="Process all frames in the left folder")

    ap.add_argument(
        "--stereo",
        default="classical",
        choices=["classical", "deep", "sgbm", "crestereo"],
        help="Depth backend: classical/sgbm or deep/crestereo",
    )
    ap.add_argument("--crestereo_model", default="", help="Path to CREStereo ONNX model (required for deep)")
    ap.add_argument("--crestereo_provider", default="CPUExecutionProvider")
    ap.add_argument("--crestereo_input_w", type=int, default=0)
    ap.add_argument("--crestereo_input_h", type=int, default=0)

    ap.add_argument("--min_depth_m", type=float, default=3.0, help="Min depth of interest (auto numDisparities)")
    ap.add_argument("--num_disparities", type=int, default=0, help="StereoSGBM numDisparities (0=auto)")
    ap.add_argument("--block_size", type=int, default=5, help="StereoSGBM blockSize (odd >= 3)")
    ap.add_argument(
        "--sgbm_params",
        default="",
        help="Comma-separated key=val overrides for StereoSGBM (e.g. numDisparities=160,uniquenessRatio=5)",
    )
    ap.add_argument("--z_max", type=float, default=80.0, help="Max depth (meters); farther values set to 0")
    ap.add_argument("--disp_min", type=float, default=0.0, help="Min disparity treated as valid")

    ap.add_argument("--detector", default="bbox", choices=["bbox", "seg"], help="Detection mode")
    ap.add_argument("--det_weights", default="yolo11n.pt")
    ap.add_argument("--seg_weights", default="yolo11n-seg.pt")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    ap.add_argument("--iou", type=float, default=0.70, help="YOLO-seg NMS IoU threshold (seg only)")
    ap.add_argument("--mask_thr", type=float, default=0.50, help="Seg mask binarization threshold (seg only)")
    ap.add_argument("--keep_classes", default="person,car", help="Comma-separated class names to keep")
    ap.add_argument("--distance_method", default="median", choices=["center", "closest", "average", "median"])
    ap.add_argument(
        "--seg_distance_method",
        default="median",
        help="Distance from mask: center|closest|average|median|pXX (e.g. p30)",
    )
    ap.add_argument("--seg_bottom_ratio", type=float, default=0.1, help="Keep bottom X% of mask (0 disables)")
    ap.add_argument("--seg_min_valid", type=int, default=50, help="Min valid depth pixels inside mask")
    ap.add_argument("--seg_mask_erode_ksize", type=int, default=0, help="Erode mask kernel size (odd; 0 disables)")
    ap.add_argument("--seg_mask_erode_iters", type=int, default=1, help="Mask erosion iterations")

    ap.add_argument("--save_visuals", action="store_true", help="Save depth/overlay PNGs")
    ap.add_argument("--save_depth", action="store_true", help="Save depth_map_*.npy for each frame")
    args = ap.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = (data_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    images_L = sorted(glob.glob(str(data_root / "image_02" / "data" / "*.png")))
    images_R = sorted(glob.glob(str(data_root / "image_03" / "data" / "*.png")))
    if not images_L or not images_R:
        raise RuntimeError(f"No images found under {data_root}")

    calib_path = data_root / "calib" / "calib_cam_to_cam.txt"
    p_left, p_right = get_P_rect_02_03_from_kitti_cam_to_cam(str(calib_path))

    stereo_method = _normalize_stereo_method(args.stereo)
    crestereo = None
    if stereo_method == "crestereo":
        if not args.crestereo_model:
            raise ValueError("--crestereo_model is required for --stereo deep/crestereo")
        crestereo = CreStereoONNX(
            CreStereoConfig(
                model_path=str(args.crestereo_model),
                input_w=int(args.crestereo_input_w),
                input_h=int(args.crestereo_input_h),
                provider=str(args.crestereo_provider),
            )
        )

    sgbm_params = _parse_sgbm_params(args.sgbm_params)
    block_size = int(args.block_size)
    if "blockSize" in sgbm_params:
        block_size = int(sgbm_params["blockSize"])
    if block_size < 3 or (block_size % 2) == 0:
        raise ValueError("--block_size must be odd and >= 3")

    num_disp = int(args.num_disparities)
    if num_disp <= 0:
        num_disp = kitti_num_disparities_for_min_depth(
            p_left,
            p_right,
            z_min_m=float(args.min_depth_m),
            safety_factor=1.30,
            min_num=0,
            max_num=None,
        )
    if "numDisparities" in sgbm_params:
        num_disp = int(sgbm_params["numDisparities"])
    if num_disp % 16 != 0:
        raise ValueError("--num_disparities must be divisible by 16")

    if not (0.0 <= args.conf <= 1.0):
        raise ValueError("--conf must be in [0,1]")
    if not (0.0 <= args.iou <= 1.0):
        raise ValueError("--iou must be in [0,1]")
    if not (0.0 < args.mask_thr <= 1.0):
        raise ValueError("--mask_thr must be in (0,1]")
    if args.seg_bottom_ratio < 0.0:
        raise ValueError("--seg_bottom_ratio must be >= 0")
    if args.seg_min_valid < 0:
        raise ValueError("--seg_min_valid must be >= 0")
    if args.seg_mask_erode_ksize and ((args.seg_mask_erode_ksize % 2) == 0 or args.seg_mask_erode_ksize < 3):
        raise ValueError("--seg_mask_erode_ksize must be odd and >= 3 (or 0 to disable)")
    if args.seg_mask_erode_iters < 1:
        raise ValueError("--seg_mask_erode_iters must be >= 1")

    keep_classes = _split_csv(args.keep_classes)
    if not keep_classes:
        raise ValueError("--keep_classes must contain at least one class name")

    det_model = None
    seg_model = None
    if args.detector == "bbox":
        det_model = YOLO(args.det_weights)
    else:
        seg_model = YOLO(args.seg_weights)

    labels = []
    labels_dir = data_root / "label_2_from_tracklets"
    if labels_dir.exists():
        labels = sorted(labels_dir.glob("*.txt"))

    N = min(len(images_L), len(images_R))
    if args.all:
        indices = list(range(N))
    else:
        if args.index < 0 or args.index >= N:
            raise ValueError(f"--index {args.index} is out of range for {N} frames")
        indices = [args.index]

    rows = []

    for index in indices:
        img_left = cv2.imread(images_L[index])
        img_right = cv2.imread(images_R[index])
        if img_left is None or img_right is None:
            print(f"[WARN] Failed to read left/right image at index={index}")
            continue

        if stereo_method == "crestereo":
            if crestereo is None:
                raise RuntimeError("CREStereo model not initialized")
            disparity_left = crestereo.compute_disparity(img_left, img_right)
        else:
            img_left_gray = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
            img_right_gray = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)
            disparity_left = compute_disparity(
                img_left_gray,
                img_pair=img_right_gray,
                num_disparities=num_disp,
                block_size=block_size,
                matcher="stereo_sgbm",
                show_disparity=False,
                sgbm_params=sgbm_params if sgbm_params else None,
            )

        depth_map = calc_depth_map_from_P(
            disparity_left,
            p_left,
            p_right,
            z_max=float(args.z_max),
            d_min=float(args.disp_min),
        )

        if args.save_depth:
            np.save(out_dir / f"depth_map_{index:06d}.npy", depth_map)

        if args.save_visuals:
            depth_vis = visualize_depth_map(depth_map, z_max=float(args.z_max), invalid_value=0.0, invert=True)
            cv2.imwrite(str(out_dir / f"depth_vis_{index:06d}.png"), depth_vis)

        if args.detector == "bbox":
            result_img, pred_bboxes, pred_classes, pred_conf = run_obstacle_detection(
                det_model,
                img_left,
                conf=float(args.conf),
                keep_classes=keep_classes,
            )
            result_img = draw_predictions(pred_bboxes, pred_classes, pred_conf, result_img)
            depth_list = find_distances(depth_map, pred_bboxes, img_left, method=str(args.distance_method))
            vis = add_depth(depth_list, result_img.copy(), pred_bboxes)

            if args.save_visuals:
                cv2.imwrite(str(out_dir / f"result_with_depth_{index:06d}.png"), vis)
        else:
            seg_img, seg_bboxes, seg_classes, seg_conf, seg_masks = run_obstacle_segmentation(
                seg_model,
                img_left,
                conf=float(args.conf),
                iou=float(args.iou),
                mask_threshold=float(args.mask_thr),
                keep_classes=keep_classes,
            )

            bottom_ratio = None if float(args.seg_bottom_ratio) <= 0.0 else float(args.seg_bottom_ratio)
            if seg_masks is not None and getattr(seg_masks, "shape", (0,))[0] > 0:
                depth_list = find_distances_from_masks(
                    depth_map,
                    seg_masks,
                    method=str(args.seg_distance_method),
                    min_valid=int(args.seg_min_valid),
                    use_bottom_ratio=bottom_ratio,
                    erode_ksize=int(args.seg_mask_erode_ksize),
                    erode_iters=int(args.seg_mask_erode_iters),
                )
            else:
                depth_list = []

            seg_vis = overlay_instance_masks(seg_img.copy(), seg_masks, alpha=0.45)
            seg_vis = draw_mask_contours(seg_vis, seg_masks, thickness=1)
            seg_vis = draw_predictions(seg_bboxes, seg_classes, seg_conf, seg_vis)
            seg_depth_vis = add_depth(depth_list, seg_vis.copy(), seg_bboxes)

            if args.save_visuals:
                cv2.imwrite(str(out_dir / f"result_with_depth_mask_{index:06d}.png"), seg_depth_vis)

            pred_bboxes = seg_bboxes
            pred_classes = seg_classes

        gt_list = []
        if index < len(labels):
            gt_list = read_kitti_labels_xyxy_distance(str(labels[index]), keep_classes=keep_classes)

        mae, matches = match_and_mae(
            pred_bboxes,
            pred_classes,
            depth_list,
            img_left.shape,
            gt_list,
            iou_thresh=0.3,
        )

        rows.append(
            {
                "frame": int(index),
                "stereo": str(stereo_method),
                "detector": str(args.detector),
                "num_det": int(len(pred_classes)),
                "mean_depth_m": float(np.nanmean(depth_list)) if len(depth_list) else float("nan"),
                "mae_m": float(mae),
                "matches": int(matches),
            }
        )

    csv_path = out_dir / "summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys() if rows else ["frame"])
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()
