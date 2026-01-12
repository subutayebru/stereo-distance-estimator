#  stereo_project/utils/stereo_od_notebook_utils.py
from __future__ import annotations
import numpy as np
import cv2

def visualize_depth_map(
    depth_m: np.ndarray,
    *,
    z_max: float | None = 60.0,
    invalid_value: float = 0.0,
    invert: bool = True,
    colormap: int = cv2.COLORMAP_TURBO,
) -> np.ndarray:
    """
    Convert a depth map (meters) to a colored BGR uint8 visualization.

    - Invalid depth (<= invalid_value or non-finite) is rendered black.
    - If z_max is None or <= 0, uses the max valid depth in this map.
    - If invert=True, closer points are brighter.
    """
    if depth_m.ndim != 2:
        raise ValueError("depth_m must be a 2D array")
    depth = depth_m.astype(np.float32, copy=False)
    valid = np.isfinite(depth) & (depth > invalid_value)

    if not np.any(valid):
        return np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)

    if z_max is None or z_max <= 0:
        z_max = float(np.max(depth[valid]))
        if z_max <= 0:
            return np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)

    valid = valid & (depth <= float(z_max))

    if not np.any(valid):
        return np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)

    depth_clip = np.clip(depth, 0.0, float(z_max))
    if invert:
        norm = (float(z_max) - depth_clip) / float(z_max)
    else:
        norm = depth_clip / float(z_max)

    gray = (norm * 255.0).astype(np.uint8)
    color = cv2.applyColorMap(gray, colormap)
    color[~valid] = 0
    return color


# -------------------------
# STEP 2: disparity
# -------------------------
def disparity_estimator(img_l_path, img_r_path):
    image_left = cv2.imread(img_l_path)
    image_right = cv2.imread(img_r_path)

    if image_left is None or image_right is None:
        raise FileNotFoundError(f"Could not read images:\n{img_l_path}\n{img_r_path}")

    img_left_gray = cv2.cvtColor(image_left, cv2.COLOR_BGR2GRAY)
    img_right_gray = cv2.cvtColor(image_right, cv2.COLOR_BGR2GRAY)

    num_disparities = 256
    block_size = 15

    bm = cv2.StereoBM_create(numDisparities=num_disparities, blockSize=block_size)
    disp = bm.compute(img_left_gray, img_right_gray).astype(np.float32) / 16.0
    return disp


def compute_disparity(
    image,
    img_pair,
    num_disparities=6 * 16,
    block_size=15,
    window_size=None,
    matcher="stereo_sgbm",
    show_disparity=False,
    sgbm_params: dict | None = None,
):
    """
    Create a Stereo BM or Stereo SGBM Matcher
    Compute the Matching
    Return disparity (float32) scaled by 1/16
    """
    if num_disparities % 16 != 0:
        raise ValueError("num_disparities must be divisible by 16")

    if matcher == "stereo_bm":
        stereo = cv2.StereoBM_create(numDisparities=num_disparities, blockSize=block_size)
    elif matcher == "stereo_sgbm":
        if image.ndim == 2:
            channels = 1
        else:
            channels = int(image.shape[2])

        penalty_window = window_size if window_size is not None else block_size
        params = {
            "minDisparity": 0,
            "numDisparities": num_disparities,
            "blockSize": block_size,
            "P1": 8 * channels * (penalty_window**2),
            "P2": 32 * channels * (penalty_window**2),
            "disp12MaxDiff": 1,
            "uniquenessRatio": 10,
            "speckleWindowSize": 100,
            "speckleRange": 2,
            "preFilterCap": 63,
            "mode": cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        }
        if sgbm_params:
            params.update(sgbm_params)

        stereo = cv2.StereoSGBM_create(
            minDisparity=int(params["minDisparity"]),
            numDisparities=int(params["numDisparities"]),
            blockSize=int(params["blockSize"]),
            P1=int(params["P1"]),
            P2=int(params["P2"]),
            disp12MaxDiff=int(params["disp12MaxDiff"]),
            uniquenessRatio=int(params["uniquenessRatio"]),
            speckleWindowSize=int(params["speckleWindowSize"]),
            speckleRange=int(params["speckleRange"]),
            preFilterCap=int(params["preFilterCap"]),
            mode=int(params["mode"]),
        )
    else:
        raise ValueError("matcher must be 'stereo_sgbm' or 'stereo_bm'")

    disp = stereo.compute(image, img_pair).astype(np.float32) / 16.0
    return disp


# -------------------------
# STEP 3: depth + calib
# -------------------------
def get_calibration_parameters(file):
    with open(file, 'r') as f:
        fin = f.readlines()
        p_left = p_right = p_ro_rect = p_velo_to_cam = p_imu_to_velo = None
        for line in fin:
            if line[:2] == 'P2':
                p_left = np.array(line[4:].strip().split(" ")).astype('float32').reshape(3, -1)
            elif line[:2] == 'P3':
                p_right = np.array(line[4:].strip().split(" ")).astype('float32').reshape(3, -1)
            elif line[:7] == 'R0_rect':
                p_ro_rect = np.array(line[9:].strip().split(" ")).astype('float32').reshape(3, -1)
            elif line[:14] == 'Tr_velo_to_cam':
                p_velo_to_cam = np.array(line[16:].strip().split(" ")).astype('float32').reshape(3, -1)
            elif line[:14] == 'Tr_imu_to_velo':
                p_imu_to_velo = np.array(line[16:].strip().split(" ")).astype('float32').reshape(3, -1)

    return p_left, p_right, p_ro_rect, p_velo_to_cam, p_imu_to_velo

def decompose_projection_matrix(p):
    k, r, t, _, _, _, _ = cv2.decomposeProjectionMatrix(p)
    t = t / t[3]  # Back from homogeneous
    return k, r, t


def calc_depth_map(disp_left, k_left, t_left, t_right):
    f = k_left[0, 0]
    b = abs(t_left[0] - t_right[0])

    disp = disp_left.copy()
    disp[disp == 0] = 0.1
    disp[disp == -1] = 0.1

    depth_map = np.ones(disp.shape, np.single)
    depth_map[:] = f * b / disp[:]
    return depth_map

def get_P_rect_02_03_from_kitti_cam_to_cam(calib_cam_to_cam_path: str):
    """
    KITTI RAW: reads calib_cam_to_cam.txt and returns:
      P_left  = P_rect_02 (3x4)
      P_right = P_rect_03 (3x4)
    """
    p_left = None
    p_right = None

    with open(calib_cam_to_cam_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("P_rect_02:"):
                vals = line.split(":", 1)[1].strip().split()
                p_left = np.array(vals, dtype=np.float32).reshape(3, 4)
            elif line.startswith("P_rect_03:"):
                vals = line.split(":", 1)[1].strip().split()
                p_right = np.array(vals, dtype=np.float32).reshape(3, 4)

    if p_left is None or p_right is None:
        raise ValueError("Could not find P_rect_02 / P_rect_03 in calib_cam_to_cam.txt")

    return p_left, p_right

def kitti_focal_length_and_baseline_from_P_rect(
    p_left: np.ndarray, p_right: np.ndarray
) -> tuple[float, float]:
    """
    For KITTI RAW rectified cameras, recover:
      f = fx from P_rect_02
      B = |Tx03/f03 - Tx02/f02|
    where the rectified projection matrix has the form:
      P = [ f 0 cx Tx ; 0 f cy 0 ; 0 0 1 0 ]
    """
    f_left = float(p_left[0, 0])
    f_right = float(p_right[0, 0])
    if abs(f_left) < 1e-9 or abs(f_right) < 1e-9:
        raise ValueError("Invalid focal length in P_rect matrices")

    tx_left = float(p_left[0, 3]) / f_left
    tx_right = float(p_right[0, 3]) / f_right
    baseline = abs(tx_right - tx_left)
    return f_left, baseline


def disparity_px_from_depth_m(fx_px: float, baseline_m: float, depth_m: float) -> float:
    """
    Convert depth (meters) -> disparity (pixels) for rectified stereo:
      d = fx * B / Z
    """
    if depth_m <= 0:
        raise ValueError("depth_m must be > 0")
    if fx_px <= 0:
        raise ValueError("fx_px must be > 0")
    if baseline_m <= 0:
        raise ValueError("baseline_m must be > 0")
    return float(fx_px) * float(baseline_m) / float(depth_m)


def depth_m_from_disparity_px(fx_px: float, baseline_m: float, disparity_px: float) -> float:
    """
    Convert disparity (pixels) -> depth (meters) for rectified stereo:
      Z = fx * B / d
    """
    if disparity_px <= 0:
        raise ValueError("disparity_px must be > 0")
    if fx_px <= 0:
        raise ValueError("fx_px must be > 0")
    if baseline_m <= 0:
        raise ValueError("baseline_m must be > 0")
    return float(fx_px) * float(baseline_m) / float(disparity_px)


def _ceil_to_multiple(x: float, multiple: int) -> int:
    if multiple <= 0:
        raise ValueError("multiple must be > 0")
    return int(np.ceil(float(x) / float(multiple)) * int(multiple))


def kitti_num_disparities_for_min_depth(
    p_left: np.ndarray,
    p_right: np.ndarray,
    z_min_m: float = 2.0,
    *,
    multiple: int = 16,
    safety_factor: float = 1.30,
    min_num: int = 0,
    max_num: int | None = None,
) -> int:
    """
    Choose numDisparities for StereoSGBM based on a minimum depth of interest:
      d_max ≈ f * B / z_min
      numDisparities = ceil(d_max / 16) * 16  (with optional safety_factor)
    """
    if z_min_m <= 0:
        raise ValueError("z_min_m must be > 0")
    if min_num < 0:
        raise ValueError("min_num must be >= 0")

    f, baseline = kitti_focal_length_and_baseline_from_P_rect(p_left, p_right)
    d_max = disparity_px_from_depth_m(f, baseline, z_min_m)
    n = _ceil_to_multiple(d_max * float(safety_factor), multiple)
    n = max(int(min_num), int(n))
    if max_num is not None:
        n = min(int(max_num), n)
    # must be divisible by 16 for OpenCV
    n = _ceil_to_multiple(n, 16)
    return n

def Q_from_P_rectified(p_left: np.ndarray, p_right: np.ndarray) -> np.ndarray:
    """
    Build a reprojection matrix Q directly from rectified projection matrices.
    Produces a point cloud consistent with:
      Z = fx * B / d
      X = (x - cx) * B / d
      Y = (y - cy) * B / d
    """
    fx = float(p_left[0, 0])
    cx = float(p_left[0, 2])
    cy = float(p_left[1, 2])

    # Baseline in meters (positive)
    B = abs(float(p_left[0, 3] - p_right[0, 3]) / fx)
    if B <= 1e-9:
        raise ValueError(f"Baseline too small / invalid: B={B}")

    Q = np.array([
        [1.0, 0.0, 0.0, -cx],
        [0.0, 1.0, 0.0, -cy],
        [0.0, 0.0, 0.0,  fx],
        [0.0, 0.0, 1.0 / B, 0.0],
    ], dtype=np.float64)

    return Q

def calc_depth_map_from_P(disp, p_left, p_right, z_max=80.0, d_min=0.0):
    fx, baseline = kitti_focal_length_and_baseline_from_P_rect(p_left, p_right)

    disp = disp.astype(np.float32).copy()
    disp[disp <= d_min] = 0.0  # reject invalid / tiny disparities

    with np.errstate(divide='ignore', invalid='ignore'):
        depth = fx * baseline / disp

    depth[(disp <= 0) | (~np.isfinite(depth)) | (depth > z_max)] = 0.0
    return depth

# -------------------------
# 3D lifting helpers (from depth map)
# -------------------------
def backproject_depth_to_points(
    depth_m: np.ndarray,
    p_left: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    stride: int = 1,
    z_min: float = 0.0,
    z_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
) -> np.ndarray:
    """
    Backproject depth map pixels to 3D points in rectified left camera coords.
    depth_m: (H,W) meters
    p_left:  3x4 rectified projection matrix (P_rect_02)
    mask:    (H,W) bool, optional
    Returns: (N,3) float32 points [X,Y,Z] in meters.
    """
    if depth_m.ndim != 2:
        raise ValueError("depth_m must be (H,W)")
    if p_left.shape != (3, 4):
        raise ValueError("p_left must be 3x4")
    if stride <= 0:
        raise ValueError("stride must be > 0")

    fx = float(p_left[0, 0])
    fy = float(p_left[1, 1])
    cx = float(p_left[0, 2])
    cy = float(p_left[1, 2])
    if fx <= 0 or fy <= 0:
        raise ValueError("Invalid focal length in p_left")

    depth = depth_m.astype(np.float32, copy=False)
    valid = np.isfinite(depth) & (depth > float(z_min))
    if z_max is not None:
        valid &= (depth <= float(z_max))
    if mask is not None:
        if mask.shape != depth.shape:
            raise ValueError("mask must have same shape as depth_m")
        valid &= mask.astype(bool, copy=False)

    if stride > 1:
        sample = np.zeros_like(valid, dtype=bool)
        sample[::stride, ::stride] = True
        valid &= sample

    ys, xs = np.where(valid)
    if ys.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    Z = depth[ys, xs]
    X = (xs.astype(np.float32) - np.float32(cx)) * (Z / np.float32(fx))
    Y = (ys.astype(np.float32) - np.float32(cy)) * (Z / np.float32(fy))

    if y_min is not None:
        keep = Y >= float(y_min)
        X, Y, Z = X[keep], Y[keep], Z[keep]
    if y_max is not None:
        keep = Y <= float(y_max)
        X, Y, Z = X[keep], Y[keep], Z[keep]

    if Z.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    return np.stack([X, Y, Z], axis=1).astype(np.float32, copy=False)


def estimate_3d_box_from_points(
    points_xyz: np.ndarray,
    *,
    q_low: float = 5.0,
    q_high: float = 95.0,
    location_stat: str = "median",
    estimate_yaw: bool = False,
) -> dict | None:
    """
    Coarse 3D box estimate from a set of 3D points in camera coords.

    Returns dict with:
      - location: (x,y,z) bottom-center-ish in meters
      - dims: (h,w,l) in meters (KITTI ordering: h,w,l)
      - yaw: rotation_y (radians) if estimate_yaw else nan
      - stats: num_points, quantiles used
    """
    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError("points_xyz must be (N,3)")
    if points_xyz.shape[0] == 0:
        return None

    pts = points_xyz[np.all(np.isfinite(points_xyz), axis=1)]
    if pts.shape[0] == 0:
        return None

    if not (0.0 <= q_low < q_high <= 100.0):
        raise ValueError("q_low/q_high must satisfy 0 <= q_low < q_high <= 100")

    x1, y1, z1 = np.percentile(pts, q_low, axis=0)
    x2, y2, z2 = np.percentile(pts, q_high, axis=0)

    w = float(max(0.0, x2 - x1))
    h = float(max(0.0, y2 - y1))
    l = float(max(0.0, z2 - z1))

    stat = (location_stat or "median").strip().lower()
    if stat == "mean":
        x = float(np.mean(pts[:, 0]))
        z = float(np.mean(pts[:, 2]))
    else:
        x = float(np.median(pts[:, 0]))
        z = float(np.median(pts[:, 2]))

    # KITTI location is bottom-center in camera coords; we approximate bottom by high percentile in Y.
    y_bottom = float(y2)

    yaw = float("nan")
    if estimate_yaw and pts.shape[0] >= 10:
        # PCA in XZ plane: principal direction gives rough yaw (unstable for symmetric shapes)
        xz = pts[:, [0, 2]].astype(np.float64, copy=False)
        xz -= np.mean(xz, axis=0, keepdims=True)
        cov = (xz.T @ xz) / max(1.0, float(xz.shape[0] - 1))
        vals, vecs = np.linalg.eigh(cov)
        v = vecs[:, int(np.argmax(vals))]
        yaw = float(np.arctan2(v[0], v[1]))  # atan2(x, z)

    return {
        "location_x": x,
        "location_y": y_bottom,
        "location_z": z,
        "dim_h": h,
        "dim_w": w,
        "dim_l": l,
        "rotation_y": yaw,
        "num_points": int(pts.shape[0]),
        "q_low": float(q_low),
        "q_high": float(q_high),
        "location_stat": stat,
    }


def render_bev(
    points_xyz: np.ndarray,
    boxes_3d: list[dict],
    *,
    x_min: float = -10.0,
    x_max: float = 10.0,
    z_min: float = 0.0,
    z_max: float = 80.0,
    size_px: int = 800,
    render_mode: str = "density",
    point_radius: int = 1,
    point_alpha: float = 0.85,
    density_q: float = 0.99,
    density_gamma: float = 0.55,
) -> np.ndarray:
    """
    Render a simple BEV (top-down XZ) image.
    - X: left/right (meters)
    - Z: forward (meters)
    points_xyz: (N,3) in camera coords
    boxes_3d: list of dicts from estimate_3d_box_from_points() plus optional 'cls'
    Returns: BGR uint8 image (size_px, size_px, 3)
    """
    if size_px <= 0:
        raise ValueError("size_px must be > 0")
    if not (x_min < x_max and z_min < z_max):
        raise ValueError("Invalid x/z ranges")

    img = np.zeros((size_px, size_px, 3), dtype=np.uint8)

    # Grid (every 5m)
    def x_to_u(x: np.ndarray) -> np.ndarray:
        return ((x - float(x_min)) / (float(x_max) - float(x_min)) * (size_px - 1)).astype(np.int32)

    def z_to_v(z: np.ndarray) -> np.ndarray:
        return ((1.0 - (z - float(z_min)) / (float(z_max) - float(z_min))) * (size_px - 1)).astype(np.int32)

    grid_color = (30, 30, 30)
    for gx in np.arange(np.ceil(x_min / 5) * 5, x_max + 1e-6, 5.0):
        u = int(x_to_u(np.array([gx], dtype=np.float32))[0])
        cv2.line(img, (u, 0), (u, size_px - 1), grid_color, 1)
    for gz in np.arange(np.ceil(z_min / 5) * 5, z_max + 1e-6, 5.0):
        v = int(z_to_v(np.array([gz], dtype=np.float32))[0])
        cv2.line(img, (0, v), (size_px - 1, v), grid_color, 1)

    # Ego marker at (0,0)
    u0 = int(x_to_u(np.array([0.0], dtype=np.float32))[0])
    v0 = int(z_to_v(np.array([0.0], dtype=np.float32))[0])
    cv2.circle(img, (u0, v0), 4, (255, 255, 255), -1)

    # Points / density
    if points_xyz.ndim == 2 and points_xyz.shape[1] == 3 and points_xyz.shape[0] > 0:
        x = points_xyz[:, 0].astype(np.float32, copy=False)
        z = points_xyz[:, 2].astype(np.float32, copy=False)
        ok = np.isfinite(x) & np.isfinite(z) & (x >= x_min) & (x <= x_max) & (z >= z_min) & (z <= z_max)
        x = x[ok]
        z = z[ok]
        if x.size > 0:
            u = x_to_u(x)
            v = z_to_v(z)

            mode = (render_mode or "density").strip().lower()
            if mode == "points":
                zn = (z - float(z_min)) / (float(z_max) - float(z_min) + 1e-9)
                zn = np.clip(zn, 0.0, 1.0)
                colors = cv2.applyColorMap((zn * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
                if colors.ndim == 3 and colors.shape[1] == 1:
                    colors = colors[:, 0, :]

                overlay = img.copy()
                for (ui, vi, ci) in zip(u, v, colors):
                    c0, c1, c2 = int(ci[0]), int(ci[1]), int(ci[2])
                    cv2.circle(overlay, (int(ui), int(vi)), int(point_radius), (c0, c1, c2), -1)
                img = cv2.addWeighted(overlay, float(point_alpha), img, 1.0 - float(point_alpha), 0)
            else:
                counts = np.zeros((size_px, size_px), dtype=np.float32)
                np.add.at(counts, (v, u), 1.0)
                if np.any(counts > 0):
                    d = np.log1p(counts)
                    dv = d[d > 0]
                    q = float(density_q)
                    q = min(0.9999, max(0.5, q))
                    scale = float(np.quantile(dv, q)) if dv.size else float(d.max())
                    if scale <= 0:
                        scale = float(d.max()) + 1e-6
                    norm = np.clip(d / (scale + 1e-9), 0.0, 1.0)
                    norm = np.power(norm, float(density_gamma))
                    gray = (norm * 255.0).astype(np.uint8)
                    color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
                    color[counts <= 0] = 0
                    img = cv2.addWeighted(color, float(point_alpha), img, 1.0 - float(point_alpha), 0)

    # Boxes (very coarse AABB in XZ using (x,z) center + (w,l) dims)
    def cls_color(name: str) -> tuple[int, int, int]:
        n = (name or "").lower()
        if n == "car":
            return (0, 200, 255)
        if n == "person":
            return (255, 200, 0)
        return (200, 200, 200)

    for b in boxes_3d or []:
        x = float(b.get("location_x", 0.0))
        z = float(b.get("location_z", 0.0))
        w = float(b.get("dim_w", 0.0))
        l = float(b.get("dim_l", 0.0))
        cls = str(b.get("cls", b.get("class", "")))

        x1 = x - 0.5 * w
        x2 = x + 0.5 * w
        z1 = z - 0.5 * l
        z2 = z + 0.5 * l
        if x2 < x_min or x1 > x_max or z2 < z_min or z1 > z_max:
            continue

        u1 = int(x_to_u(np.array([np.clip(x1, x_min, x_max)], dtype=np.float32))[0])
        u2 = int(x_to_u(np.array([np.clip(x2, x_min, x_max)], dtype=np.float32))[0])
        v1 = int(z_to_v(np.array([np.clip(z1, z_min, z_max)], dtype=np.float32))[0])
        v2 = int(z_to_v(np.array([np.clip(z2, z_min, z_max)], dtype=np.float32))[0])

        color = cls_color(cls)
        cv2.rectangle(img, (min(u1, u2), min(v1, v2)), (max(u1, u2), max(v1, v2)), color, 2)
        uc = int(x_to_u(np.array([np.clip(x, x_min, x_max)], dtype=np.float32))[0])
        vc = int(z_to_v(np.array([np.clip(z, z_min, z_max)], dtype=np.float32))[0])
        label = f"{cls} z={z:.1f}m" if cls else f"z={z:.1f}m"
        cv2.putText(img, label, (uc + 3, vc - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    return img


def backproject_depth_to_points_and_pixels(
    depth_m: np.ndarray,
    p_left: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    stride: int = 1,
    z_min: float = 0.0,
    z_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Like backproject_depth_to_points(), but also returns pixel coords (ys, xs).
    Returns: points_xyz (N,3), ys (N,), xs (N,)
    """
    if depth_m.ndim != 2:
        raise ValueError("depth_m must be (H,W)")
    if p_left.shape != (3, 4):
        raise ValueError("p_left must be 3x4")
    if stride <= 0:
        raise ValueError("stride must be > 0")

    fx = float(p_left[0, 0])
    fy = float(p_left[1, 1])
    cx = float(p_left[0, 2])
    cy = float(p_left[1, 2])
    if fx <= 0 or fy <= 0:
        raise ValueError("Invalid focal length in p_left")

    depth = depth_m.astype(np.float32, copy=False)
    valid = np.isfinite(depth) & (depth > float(z_min))
    if z_max is not None:
        valid &= (depth <= float(z_max))
    if mask is not None:
        if mask.shape != depth.shape:
            raise ValueError("mask must have same shape as depth_m")
        valid &= mask.astype(bool, copy=False)

    if stride > 1:
        sample = np.zeros_like(valid, dtype=bool)
        sample[::stride, ::stride] = True
        valid &= sample

    ys, xs = np.where(valid)
    if ys.size == 0:
        return np.zeros((0, 3), dtype=np.float32), ys.astype(np.int32), xs.astype(np.int32)

    Z = depth[ys, xs]
    X = (xs.astype(np.float32) - np.float32(cx)) * (Z / np.float32(fx))
    Y = (ys.astype(np.float32) - np.float32(cy)) * (Z / np.float32(fy))

    if y_min is not None:
        keep = Y >= float(y_min)
        X, Y, Z, ys, xs = X[keep], Y[keep], Z[keep], ys[keep], xs[keep]
    if y_max is not None:
        keep = Y <= float(y_max)
        X, Y, Z, ys, xs = X[keep], Y[keep], Z[keep], ys[keep], xs[keep]

    if Z.size == 0:
        return np.zeros((0, 3), dtype=np.float32), ys.astype(np.int32), xs.astype(np.int32)

    pts = np.stack([X, Y, Z], axis=1).astype(np.float32, copy=False)
    return pts, ys.astype(np.int32, copy=False), xs.astype(np.int32, copy=False)


def colored_point_cloud_from_depth(
    depth_m: np.ndarray,
    img_bgr: np.ndarray,
    p_left: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    stride: int = 4,
    z_min: float = 0.0,
    z_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a colored point cloud (camera coords) from a depth map + left image.
    Returns: points_xyz (N,3) float32, colors_rgb (N,3) uint8
    """
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("img_bgr must be (H,W,3)")
    if img_bgr.shape[:2] != depth_m.shape:
        raise ValueError("img_bgr and depth_m must have same H,W")

    pts, ys, xs = backproject_depth_to_points_and_pixels(
        depth_m,
        p_left,
        mask=mask,
        stride=stride,
        z_min=z_min,
        z_max=z_max,
        y_min=y_min,
        y_max=y_max,
    )
    if pts.shape[0] == 0:
        return pts, np.zeros((0, 3), dtype=np.uint8)

    colors_bgr = img_bgr[ys, xs].astype(np.uint8, copy=False)
    colors_rgb = colors_bgr[:, ::-1].copy()
    return pts, colors_rgb


def box_corners_kitti(
    *,
    location_x: float,
    location_y: float,
    location_z: float,
    dim_h: float,
    dim_w: float,
    dim_l: float,
    rotation_y: float = 0.0,
) -> np.ndarray:
    """
    KITTI camera coords: x right, y down, z forward.
    location is bottom-center of the box.
    Returns corners (8,3) in this order:
      0-3 bottom face (clockwise), 4-7 top face (clockwise)
    """
    h, w, l = float(dim_h), float(dim_w), float(dim_l)
    x, y, z = float(location_x), float(location_y), float(location_z)
    ry = float(rotation_y)

    # local corners around (0,0,0) with bottom at y=0 and top at y=-h
    x_c = np.array([ w/2,  w/2, -w/2, -w/2,  w/2,  w/2, -w/2, -w/2], dtype=np.float32)
    y_c = np.array([ 0.0,  0.0,  0.0,  0.0, -h,  -h,  -h,  -h], dtype=np.float32)
    z_c = np.array([ l/2, -l/2, -l/2,  l/2,  l/2, -l/2, -l/2,  l/2], dtype=np.float32)

    c, s = np.cos(ry), np.sin(ry)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    corners = np.stack([x_c, y_c, z_c], axis=0)  # (3,8)
    corners = (R @ corners).T  # (8,3)
    corners[:, 0] += x
    corners[:, 1] += y
    corners[:, 2] += z
    return corners


def write_obj_wireframe_boxes(path: str, boxes: list[dict]) -> None:
    """
    Write 3D boxes as OBJ with line elements (loadable in MeshLab/Blender).
    Expects each box dict to contain location_x/y/z and dim_h/w/l, optional rotation_y.
    """
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom
        (4, 5), (5, 6), (6, 7), (7, 4),  # top
        (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
    ]

    verts = []
    lines = []
    for b in boxes or []:
        corners = box_corners_kitti(
            location_x=float(b.get("location_x", 0.0)),
            location_y=float(b.get("location_y", 0.0)),
            location_z=float(b.get("location_z", 0.0)),
            dim_h=float(b.get("dim_h", 0.0)),
            dim_w=float(b.get("dim_w", 0.0)),
            dim_l=float(b.get("dim_l", 0.0)),
            rotation_y=float(b.get("rotation_y", 0.0) if np.isfinite(b.get("rotation_y", 0.0)) else 0.0),
        )
        base = len(verts) + 1  # OBJ is 1-based
        verts.extend(corners.tolist())
        for a, c in edges:
            lines.append((base + a, base + c))

    with open(path, "w") as f:
        f.write("# 3D boxes wireframe\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for a, b in lines:
            f.write(f"l {a} {b}\n")
# -------------------------
# STEP 4: YOLO detection helpers
# -------------------------
# def run_obstacle_detection(model, img_orig):
#     import time
#     start_time = time.time()

#     img = img_orig.copy()
#     results = model.predict(img)[0]
#     result = results[0]
#     boxes = result.boxes

#     boxesfiltered = []
#     for box in boxes:
#         objecttype = result.names[int(box.cls[0])]
#         if objecttype == 'person' or objecttype == 'car':
#             boxesfiltered.append(True)
#         else:
#             boxesfiltered.append(False)

#     _ = time.time() - start_time  # exec time (kept but not printed)

#     newlabels = []
#     for label in boxes.cls[boxesfiltered]:
#         newlabels.append(result.names[int(label)])

#     return img, boxes.xywhn[boxesfiltered], newlabels, boxes.conf[boxesfiltered]

def run_obstacle_detection(model, img_orig, conf=0.25, keep_classes=("person", "car")):
    """
    Returns:
      img (BGR copy),
      bboxes_xywhn: (N,4) normalized xywh
      classes: list[str]
      confs: (N,) float
    """
    img = img_orig.copy()
    res = model.predict(img, conf=conf, verbose=False)[0]

    if res.boxes is None or len(res.boxes) == 0:
        return img, np.zeros((0,4), np.float32), [], np.array([], np.float32)

    names = res.names
    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
    confs   = res.boxes.conf.cpu().numpy().astype(np.float32)
    xywhn   = res.boxes.xywhn.cpu().numpy().astype(np.float32)

    keep = np.array([names[c] in keep_classes for c in cls_ids], dtype=bool)
    classes = [names[c] for c in cls_ids[keep]]

    return img, xywhn[keep], classes, confs[keep]

def draw_predictions(pred_bboxes, pred_classes, pred_conf, img):
    rectangle_thickness = 1
    text_thickness = 1
    h, w, _ = img.shape

    for box, cls, conf in zip(pred_bboxes, pred_classes, pred_conf):
        x1 = int(box[0] * w - box[2] * w * 0.5) #center_x - width /2 
        y1 = int(box[1] * h - box[3] * h * 0.5) #center_y - height /2
        x2 = int(box[0] * w + box[2] * w * 0.5) #center_x - width /2 
        y2 = int(box[1] * h + box[3] * h * 0.5) #center_y - height /2

        objecttype = cls
        if objecttype == 'person' or objecttype == 'car':
            cv2.rectangle(img, (x1, y1), (x2, y2), (30, 40, 255), rectangle_thickness)

            try:
                confidence = float(conf)
            except Exception:
                # torch tensor case
                confidence = float(conf.cpu().numpy())

            cv2.putText(
                img,
                f"{objecttype} - {confidence:.2f}",
                (x1, y1 - 3),
                cv2.FONT_HERSHEY_PLAIN,
                1,
                (30, 40, 255),
                text_thickness,
                cv2.LINE_AA
            )
    return img


def find_distances(depth_map, pred_bboxes, img, method="center"):
    """
    method: center | closest | average | median
    pred_bboxes are xywh normalized
    """
    depth_list = []
    h, w, _ = img.shape

    for box in pred_bboxes:
        x1 = int(box[0] * w - box[2] * w * 0.5)
        y1 = int(box[1] * h - box[3] * h * 0.5)
        x2 = int(box[0] * w + box[2] * w * 0.5)
        y2 = int(box[1] * h + box[3] * h * 0.5)

        # clamp to image bounds
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))

        if x2 <= x1 or y2 <= y1:
            depth_list.append(float("nan"))
            continue

        obstacle_depth = depth_map[y1:y2, x1:x2]
        valid = obstacle_depth[np.isfinite(obstacle_depth)]
        valid = valid[valid > 0]

        if valid.size == 0:
            depth_list.append(float("nan"))
            continue

        if method == "closest":
            depth_list.append(float(np.min(valid)))
        elif method == "average":
            depth_list.append(float(np.mean(valid)))
        elif method == "median":
            depth_list.append(float(np.median(valid)))
        else:
            cx = int(box[0] * w)
            cy = int(box[1] * h)
            cx = max(0, min(w - 1, cx))
            cy = max(0, min(h - 1, cy))
            val = depth_map[cy, cx]
            depth_list.append(float(val) if np.isfinite(val) else float("nan"))

    return depth_list


def add_depth(depth_list, result, pred_bboxes):
    h, w, _ = result.shape
    res = result.copy()

    for i, distance in enumerate(depth_list):
        x1 = int(pred_bboxes[i][0] * w - pred_bboxes[i][2] * w / 2)
        y1 = int(pred_bboxes[i][1] * h - pred_bboxes[i][3] * h * 0.5)
        x2 = int(pred_bboxes[i][0] * w + pred_bboxes[i][2] * w * 0.5)
        y2 = int(pred_bboxes[i][1] * h + pred_bboxes[i][3] * h * 0.5)

        cv2.line(res, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.line(res, (x2, y1), (x1, y2), (0, 255, 0), 2)

        if np.isfinite(distance):
            cv2.putText(
                res,
                '{0:.2f} m'.format(distance),
                (x1, int(pred_bboxes[i][1] * h)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )
    return res

# -------------------------
# STEP 4b: YOLO segmentation helpers (NEW, keep BB helpers)
# -------------------------
def _postprocess_instance_mask(
    mask: np.ndarray,
    *,
    morph_ksize: int = 0,
    morph_iters: int = 1,
) -> np.ndarray:
    """
    Lightweight mask cleanup to reduce speckles/holes.
    Returns a boolean mask with the same shape.
    """
    m = mask.astype(bool, copy=False)
    if morph_ksize <= 0:
        return m

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_ksize, morph_ksize))
    m_u8 = m.astype(np.uint8) * 255
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, kernel, iterations=int(morph_iters))
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, kernel, iterations=int(morph_iters))
    return (m_u8 > 0)


def run_obstacle_segmentation(
    model,
    img_orig,
    conf: float = 0.20,
    *,
    iou: float | None = None,
    imgsz: int | None = None,
    retina_masks: bool = False,
    mask_threshold: float = 0.50,
    keep_classes=("person", "car"),
    postprocess: dict | None = None,
):
    """
    Runs a YOLO-seg model and returns:
      - img (copy)
      - pred_bboxes_xywhn: (N,4) normalized xywh
      - pred_classes: list[str]
      - pred_conf: (N,) float
      - masks: (N,H,W) bool masks aligned to the original image
    """
    img = img_orig.copy()
    kwargs = {"conf": float(conf), "verbose": False}
    if iou is not None:
        kwargs["iou"] = float(iou)
    if imgsz is not None:
        kwargs["imgsz"] = int(imgsz)
    if retina_masks:
        kwargs["retina_masks"] = True

    res = model.predict(img, **kwargs)[0]

    # No detections / no masks
    if (res.boxes is None) or (len(res.boxes) == 0) or (res.masks is None):
        H, W = img.shape[:2]
        return img, np.zeros((0, 4), dtype=np.float32), [], np.array([], dtype=np.float32), np.zeros((0, H, W), dtype=bool)

    names = res.names
    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
    confs = res.boxes.conf.cpu().numpy().astype(np.float32)

    # normalized xywh (so you can reuse draw_predictions/add_depth if you want)
    xywhn = res.boxes.xywhn.cpu().numpy().astype(np.float32)

    # masks are usually (N,H,W) already in ultralytics; if not, resize to image
    masks_data = res.masks.data.cpu().numpy().astype(np.float32)  # (N, mh, mw)
    H, W = img.shape[:2]
    masks = []
    for i in range(masks_data.shape[0]):
        mi = masks_data[i]
        if mi.shape[0] != H or mi.shape[1] != W:
            mi = cv2.resize(mi, (W, H), interpolation=cv2.INTER_NEAREST)
        masks.append(mi > float(mask_threshold))
    masks = np.stack(masks, axis=0)  # (N,H,W)

    # filter by class name
    keep = np.array([names[int(cid)] in keep_classes for cid in cls_ids], dtype=bool)
    pred_classes = [names[int(cid)] for cid in cls_ids[keep]]

    xywhn = xywhn[keep]
    confs = confs[keep]
    masks = masks[keep]

    # Optional postprocess / filtering (keeps arrays aligned)
    pp = postprocess or {}
    morph_ksize = int(pp.get("morph_ksize", 0) or 0)
    morph_iters = int(pp.get("morph_iters", 1) or 1)
    min_area = int(pp.get("min_area", 0) or 0)

    if masks.shape[0] == 0:
        return img, np.zeros((0, 4), dtype=np.float32), [], np.array([], dtype=np.float32), np.zeros((0, H, W), dtype=bool)

    out_masks = []
    out_xywhn = []
    out_confs = []
    out_classes = []
    for i in range(masks.shape[0]):
        m = _postprocess_instance_mask(masks[i], morph_ksize=morph_ksize, morph_iters=morph_iters)
        if min_area > 0 and int(m.sum()) < min_area:
            continue
        out_masks.append(m)
        out_xywhn.append(xywhn[i])
        out_confs.append(confs[i])
        out_classes.append(pred_classes[i])

    if len(out_masks) == 0:
        return img, np.zeros((0, 4), dtype=np.float32), [], np.array([], dtype=np.float32), np.zeros((0, H, W), dtype=bool)

    return (
        img,
        np.stack(out_xywhn, axis=0).astype(np.float32, copy=False),
        out_classes,
        np.asarray(out_confs, dtype=np.float32),
        np.stack(out_masks, axis=0),
    )

def overlay_instance_masks(img_bgr, masks, alpha=0.45):
    """
    Overlay boolean instance masks on an image.
    masks: (N,H,W) bool
    Returns a new BGR image with colored mask overlays.
    """
    out = img_bgr.copy()
    H, W = out.shape[:2]
    if masks is None or masks.size == 0:
        return out

    rng = np.random.default_rng(0)  # deterministic colors
    for i in range(masks.shape[0]):
        m = masks[i].astype(bool)
        if m.shape != (H, W):
            # safety: resize if needed
            m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)

        color = rng.integers(0, 256, size=3, dtype=np.uint8)  # BGR
        overlay = np.zeros_like(out, dtype=np.uint8)
        overlay[m] = color

        out = cv2.addWeighted(out, 1.0, overlay, alpha, 0)

    return out

def draw_mask_contours(img_bgr, masks, thickness=2):
    out = img_bgr.copy()
    if masks is None or masks.size == 0:
        return out
    for i in range(masks.shape[0]):
        m = masks[i].astype(np.uint8) * 255
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 255, 255), thickness)
    return out

def bottom_mask(mask, keep_ratio=0.3):
    """
    Keeps only the bottom part of a mask (useful for cars: reduces background leakage).
    keep_ratio=0.3 keeps the bottom 30% of mask pixels by y-coordinate.
    """
    ys, xs = np.where(mask)
    if ys.size == 0:
        return mask
    y0 = int(np.quantile(ys, 1.0 - keep_ratio))
    bm = mask.copy()
    bm[:y0, :] = False
    return bm


def _parse_percentile_method(method: str) -> float | None:
    m = (method or "").strip().lower()
    if len(m) >= 2 and m[0] == "p" and m[1:].isdigit():
        p = float(int(m[1:]))
        if 0.0 <= p <= 100.0:
            return p
    return None


def _erode_mask(mask: np.ndarray, *, ksize: int = 0, iters: int = 1) -> np.ndarray:
    if ksize <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    m_u8 = mask.astype(np.uint8) * 255
    m_u8 = cv2.erode(m_u8, kernel, iterations=int(iters))
    return (m_u8 > 0)


def find_distances_from_masks(
    depth_map,
    masks,
    method="median",
    min_valid=50,
    use_bottom_ratio=None,
    *,
    erode_ksize: int = 0,
    erode_iters: int = 1,
    depth_min: float = 0.0,
    depth_max: float | None = None,
):
    """
    Compute one distance per instance mask from the depth map.
    method: center | closest | average | median | pXX (e.g., p10 for 10th percentile)
    """
    depth_list = []

    for i in range(masks.shape[0]):
        m0 = masks[i]
        m = m0

        if use_bottom_ratio is not None:
            m = bottom_mask(m, keep_ratio=use_bottom_ratio)

        if erode_ksize:
            m_eroded = _erode_mask(m, ksize=int(erode_ksize), iters=int(erode_iters))
            # If erosion wipes out too much (common for small/distant objects), fall back.
            if int(m_eroded.sum()) > 0:
                m = m_eroded

        vals = depth_map[m]
        vals = vals[np.isfinite(vals) & (vals > float(depth_min))]
        if depth_max is not None:
            vals = vals[vals <= float(depth_max)]

        if vals.size < min_valid and erode_ksize:
            # Try again without erosion before giving up.
            m_retry = m0
            if use_bottom_ratio is not None:
                m_retry = bottom_mask(m_retry, keep_ratio=use_bottom_ratio)
            vals = depth_map[m_retry]
            vals = vals[np.isfinite(vals) & (vals > float(depth_min))]
            if depth_max is not None:
                vals = vals[vals <= float(depth_max)]

        if vals.size < min_valid:
            depth_list.append(float("nan"))
            continue

        p = _parse_percentile_method(method)
        if p is not None:
            depth_list.append(float(np.percentile(vals, p)))
            continue

        if method == "closest":
            depth_list.append(float(vals.min()))
        elif method == "average":
            depth_list.append(float(vals.mean()))
        elif method == "center":
            ys, xs = np.where(m)
            cy, cx = int(np.mean(ys)), int(np.mean(xs))
            v = depth_map[cy, cx]
            if np.isfinite(v) and v > 0:
                depth_list.append(float(v))
            else:
                depth_list.append(float(np.median(vals)))
        else:  # median
            depth_list.append(float(np.median(vals)))

    return depth_list
# -------------------------
# Labels display (GT)
# -------------------------
def ground_truth_display(img_label, labels_path):
    with open(labels_path, 'r') as f:
        fin = f.readlines()
        for line in fin:
            if line.split(" ")[0] != "DontCare":
                x1_value = int(float(line.split(" ")[4]))
                y1_value = int(float(line.split(" ")[5]))
                x2_value = int(float(line.split(" ")[6]))
                y2_value = int(float(line.split(" ")[7]))
                distance = float(line.split(" ")[13])

                cv2.line(img_label, (x1_value, y1_value), (x2_value, y2_value), (0, 205, 0), 2)
                cv2.line(img_label, (x1_value, y2_value), (x2_value, y1_value), (0, 205, 0), 2)
                cv2.rectangle(img_label, (x1_value, y1_value), (x2_value, y2_value), (0, 205, 0), 5)
                cv2.putText(
                    img_label,
                    str(distance),
                    (int(x1_value), int((y1_value + y2_value) / 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )
    return img_label

def put_frame_label(img, text, bar_height=40, font_scale=1.0, thickness=1):
    """
    Draws a solid bar at the top and puts a label text on it.
    Keeps the image size the same (draws on the top pixels).
    """
    out = img.copy()
    h, w = out.shape[:2]

    bar_height = min(bar_height, h)
    # dark bar
    out[0:bar_height, :] = (0, 0, 0)

    # text position
    y = int(bar_height * 0.75)
    x = 10

    cv2.putText(
        out, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale, (255, 255, 255),
        thickness, cv2.LINE_AA
    )
    return out

# -------------------------
# Helper to benchmark
# -------------------------
def _xywhn_to_xyxy_pixels(box_xywhn, w, h):
    cx, cy, bw, bh = box_xywhn
    x1 = int((cx - bw * 0.5) * w)
    y1 = int((cy - bh * 0.5) * h)
    x2 = int((cx + bw * 0.5) * w)
    y2 = int((cy + bh * 0.5) * h)
    x1 = max(0, min(w - 1, x1)); x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1)); y2 = max(0, min(h - 1, y2))
    return np.array([x1, y1, x2, y2], dtype=np.float32)

def _iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1); inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2); inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return inter / union

def read_kitti_labels_xyxy_distance(labels_path, keep_classes=("Car", "Person")):
    """
    Returns list of dicts: {"cls": "Car", "bbox": [x1,y1,x2,y2], "dist": z}
    In KITTI label_2 format, index 13 is location z (forward distance in meters).
    """
    gts = []
    with open(labels_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls = parts[0]
            if cls == "DontCare" or cls not in keep_classes:
                continue
            x1 = float(parts[4]); y1 = float(parts[5]); x2 = float(parts[6]); y2 = float(parts[7])
            dist = float(parts[13])  # z in camera coords (meters)
            gts.append({"cls": cls, "bbox": np.array([x1, y1, x2, y2], dtype=np.float32), "dist": dist})
    return gts

def match_and_mae(pred_bboxes_xywhn, pred_classes, pred_distances, img_shape, gt_list,
                  iou_thresh=0.3, class_map=None):
    """
    Greedy matching by max IoU per prediction (one GT per prediction).
    pred_classes are strings like 'car'/'person'. GT are 'Car'/'Person'.
    class_map maps pred->gt label names.
    Returns: mae, matched_count
    """
    h, w, _ = img_shape

    if class_map is None:
        class_map = {"car": "Car", "person": "Person"}

    # Pre-convert preds to xyxy
    preds = []
    for box, cls, dist in zip(pred_bboxes_xywhn, pred_classes, pred_distances):
        if not np.isfinite(dist):
            continue
        gt_cls = class_map.get(cls, None)
        if gt_cls is None:
            continue
        bbox_xyxy = _xywhn_to_xyxy_pixels(box, w, h)
        preds.append({"cls": gt_cls, "bbox": bbox_xyxy, "dist": float(dist)})

    if len(preds) == 0 or len(gt_list) == 0:
        return float("nan"), 0

    used_gt = set()
    errors = []

    for p in preds:
        best_iou = 0.0
        best_j = None
        for j, g in enumerate(gt_list):
            if j in used_gt:
                continue
            if g["cls"] != p["cls"]:
                continue
            iou = _iou_xyxy(p["bbox"], g["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_j = j

        if best_j is not None and best_iou >= iou_thresh:
            used_gt.add(best_j)
            gt_dist = gt_list[best_j]["dist"]
            errors.append(abs(p["dist"] - gt_dist))

    if len(errors) == 0:
        return float("nan"), 0

    return float(np.mean(errors)), len(errors)
# -------------------------
# Point cloud (PLY)
# -------------------------
def write_ply(fn, verts, colors):
    ply_header = '''ply
format ascii 1.0
element vertex %(vert_num)d
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
'''
    out_colors = colors.copy()
    verts = verts.reshape(-1, 3)
    verts = np.hstack([verts, out_colors])
    with open(fn, 'wb') as f:
        f.write((ply_header % dict(vert_num=len(verts))).encode('utf-8'))
        np.savetxt(f, verts, fmt='%f %f %f %d %d %d ')
