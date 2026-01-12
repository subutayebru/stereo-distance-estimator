from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import cv2


@dataclass(frozen=True)
class CreStereoConfig:
    model_path: str
    input_w: int = 0
    input_h: int = 0
    provider: str = "CPUExecutionProvider"


class CreStereoONNX:
    """
    Minimal ONNXRuntime wrapper for CREStereo-style stereo models.

    Notes:
    - Most CREStereo ONNX models output disparity in pixels at the network input resolution.
      When we resize disparity back to the original image size, we scale disparity by (W_orig / W_in).
    - Some models may differ in I/O naming/shapes; we try to handle 1-input (concat) and 2-input variants.
    """

    def __init__(self, cfg: CreStereoConfig):
        model_path = str(Path(cfg.model_path).expanduser())
        if not Path(model_path).exists():
            raise FileNotFoundError(f"CREStereo model not found: {model_path}")

        try:
            import onnxruntime as ort  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "onnxruntime is required for --stereo_method crestereo. "
                "Install it in your environment (e.g. pip install onnxruntime)."
            ) from e

        self.cfg = cfg
        self.sess = ort.InferenceSession(model_path, providers=[cfg.provider])

        inputs = self.sess.get_inputs()
        self.input_names = [i.name for i in inputs]
        self.num_inputs = len(inputs)

        # Try to infer fixed input size from the first input shape if present.
        in_shape = inputs[0].shape  # e.g. [1, 6, H, W] or [1, 3, H, W]
        inferred_h = int(in_shape[2]) if len(in_shape) >= 4 and isinstance(in_shape[2], int) else 0
        inferred_w = int(in_shape[3]) if len(in_shape) >= 4 and isinstance(in_shape[3], int) else 0

        self.input_w = int(cfg.input_w) if cfg.input_w > 0 else inferred_w
        self.input_h = int(cfg.input_h) if cfg.input_h > 0 else inferred_h

        if self.input_w <= 0 or self.input_h <= 0:
            raise ValueError(
                "Could not infer CREStereo input size from the ONNX model. "
                "Pass --crestereo_input_w/--crestereo_input_h."
            )

    def _prep(self, img_bgr: np.ndarray) -> np.ndarray:
        img = img_bgr
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Expected BGR image (H,W,3)")

        resized = cv2.resize(img, (self.input_w, self.input_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        x = rgb.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None, ...]  # (1,3,H,W)
        return x

    def compute_disparity(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
        """
        Returns disparity in pixels at the original (left/right) resolution, float32 (H,W).
        """
        def _coerce_to_hw(arr: np.ndarray) -> np.ndarray | None:
            a = np.squeeze(arr)
            if a.ndim == 2:
                return a
            if a.ndim == 3:
                # CHW or HWC
                if a.shape[0] in (1, 2, 3) and a.shape[1] > 4 and a.shape[2] > 4:
                    return a[0]
                if a.shape[2] in (1, 2, 3) and a.shape[0] > 4 and a.shape[1] > 4:
                    return a[..., 0]
                return None
            if a.ndim == 4:
                # NCHW or NHWC
                if a.shape[0] == 1:
                    return _coerce_to_hw(a[0])
                if a.shape[1] in (1, 2, 3) and a.shape[2] > 4 and a.shape[3] > 4:
                    return a[0, 0]
                if a.shape[-1] in (1, 2, 3) and a.shape[1] > 4 and a.shape[2] > 4:
                    return a[0, ..., 0]
                return None
            return None

        h0, w0 = left_bgr.shape[:2]
        if right_bgr.shape[:2] != (h0, w0):
            raise ValueError("Left/right must have same shape")

        xl = self._prep(left_bgr)
        xr = self._prep(right_bgr)

        if self.num_inputs == 1:
            x = np.concatenate([xl, xr], axis=1)  # (1,6,H,W)
            feed = {self.input_names[0]: x}
        elif self.num_inputs >= 2:
            feed = {self.input_names[0]: xl, self.input_names[1]: xr}
        else:  # pragma: no cover
            raise RuntimeError("Unexpected ONNX input configuration")

        outs = self.sess.run(None, feed)
        if not outs:
            raise RuntimeError("ONNX model returned no outputs")

        candidates = []
        shapes = []
        for out in outs:
            arr = np.asarray(out)
            shapes.append(arr.shape)
            disp = _coerce_to_hw(arr)
            if disp is None:
                continue
            if disp.ndim == 2:
                candidates.append(disp)

        if not candidates:
            raise RuntimeError(f"Unexpected disparity output shapes: {shapes}")

        disp = max(candidates, key=lambda d: int(d.shape[0]) * int(d.shape[1]))

        disp = disp.astype(np.float32, copy=False)

        # Resize back to original resolution and scale disparity accordingly.
        disp_up = cv2.resize(disp, (w0, h0), interpolation=cv2.INTER_LINEAR)
        disp_up *= float(w0) / float(self.input_w)
        return disp_up.astype(np.float32, copy=False)
