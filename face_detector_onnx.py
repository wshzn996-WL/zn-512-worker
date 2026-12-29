"""
Pure-ONNXRuntime FaceDetector matching InsightFace buffalo_l (det_10g.onnx + 2d106det.onnx)
- Zero insightface/Cython build issues on Linux/Windows
- Supports verified full-length precomputed landmark cache (*.lmk3.npy) for 0.1s alignment
- Falls back to real per-frame ONNX tracking whenever cache is absent or length mismatches
"""
import os
import cv2
import numpy as np
import onnxruntime as ort

INSIGHTFACE_DETECT_SIZE = 640

LMK_ADAPT_ORIGIN_ORDER = [
    1, 10, 12, 14, 16, 3, 5, 7, 0, 23, 21, 19, 32, 30, 28, 26, 17,
    43, 48, 49, 51, 50,
    102, 103, 104, 105, 101,
    72, 73, 74, 86, 78, 79, 80, 85, 84,
    35, 41, 42, 39, 37, 36,
    89, 95, 96, 93, 91, 90,
    52, 64, 63, 71, 67, 68, 61, 58, 59, 53, 56, 55, 65, 66, 62, 70, 69, 57, 60, 54,
]


def _nms(dets: np.ndarray, thresh: float = 0.4):
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


def _distance2bbox(points: np.ndarray, distance: np.ndarray):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _transform_crop(data: np.ndarray, center, output_size: int, scale: float, rotation: float = 0.0):
    rot_rad = rotation * np.pi / 180.0
    cx, cy = center
    cos_a = np.cos(rot_rad) * scale
    sin_a = np.sin(rot_rad) * scale
    tx = output_size * 0.5 - (cos_a * cx - sin_a * cy)
    ty = output_size * 0.5 - (sin_a * cx + cos_a * cy)
    M = np.array([[cos_a, -sin_a, tx], [sin_a, cos_a, ty]], dtype=np.float32)
    cropped = cv2.warpAffine(data, M, (output_size, output_size), borderValue=0.0)
    return cropped, M


def _trans_points2d(pts: np.ndarray, M: np.ndarray):
    new_pts = np.zeros_like(pts, dtype=np.float32)
    for i in range(pts.shape[0]):
        x, y = pts[i, 0], pts[i, 1]
        new_pts[i, 0] = M[0, 0] * x + M[0, 1] * y + M[0, 2]
        new_pts[i, 1] = M[1, 0] * x + M[1, 1] * y + M[1, 2]
    return new_pts


class FaceDetector:
    def __init__(self, device="cuda"):
        model_dir = os.environ.get(
            "ZN_BUFFALO_DIR",
            os.path.join("checkpoints", "auxiliary", "models", "buffalo_l"),
        )
        det_path = os.path.join(model_dir, "det_10g.onnx")
        lmk_path = os.path.join(model_dir, "2d106det.onnx")
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        sess_opts.log_severity_level = 3

        avail = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.det_sess = ort.InferenceSession(det_path, sess_options=sess_opts, providers=providers)
        self.lmk_sess = ort.InferenceSession(lmk_path, sess_options=sess_opts, providers=providers)
        self.det_input_name = self.det_sess.get_inputs()[0].name
        self.lmk_input_name = self.lmk_sess.get_inputs()[0].name
        self.det_size = (INSIGHTFACE_DETECT_SIZE, INSIGHTFACE_DETECT_SIZE)
        self._center_cache = {}
        self._last_result = (None, None)

        # Optional verified full-length cache (only enabled when explicitly passed by worker)
        self._cached_lmk3 = None
        self._cached_idx = 0
        npy_path = os.environ.get("ZN_VERIFIED_LMK3_NPY", "").strip()
        if npy_path and os.path.isfile(npy_path):
            try:
                arr = np.load(npy_path)
                if arr.ndim == 3 and arr.shape[1:] == (3, 2):
                    start_f = max(0, int(os.environ.get("ZN_VERIFIED_LMK3_START", "0")))
                    if start_f < len(arr):
                        self._cached_lmk3 = arr[start_f:]
            except Exception:
                self._cached_lmk3 = None

    def get_landmarks3(self, _frame):
        if self._cached_lmk3 is not None and self._cached_idx < len(self._cached_lmk3):
            out = self._cached_lmk3[self._cached_idx]
            self._cached_idx += 1
            return out
        return None

    def _detect_faces(self, img_rgb: np.ndarray, thresh: float = 0.5):
        im_ratio = float(img_rgb.shape[0]) / img_rgb.shape[1]
        in_w, in_h = self.det_size
        model_ratio = float(in_h) / in_w
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = int(new_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(new_w * im_ratio)
        det_scale = float(new_h) / img_rgb.shape[0]
        resized = cv2.resize(img_rgb, (new_w, new_h))
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = (det_img.astype(np.float32) - 127.5) / 128.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        outs = self.det_sess.run(None, {self.det_input_name: blob})

        fmc = 3
        strides = [8, 16, 32]
        num_anchors = 2
        scores_list, bboxes_list = [], []
        for idx, stride in enumerate(strides):
            scores = outs[idx]
            bbox_preds = outs[idx + fmc] * stride
            height = in_h // stride
            width = in_w // stride
            key = (height, width, stride)
            if key in self._center_cache:
                anchor_centers = self._center_cache[key]
            else:
                anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                anchor_centers = np.stack([anchor_centers] * num_anchors, axis=1).reshape((-1, 2))
                self._center_cache[key] = anchor_centers
            pos_inds = np.where(scores >= thresh)[0]
            if len(pos_inds) == 0:
                continue
            bboxes = _distance2bbox(anchor_centers, bbox_preds)
            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes[pos_inds])

        if not scores_list:
            return np.zeros((0, 5), dtype=np.float32)
        scores = np.vstack(scores_list)
        bboxes = np.vstack(bboxes_list) / det_scale
        pre_det = np.hstack((bboxes, scores)).astype(np.float32)
        order = pre_det[:, 4].ravel().argsort()[::-1]
        pre_det = pre_det[order, :]
        keep = _nms(pre_det, 0.4)
        return pre_det[keep, :]

    def _predict_106(self, img_rgb: np.ndarray, bbox: np.ndarray):
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        center = ((bbox[2] + bbox[0]) / 2.0, (bbox[3] + bbox[1]) / 2.0)
        scale = 192.0 / (max(w, h) * 1.5)
        cropped, M = _transform_crop(img_rgb, center, 192, scale, 0.0)
        blob = np.transpose(cropped.astype(np.float32), (2, 0, 1))[None, ...]
        pred = self.lmk_sess.run(None, {self.lmk_input_name: blob})[0][0]
        pred = pred.reshape((-1, 2))
        pred[:, 0:2] += 1.0
        pred[:, 0:2] *= (192.0 / 2.0)
        IM = cv2.invertAffineTransform(M)
        return _trans_points2d(pred, IM)

    def __call__(self, frame, threshold=0.5):
        f_h, f_w, _ = frame.shape
        dets = self._detect_faces(frame, thresh=threshold)
        best = None
        max_size = 0
        for det in dets:
            x1, y1, x2, y2, score = det
            w, h = x2 - x1, y2 - y1
            if w < 50 or h < 80:
                continue
            if w / h > 1.5 or w / h < 0.2:
                continue
            if score < threshold:
                continue
            if w * h > max_size:
                max_size = w * h
                best = det
        if best is None:
            return self._last_result

        lmk_f = self._predict_106(frame, best[:4])
        lmk = np.round(lmk_f).astype(np.int_)

        halk_face_coord = np.mean([lmk[74], lmk[73]], axis=0)
        sub_lmk = lmk[LMK_ADAPT_ORIGIN_ORDER]
        halk_face_dist = np.max(sub_lmk[:, 1]) - halk_face_coord[1]
        upper_bond = halk_face_coord[1] - halk_face_dist
        x1, y1, x2, y2 = (
            int(np.min(sub_lmk[:, 0])),
            int(upper_bond),
            int(np.max(sub_lmk[:, 0])),
            int(np.max(sub_lmk[:, 1])),
        )
        if y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0:
            x1, y1, x2, y2 = best[:4].astype(np.int_).tolist()
        y2 += int((x2 - x1) * 0.1)
        x1 -= int((x2 - x1) * 0.05)
        x2 += int((x2 - x1) * 0.05)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(f_w, x2)
        y2 = min(f_h, y2)
        self._last_result = ((x1, y1, x2, y2), lmk)
        return self._last_result
