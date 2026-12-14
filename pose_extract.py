"""
Local OpenPose stick-figure skeleton extractor using YOLOv8n-Pose ONNX + onnxruntime.

Outputs ONLY a colored 18-keypoint OpenPose skeleton on a pure black canvas
(zero facial/pixel identity transferred — purely pose geometry for ControlNet OpenPose).
"""
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps

BASE_DIR = Path(__file__).parent
POSE_ONNX = BASE_DIR / "models" / "controlnet" / "onnx" / "model.onnx"

_session = None

# Standard OpenPose BODY_18 limb pairs (1-indexed -> 0-indexed) and official RGB colors
# OpenPose 18 order:
# 0:Nose, 1:Neck, 2:RShoulder, 3:RElbow, 4:RWrist, 5:LShoulder, 6:LElbow, 7:LWrist,
# 8:RHip, 9:RKnee, 10:RAnkle, 11:LHip, 12:LKnee, 13:LAnkle, 14:REye, 15:LEye, 16:REar, 17:LEar
_LIMBS = [
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
]
_COLORS = [
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0),
    (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85),
    (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
    (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255),
    (255, 0, 170), (255, 0, 85),
]

# COCO-17 -> OpenPose-18 mapping (index 1 is synthesized Neck = midpoint of COCO 5 & 6)
_COCO_TO_OP = {
    0: 0,    # Nose
    6: 2,    # RShoulder
    8: 3,    # RElbow
    10: 4,   # RWrist
    5: 5,    # LShoulder
    7: 6,    # LElbow
    9: 7,    # LWrist
    12: 8,   # RHip
    14: 9,   # RKnee
    16: 10,  # RAnkle
    11: 11,  # LHip
    13: 12,  # LKnee
    15: 13,  # LAnkle
    2: 14,   # REye
    1: 15,   # LEye
    4: 16,   # REar
    3: 17,   # LEar
}


def available() -> bool:
    return POSE_ONNX.exists()


def _get_session():
    global _session
    if _session is None:
        import onnxruntime as ort
        _session = ort.InferenceSession(str(POSE_ONNX), providers=["CPUExecutionProvider"])
    return _session


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep


def extract_openpose_skeleton(image_path: str, out_path: str,
                              max_side: int = 896, align: int = 64,
                              conf_thresh: float = 0.30, kpt_thresh: float = 0.25) -> tuple[Path, int, tuple[int, int]]:
    """
    Detect human pose(s) in `image_path` and draw a standard OpenPose BODY_18 skeleton
    on a pure black canvas saved to `out_path`.
    Returns (Path(out_path), person_count, (out_w, out_h)).
    """
    if not available():
        raise FileNotFoundError(f"Pose extractor model missing at {POSE_ONNX}")

    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    orig_w, orig_h = img.size

    # Target output size divisible by `align` preserving aspect ratio
    out_scale = max_side / max(orig_w, orig_h)
    out_w = max(align, int(round(orig_w * out_scale / align)) * align)
    out_h = max(align, int(round(orig_h * out_scale / align)) * align)

    # Letterbox to 640x640 for YOLOv8n-pose
    inp_size = 640
    scale = min(inp_size / orig_w, inp_size / orig_h)
    nw, nh = int(round(orig_w * scale)), int(round(orig_h * scale))
    pad_x = (inp_size - nw) // 2
    pad_y = (inp_size - nh) // 2

    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    letter = Image.new("RGB", (inp_size, inp_size), (114, 114, 114))
    letter.paste(resized, (pad_x, pad_y))

    arr = np.asarray(letter, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, 640, 640)

    sess = _get_session()
    inp_name = sess.get_inputs()[0].name
    preds = sess.run(None, {inp_name: tensor})[0]  # (1, 56, 8400)
    preds = np.squeeze(preds, axis=0)
    if preds.shape[0] == 56:
        preds = preds.T  # (8400, 56)

    scores = preds[:, 4]
    mask = scores > conf_thresh
    preds = preds[mask]
    scores = scores[mask]

    canvas = Image.new("RGB", (out_w, out_h), (0, 0, 0))
    if len(preds) == 0:
        canvas.save(out_path, format="PNG")
        return Path(out_path), 0, (out_w, out_h)

    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    keep = _nms(boxes, scores, iou_thresh=0.45)[:6]

    draw = ImageDraw.Draw(canvas)
    sx = out_w / orig_w
    sy = out_h / orig_h
    stick_w = max(4, int(round(min(out_w, out_h) / 140)))
    joint_r = max(4, int(round(min(out_w, out_h) / 120)))

    for idx in keep:
        kpts_raw = preds[idx, 5:].reshape(17, 3)
        op_pts: dict[int, tuple[float, float]] = {}
        for coco_i, op_i in _COCO_TO_OP.items():
            kx, ky, kc = float(kpts_raw[coco_i, 0]), float(kpts_raw[coco_i, 1]), float(kpts_raw[coco_i, 2])
            if kc >= kpt_thresh:
                ox = ((kx - pad_x) / scale) * sx
                oy = ((ky - pad_y) / scale) * sy
                op_pts[op_i] = (ox, oy)
        # Synthesize Neck (1) from LShoulder (5) and RShoulder (2)
        if 2 in op_pts and 5 in op_pts:
            op_pts[1] = ((op_pts[2][0] + op_pts[5][0]) / 2.0, (op_pts[2][1] + op_pts[5][1]) / 2.0)

        # Draw limbs
        for limb_i, (a, b) in enumerate(_LIMBS):
            if a in op_pts and b in op_pts:
                x1, y1 = op_pts[a]
                x2, y2 = op_pts[b]
                if math.hypot(x2 - x1, y2 - y1) > 1.0:
                    col = _COLORS[limb_i % len(_COLORS)]
                    draw.line([(x1, y1), (x2, y2)], fill=col, width=stick_w)

        # Draw joints
        for op_i, (jx, jy) in op_pts.items():
            col = _COLORS[op_i % len(_COLORS)]
            draw.ellipse([jx - joint_r, jy - joint_r, jx + joint_r, jy + joint_r], fill=col)

    canvas.save(out_path, format="PNG")
    return Path(out_path), len(keep), (out_w, out_h)
