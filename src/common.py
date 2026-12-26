"""Shared utilities: VisDrone loading, class mapping, YOLO split forward, mAP@0.5."""
import os as _os
BASE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import os, glob, numpy as np, cv2, torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import nms as _nms_mod
try:
    from ultralytics.utils.nms import non_max_suppression
except Exception:  # older layout
    from ultralytics.utils.ops import non_max_suppression
from ultralytics.utils.ops import scale_boxes

ROOT = _os.path.join(BASE, "data", "VisDrone2019-DET-val")
# VisDrone category -> COCO class id (detector output space)
VD2COCO = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2, 6: 7, 9: 5, 10: 3}
CLASSES = [0, 1, 2, 3, 5, 7]          # person, bicycle, car, motorcycle, bus, truck
CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
IMGSZ = 960
torch.set_num_threads(2)


def image_list(step=4):
    files = sorted(glob.glob(f"{ROOT}/images/*.jpg"))
    return files[::step]


def load_gt(img_path):
    stem = os.path.splitext(os.path.basename(img_path))[0]
    boxes, cls = [], []
    with open(f"{ROOT}/annotations/{stem}.txt") as f:
        for line in f:
            v = [int(t) for t in line.strip().strip(",").split(",")[:8]]
            x, y, w, h, score, cat = v[:6]
            if cat in VD2COCO and w > 0 and h > 0:
                boxes.append([x, y, x + w, y + h]); cls.append(VD2COCO[cat])
    return np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(cls, dtype=np.int64)


class Detector:
    def __init__(self, weights):
        self.model = YOLO(weights).model.eval().float()
        self.lb = LetterBox(new_shape=(IMGSZ, IMGSZ), auto=True, stride=32)

    def preprocess(self, bgr):
        im = self.lb(image=bgr)
        t = torch.from_numpy(im[..., ::-1].transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255.0
        return t

    @torch.no_grad()
    def forward(self, t, split_at=None, transform=None, stop_at=None):
        """Run layer by layer. If split_at is set, `transform` is applied to that layer's
        output (simulating encode -> channel -> decode of the transmitted tensor)."""
        y, x = [], t
        for m in self.model.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if split_at is not None and m.i == split_at:
                x = transform(x)
            if stop_at is not None and m.i == stop_at:
                return x
            y.append(x if m.i in self.model.save else None)
        return x

    def postprocess(self, out, t, orig_shape, conf=0.001):
        pred = out[0] if isinstance(out, (list, tuple)) else out
        det = non_max_suppression(pred, conf_thres=conf, iou_thres=0.7, classes=CLASSES, max_det=300)[0]
        if len(det):
            det[:, :4] = scale_boxes(t.shape[2:], det[:, :4], orig_shape)
        d = det.cpu().numpy()
        return {"boxes": d[:, :4].astype(np.float32), "conf": d[:, 4].astype(np.float32), "cls": d[:, 5].astype(np.int64)}

    def detect(self, bgr, orig_shape=None, conf=0.001, **kw):
        t = self.preprocess(bgr)
        out = self.forward(t, **kw)
        return self.postprocess(out, t, orig_shape or bgr.shape[:2], conf)


def iou(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def eval_map(dets, gts, thr=0.5, per_class=False):
    """VOC all-point AP at IoU 0.5. dets/gts: lists (per image). An image whose frame was
    not delivered in time is passed as an empty detection set (counts as all misses)."""
    aps = {}
    for c in CLASSES:
        scores, tps, npos = [], [], 0
        for d, (gb, gc) in zip(dets, gts):
            g = gb[gc == c]; npos += len(g)
            if d is None:
                continue
            m = d["cls"] == c
            db, ds = d["boxes"][m], d["conf"][m]
            order = np.argsort(-ds); db, ds = db[order], ds[order]
            used = np.zeros(len(g), bool)
            ious = iou(db, g) if len(g) and len(db) else np.zeros((len(db), 0))
            for k in range(len(db)):
                tp = 0
                if ious.shape[1]:
                    j = int(np.argmax(ious[k]))
                    if ious[k, j] >= thr and not used[j]:
                        used[j] = True; tp = 1
                scores.append(ds[k]); tps.append(tp)
        if npos == 0:
            continue
        if not scores:
            aps[c] = 0.0; continue
        o = np.argsort(-np.array(scores)); tp = np.array(tps)[o]
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        rec, prec = ctp / npos, ctp / np.maximum(ctp + cfp, 1e-9)
        mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps[c] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    m = float(np.mean(list(aps.values())))
    return (m, aps) if per_class else m


def f1_image(d, gt, conf=0.25, thr=0.5):
    gb, gc = gt
    if d is None:
        return 0.0
    m = d["conf"] >= conf
    db, dc = d["boxes"][m], d["cls"][m]
    if len(gb) == 0:
        return 1.0 if len(db) == 0 else 0.0
    tp = 0
    for c in np.unique(gc):
        g = gb[gc == c]; p = db[dc == c]
        if len(p) == 0:
            continue
        I = iou(p, g); used = np.zeros(len(g), bool)
        for k in range(len(p)):
            j = int(np.argmax(I[k]))
            if I[k, j] >= thr and not used[j]:
                used[j] = True; tp += 1
    prec = tp / max(len(db), 1); rec = tp / len(gb)
    return 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
