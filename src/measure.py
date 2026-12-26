"""Measure (payload bytes, detections) for every cut-point configuration on the VisDrone
val subset. Output: results/<config>.pkl with per-image bytes + detections."""
import os as _os
BASE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, glob, pickle, time, json
sys.path.insert(0, _os.path.join(BASE, "src"))
import numpy as np, cv2, torch
from torch.utils.flop_counter import FlopCounterMode
from common import *
from cutcodecs import *

OUT = _os.path.join(BASE, "results"); os.makedirs(OUT, exist_ok=True)
imgs = image_list()
gts = [load_gt(f) for f in imgs]
pickle.dump({"imgs": imgs, "gts": gts}, open(f"{OUT}/_gt.pkl", "wb"))

S = Detector(_os.path.join(BASE, "weights", "yolov8s.pt"))
N = Detector(_os.path.join(BASE, "weights", "yolov8n.pt"))

# --- compute profile: FLOPs of head (layers 0-4) vs full models -------------------
im0 = cv2.imread(imgs[0]); t0 = S.preprocess(im0)
prof = {}
for name, det, kw in [("s_full", S, {}), ("s_head_L4", S, {"stop_at": 4}), ("n_full", N, {})]:
    fc = FlopCounterMode(display=False)
    with fc:
        det.forward(t0, **kw)
    prof[name] = fc.get_total_flops() / 2 / 1e9   # GMACs -> report as GFLOPs(=2*MAC) below
    prof[name] = fc.get_total_flops() / 1e9
json.dump(prof, open(f"{OUT}/_flops.json", "w"), indent=1)
print("FLOPs (G):", prof, flush=True)

allf = sorted(glob.glob(ROOT + "/images/*.jpg"))
calib = [f for f in allf[2::40] if f not in imgs][:8]
feats = [S.forward(S.preprocess(cv2.imread(f)), stop_at=4) for f in calib]
pcas = {k: PCA(feats, k) for k in (16, 32)}


def run(name, fn):
    path = f"{OUT}/{name}.pkl"
    if os.path.exists(path):
        return
    t = time.time(); rec = []
    for f in imgs:
        im = cv2.imread(f)
        rec.append(fn(im))
    pickle.dump(rec, open(path, "wb"))
    print(f"{name}: {time.time()-t:.0f}s mean bytes {np.mean([r['bytes'] for r in rec]):.0f}", flush=True)


def pixel(codec, long_side, param):
    def fn(im):
        small, _ = resize_long(im, long_side)
        n, r = (jpeg(small, param) if codec == "jpeg" else hevc(small, param))
        up = cv2.resize(r, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)
        d = S.detect(up)
        return {"bytes": n, "det": d}
    return fn


def feature(enc):
    def fn(im):
        h = {}
        def tf(x):
            n, r = enc(x); h["n"] = n; return r
        d = S.detect(im, split_at=4, transform=tf)
        return {"bytes": h["n"], "det": d}
    return fn


def decision(det, conf):
    def fn(im):
        d = det.detect(im, conf=conf)
        return {"bytes": decision_bytes(len(d["conf"])), "det": d,
                "top_conf": float(np.mean(np.sort(d["conf"])[-10:])) if len(d["conf"]) else 0.0}
    return fn


run("REF_raw", lambda im: {"bytes": int(np.prod(im.shape)), "det": S.detect(im)})
run("D_n", decision(N, 0.10))
run("D_s", decision(S, 0.10))
for q in (90, 70, 50, 30, 15):
    run(f"P_jpg960_q{q}", pixel("jpeg", 960, q))
for q in (70, 40, 20):
    run(f"P_jpg640_q{q}", pixel("jpeg", 640, q))
for q in (50, 20):
    run(f"P_jpg480_q{q}", pixel("jpeg", 480, q))
for crf in (28, 34, 40):
    run(f"P_hevc960_crf{crf}", pixel("hevc", 960, crf))
for b in (8, 4, 3, 2):
    run(f"F_q{b}", feature(lambda x, b=b: quant_lzma(x, b)))
run("F_pca32_qp22", feature(lambda x: pcas[32].encode_decode(x, 22)))
run("F_pca32_qp32", feature(lambda x: pcas[32].encode_decode(x, 32)))
run("F_pca16_qp22", feature(lambda x: pcas[16].encode_decode(x, 22)))
print("DONE", flush=True)
