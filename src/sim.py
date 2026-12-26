"""E1-E4: link simulation of cut-point strategies using the MEASURED per-image payloads and
detections from measure.py. Writes results/sim_*.json and figures/*.png."""
import os as _os
BASE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import sys, os, glob, pickle, json, math
sys.path.insert(0, _os.path.join(BASE, "src"))
import numpy as np
from common import CLASSES, iou, f1_image

R = _os.path.join(BASE, "results"); FIG = _os.path.join(BASE, "figures"); os.makedirs(FIG, exist_ok=True)
G = pickle.load(open(f"{R}/_gt.pkl", "rb")); gts = G["gts"]; NI = len(gts)
FL = json.load(open(f"{R}/_flops.json"))
rng0 = np.random.default_rng(7)

# ------------------------------------------------------------------ load profiles
cfgs = {}
for p in sorted(glob.glob(f"{R}/*.pkl")):
    n = os.path.basename(p)[:-4]
    if n.startswith("_"):
        continue
    cfgs[n] = pickle.load(open(p, "rb"))


def per_image_tp(d, gt, thr=0.5):
    """Per class: scores, tp flags and #GT for one image (independent of other images,
    so the mAP of any per-frame mix of configurations can be assembled exactly)."""
    gb, gc = gt; out = {}
    for c in CLASSES:
        g = gb[gc == c]
        m = d["cls"] == c; db, ds = d["boxes"][m], d["conf"][m]
        o = np.argsort(-ds); db, ds = db[o], ds[o]
        tp = np.zeros(len(db)); used = np.zeros(len(g), bool)
        if len(g) and len(db):
            I = iou(db, g)
            for k in range(len(db)):
                j = int(np.argmax(I[k]))
                if I[k, j] >= thr and not used[j]:
                    used[j] = True; tp[k] = 1
        out[c] = (ds, tp, len(g))
    return out


TP = {n: [per_image_tp(r["det"], gts[i]) for i, r in enumerate(rec)] for n, rec in cfgs.items()}
F1 = {n: np.array([f1_image(r["det"], gts[i]) for i, r in enumerate(rec)]) for n, rec in cfgs.items()}
BYTES = {n: np.array([r["bytes"] for r in rec], float) for n, rec in cfgs.items()}
NPOS = {c: [int((g[1] == c).sum()) for g in gts] for c in CLASSES}


def map_mix(choices):
    """choices: list of (image_index, config or None). None = frame missed its deadline."""
    aps = []
    for c in CLASSES:
        S, T, npos = [], [], 0
        for i, n in choices:
            npos += NPOS[c][i]
            if n is not None:
                s, t, _ = TP[n][i][c]; S.append(s); T.append(t)
        if npos == 0:
            continue
        if not S or sum(len(s) for s in S) == 0:
            aps.append(0.0); continue
        s = np.concatenate(S); t = np.concatenate(T); o = np.argsort(-s, kind="stable"); t = t[o]
        ctp, cfp = np.cumsum(t), np.cumsum(1 - t)
        rec, prec = ctp / npos, ctp / np.maximum(ctp + cfp, 1e-9)
        mrec = np.r_[0, rec, 1]; mpre = np.r_[0, prec, 0]
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps.append(float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])))
    return float(np.mean(aps))


MAP = {n: map_mix([(i, n) for i in range(NI)]) for n in cfgs}

# ------------------------------------------------------------------ system parameters
P = dict(
    fps=5, deadline_ms=200,
    # onboard: Jetson Orin NX. YOLOv8n @640 (8.7 GFLOPs) runs at 52 FPS [arXiv 2502.15737]
    onboard_gflop_per_ms=8.7 / (1000 / 52),
    p_compute_W=10.0,           # Orin NX module power while inferring (10-25 W modes)
    p_tx_W=3.0,                 # datalink radio + PA power while transmitting
    jpeg_enc_ms=3.0, hevc_enc_ms=8.0, feat_enc_ms=5.0,   # hardware JPEG/NVENC/feature coder
    edge_full_ms=6.0, edge_tail_ms=5.0, edge_dec_ms=2.0,  # edge GPU server
)


def level(n):
    return {"P": "pixel", "F": "feature", "D": "decision", "R": "raw"}[n[0]]


def uav_ms(n):
    k = P["onboard_gflop_per_ms"]
    if n == "D_n": return FL["n_full"] / k
    if n == "D_s": return FL["s_full"] / k
    if n.startswith("F_"): return FL["s_head_L4"] / k + P["feat_enc_ms"]
    if "hevc" in n: return P["hevc_enc_ms"]
    if n.startswith("P_"): return P["jpeg_enc_ms"]
    return 0.0


def edge_ms(n):
    if n.startswith("D_"): return 0.5
    if n.startswith("F_"): return P["edge_tail_ms"] + P["edge_dec_ms"]
    return P["edge_full_ms"] + P["edge_dec_ms"]


def uav_gflops(n):
    return {"D_n": FL["n_full"], "D_s": FL["s_full"]}.get(n, FL["s_head_L4"] if n.startswith("F_") else 0.0)


# ------------------------------------------------------------------ profile table (Table 10)
prof = []
for n in cfgs:
    if n == "REF_raw":
        continue
    prof.append(dict(cfg=n, level=level(n), mean_kB=BYTES[n].mean() / 1e3, p90_kB=np.percentile(BYTES[n], 90) / 1e3,
                     map50=MAP[n], uav_gflops=uav_gflops(n), uav_ms=uav_ms(n), edge_ms=edge_ms(n),
                     e_compute_mJ=uav_ms(n) * P["p_compute_W"]))
prof.sort(key=lambda r: r["mean_kB"])
# Pareto set on (payload, mAP) -- excluding configurations dominated in both
pareto = []
best = -1
for r in prof:
    if r["map50"] > best + 1e-9:
        pareto.append(r["cfg"]); best = r["map50"]
pareto_light = []; best = -1
for r in prof:
    if r["cfg"] != "D_s" and r["map50"] > best + 1e-9:
        pareto_light.append(r["cfg"]); best = r["map50"]
for r in prof:
    r["pareto"] = r["cfg"] in pareto
    r["pareto_light"] = r["cfg"] in pareto_light
json.dump(dict(profiles=prof, ref_map=MAP["REF_raw"], params=P, flops=FL, pareto=pareto, pareto_light=pareto_light, n_images=NI),
          open(f"{R}/sim_profiles.json", "w"), indent=1)


# ------------------------------------------------------------------ frame simulator
def deliver(n, i, rate_bps):
    """latency (ms) and transmit time for config n, image i at actual rate."""
    if rate_bps <= 0:
        return math.inf, P["deadline_ms"]
    air = BYTES[n][i] * 8 / rate_bps * 1e3
    return uav_ms(n) + air + edge_ms(n), air


def energy_mJ(n, air_ms):
    return uav_ms(n) * P["p_compute_W"] + min(air_ms, P["deadline_ms"]) * P["p_tx_W"]


def run(policy, rates, imgs, name=None):
    """policy(t, history) -> config. Returns metrics dict."""
    D = P["deadline_ms"]; dt = 1000 / P["fps"]
    choices, ontime, energy, lat, hist = [], [], [], [], {"rate": [], "out": [], "cfg": []}
    deliveries = []
    for t, (r, i) in enumerate(zip(rates, imgs)):
        n = policy(t, hist, i, r)
        L, air = deliver(n, i, r)
        ok = L <= D
        choices.append((i, n if ok else None)); ontime.append(ok); energy.append(energy_mJ(n, air))
        lat.append(min(L, 10 * D)); hist["cfg"].append(n)
        if ok:
            deliveries.append((t * dt, t * dt + L))
        # what the UAV observes after sending: achieved throughput (or outage)
        hist["rate"].append(r); hist["out"].append(r <= 0)
    # age of information on a fine grid
    T_end = len(rates) * dt
    grid = np.arange(0, T_end, 5.0); age = np.full(len(grid), np.nan)
    last_gen = -np.inf; k = 0
    deliveries.sort(key=lambda x: x[1])
    for gi, tt in enumerate(grid):
        while k < len(deliveries) and deliveries[k][1] <= tt:
            last_gen = max(last_gen, deliveries[k][0]); k += 1
        age[gi] = tt - last_gen if last_gen > -np.inf else np.nan
    mix = {}
    for _, n in choices:
        key = n if n else "missed"
        mix[key] = mix.get(key, 0) + 1
    return dict(map_ontime=map_mix(choices), ontime=float(np.mean(ontime)), energy_mJ=float(np.mean(energy)),
                lat_p50=float(np.median(lat)), aoi_ms=float(np.nanmean(age)), mix={k: v / len(rates) for k, v in mix.items()},
                choices=[c[1] for c in choices])


def fixed(n):
    return lambda t, h, i, r: n


def oracle(t, h, i, r):
    best, bn = -1, "D_n"
    for n in pareto:
        L, _ = deliver(n, i, r)
        if L <= P["deadline_ms"] and MAP[n] > best:
            best, bn = MAP[n], n
    return bn


def make_selector(alpha=0.9, margin=0.45, pout_max=0.3, energy_aware=False, eps=0.01, arms=None):
    """Link-aware threshold rule built from the measured Pareto profiles."""
    arms = arms or pareto
    p90 = {n: np.percentile(BYTES[n], 90) for n in arms}
    state = {"r": None, "p": 0.0}

    def pol(t, h, i, r):
        if h["rate"]:
            x = h["rate"][-1]; o = float(h["out"][-1])
            state["p"] = (1 - alpha) * state["p"] + alpha * o
            if x > 0:
                state["r"] = x if state["r"] is None else (1 - alpha) * state["r"] + alpha * x
        if state["r"] is None or state["p"] > pout_max:
            return "D_n"
        rs = state["r"] * margin
        feas = [n for n in arms if uav_ms(n) + p90[n] * 8 / rs * 1e3 + edge_ms(n) <= P["deadline_ms"]]
        if not feas:
            return "D_n"
        top = max(MAP[n] for n in feas)
        cand = [n for n in feas if MAP[n] >= top - (eps if energy_aware else 0)]
        if energy_aware:
            return min(cand, key=lambda n: uav_ms(n) * P["p_compute_W"] + p90[n] * 8 / rs * 1e3 * P["p_tx_W"])
        return max(cand, key=lambda n: MAP[n])
    return pol


def make_bandit(c=0.5, alpha=0.9, seed=0):
    """Contextual UCB1: context = (log-throughput bin of the EWMA estimate, recent outage);
    arms = Pareto configs; reward = on-time x per-frame F1 (observed after delivery)."""
    edges = np.log10([0.25e6, 1e6, 3e6, 8e6, 20e6])
    st = {"r": None, "p": 0.0, "N": {}, "S": {}, "pend": None}

    def ctx():
        if st["r"] is None: return (-1, 0)
        return (int(np.searchsorted(edges, np.log10(st["r"]))), int(st["p"] > 0.3))

    def pol(t, h, i, r):
        if st["pend"] is not None:                     # learn from previous frame
            k, n, i0, r0 = st["pend"]
            L, _ = deliver(n, i0, r0)
            rew = F1[n][i0] if L <= P["deadline_ms"] else 0.0
            st["N"][(k, n)] = st["N"].get((k, n), 0) + 1; st["S"][(k, n)] = st["S"].get((k, n), 0) + rew
        if h["rate"]:
            x = h["rate"][-1]; st["p"] = (1 - alpha) * st["p"] + alpha * float(h["out"][-1])
            if x > 0: st["r"] = x if st["r"] is None else (1 - alpha) * st["r"] + alpha * x
        k = ctx(); tot = sum(st["N"].get((k, n), 0) for n in pareto) + 1
        best, bn = -1, None
        for n in pareto:
            N = st["N"].get((k, n), 0)
            u = math.inf if N == 0 else st["S"][(k, n)] / N + c * math.sqrt(math.log(tot) / N)
            if u > best: best, bn = u, n
        st["pend"] = (k, bn, i, r)
        return bn
    return pol


def markov_trace(T, seed):
    rng = np.random.default_rng(seed)
    levels = np.array([0.0, 0.4e6, 1.5e6, 4e6, 10e6, 25e6]); s = 3; out = []
    Pm = 0.92
    for _ in range(T):
        if rng.random() > Pm:
            s = int(np.clip(s + rng.choice([-1, 1]) * (1 + (rng.random() < 0.2)), 0, len(levels) - 1))
        r = levels[s] * float(np.exp(rng.normal(0, 0.35))) if s > 0 else 0.0
        out.append(r)
    return np.array(out)


def a2g_trace(seed, alt=120.0, v=15.0, dmin=100.0, dmax=4000.0):
    rng = np.random.default_rng(seed)
    fc, c0, B, kappa = 2.4e9, 3e8, 10e6, 0.6
    a, b, eL, eN = 9.61, 0.16, 1.0, 20.0                    # urban, Al-Hourani et al.
    ptx_dBm, nf = 23.0, 7.0
    noise = -174 + 10 * math.log10(B) + nf
    dt = 1 / P["fps"]; d_out = np.arange(dmin, dmax, v * dt); dh = np.r_[d_out, d_out[::-1]]
    sh, rates, snrs, good = 0.0, [], [], True
    for x in dh:
        d = math.hypot(x, alt); th = math.degrees(math.atan2(alt, x))
        pl = 1 / (1 + a * math.exp(-b * (th - a)))
        PL = 20 * math.log10(4 * math.pi * fc * d / c0) + pl * eL + (1 - pl) * eN
        sh = 0.95 * sh + math.sqrt(1 - 0.95 ** 2) * rng.normal(0, 4.0)
        snr = ptx_dBm - PL + sh - noise
        good = (rng.random() > 0.005) if good else (rng.random() < 0.2)  # Gilbert-Elliott outages
        r = kappa * B * math.log2(1 + 10 ** (snr / 10)) if good else 0.0
        rates.append(r); snrs.append(snr)
    return np.array(rates), np.array(snrs), dh


if __name__ == "__main__":
    print("mAP@0.5 per config:")
    for r in prof:
        print(f"  {r['cfg']:16s} {r['mean_kB']:8.1f} kB  mAP {r['map50']:.4f}  pareto={r['pareto']}")
    print("REF raw mAP", MAP["REF_raw"], "pareto", pareto, "light", pareto_light)
    out = {}
    # ---------------- E1: constant-mean throughput sweep (lognormal per-frame fading)
    sweep = np.geomspace(0.2e6, 50e6, 18); T = NI * 3
    imgs = np.tile(np.arange(NI), 3)
    fixed_set = pareto + [n for n in ["P_hevc960_crf28", "P_jpg640_q40", "F_q8"] if n in cfgs and n not in pareto]
    e1 = {n: [] for n in fixed_set}; e1["oracle"] = []; e1["selector"] = []; e1["selector_light"] = []
    for R_ in sweep:
        rates = R_ * np.exp(np.random.default_rng(1).normal(0, 0.35, T))
        for n in fixed_set:
            m = run(fixed(n), rates, imgs); e1[n].append([m["map_ontime"], m["ontime"]])
        m = run(oracle, rates, imgs); e1["oracle"].append([m["map_ontime"], m["ontime"]])
        m = run(make_selector(), rates, imgs); e1["selector"].append([m["map_ontime"], m["ontime"]])
        m = run(make_selector(arms=pareto_light), rates, imgs); e1["selector_light"].append([m["map_ontime"], m["ontime"]])
    out["E1"] = dict(rates_mbps=(sweep / 1e6).tolist(), curves=e1,
                     snr_dB=(10 * np.log10(2 ** (sweep / (0.6 * 10e6)) - 1)).tolist())
    print("E1 done")
    # ---------------- E2: Markov-modulated link, 5 seeds
    T = 3000
    strat = {"oracle": lambda: oracle, "selector": lambda: make_selector(),
             "selector_untuned": lambda: make_selector(alpha=0.3, margin=0.8),
             "selector_energy": lambda: make_selector(energy_aware=True),
             "selector_light": lambda: make_selector(arms=pareto_light),
             "bandit": lambda: make_bandit()}
    for n in pareto + [n for n in pareto_light if n not in pareto]:
        strat[f"fixed:{n}"] = (lambda n=n: fixed(n))
    e2 = {k: [] for k in strat}; traces = []
    for seed in range(5):
        rates = markov_trace(T, 100 + seed); traces.append(rates)
        imgs = np.random.default_rng(seed).permutation(np.tile(np.arange(NI), T // NI + 1))[:T]
        for k, f in strat.items():
            m = run(f(), rates, imgs); m.pop("choices"); e2[k].append(m)
    out["E2"] = {k: dict(map_ontime=[m["map_ontime"] for m in v], ontime=[m["ontime"] for m in v],
                         energy_mJ=[m["energy_mJ"] for m in v], aoi_ms=[m["aoi_ms"] for m in v],
                         mix=v[0]["mix"]) for k, v in e2.items()}
    out["E2_trace_stats"] = dict(mean_mbps=float(np.mean(traces) / 1e6), outage=float(np.mean(np.array(traces) == 0)))
    print("E2 done")
    # ---------------- E3: mobility trace on A2G channel, 5 seeds
    e3 = {k: [] for k in strat}; tr = None
    for seed in range(5):
        rates, snrs, dist = a2g_trace(200 + seed)
        T = len(rates)
        imgs = np.random.default_rng(seed).permutation(np.tile(np.arange(NI), T // NI + 1))[:T]
        for k, f in strat.items():
            m = run(f(), rates, imgs)
            if seed == 0 and k in ("selector", "oracle"):
                if tr is None: tr = dict(rate_mbps=(rates / 1e6).tolist(), snr=snrs.tolist(), dist=dist.tolist())
                tr[f"choice_{k}"] = m["choices"]
            m.pop("choices"); e3[k].append(m)
    out["E3"] = {k: dict(map_ontime=[m["map_ontime"] for m in v], ontime=[m["ontime"] for m in v],
                         energy_mJ=[m["energy_mJ"] for m in v], aoi_ms=[m["aoi_ms"] for m in v],
                         lat_p50=[m["lat_p50"] for m in v], mix=v[0]["mix"]) for k, v in e3.items()}
    out["E3_trace"] = tr
    print("E3 done")
    json.dump(out, open(f"{R}/sim_results.json", "w"))
    for E in ("E2", "E3"):
        print(E)
        for k, v in out[E].items():
            print(f"  {k:28s} mAP_ot {np.mean(v['map_ontime']):.4f}±{np.std(v['map_ontime']):.4f} ontime {np.mean(v['ontime']):.3f} "
                  f"E {np.mean(v['energy_mJ']):.0f} mJ AoI {np.mean(v['aoi_ms']):.0f} ms")
