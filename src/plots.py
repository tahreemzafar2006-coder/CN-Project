"""Result figures 4-8 from results/sim_profiles.json and results/sim_results.json."""
import os as _os
BASE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = _os.path.join(BASE, "results"); FIG = _os.path.join(BASE, "figures")
PR = json.load(open(f"{R}/sim_profiles.json")); S = json.load(open(f"{R}/sim_results.json"))
INK, QUIET, GRID = "#191919", "#666666", "#e3e3e3"
LV = {"pixel": "#257de0", "feature": "#f47230", "decision": "#00b894"}
ACC, MUTED = "#257de0", "#9a9a9a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": INK, "xtick.color": QUIET, "ytick.color": QUIET,
                     "axes.spines.top": False, "axes.spines.right": False})
NICE = {"D_n": "Decision YOLOv8n", "D_s": "Decision YOLOv8s", "F_q2": "Feature 2-bit", "F_q3": "Feature 3-bit",
        "F_q4": "Feature 4-bit", "F_q8": "Feature 8-bit", "P_jpg960_q70": "JPEG 960 q70", "P_jpg960_q90": "JPEG 960 q90",
        "P_hevc960_crf28": "HEVC 960 CRF28", "P_jpg640_q40": "JPEG 640 q40", "F_pca32_qp22": "FCM-style PCA32",
        "F_pca16_qp22": "FCM-style PCA16"}


def title(ax, t, sub=None):
    ax.set_title(t, loc="left", fontsize=12, fontweight="bold", color=INK, pad=22 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=QUIET)


# ---------- Fig 4: rate-accuracy profile
prof = PR["profiles"]
fig, ax = plt.subplots(figsize=(8.5, 5))
for lv, c in LV.items():
    pts = [p for p in prof if p["level"] == lv]
    ax.scatter([p["mean_kB"] for p in pts], [p["map50"] for p in pts], s=46, color=c, label=lv.capitalize(),
               edgecolor="white", linewidth=1.5, zorder=3)
par = [p for p in prof if p["pareto"]]
ax.step([p["mean_kB"] for p in par], [p["map50"] for p in par], where="post", color=INK, lw=1, ls=(0, (3, 3)), zorder=2)
ax.axhline(PR["ref_map"], color=MUTED, lw=1)
ax.text(0.22, PR["ref_map"] + 0.004, f"raw frames to edge (2.9 MB): {PR['ref_map']:.3f}", color=QUIET, fontsize=8.5)
for p in prof:
    if p["cfg"] in ("D_n", "D_s", "F_q2", "P_jpg960_q90", "F_q4", "F_pca16_qp22", "P_hevc960_crf28", "F_q8"):
        off = {"F_q2": (-62, 8), "P_jpg960_q90": (6, -13), "P_hevc960_crf28": (-80, 6), "F_q4": (-25, 7),
               "F_q8": (-30, -15)}.get(p["cfg"], (8, -12))
        ax.annotate(NICE[p["cfg"]], (p["mean_kB"], p["map50"]), textcoords="offset points", xytext=off,
                    fontsize=8, color=INK)
ax.set_xscale("log"); ax.set_xlabel("Payload per frame (kB, log scale)"); ax.set_ylabel("mAP@0.5")
ax.grid(True, color=GRID, lw=0.6); ax.set_ylim(0, 0.29)
ax.legend(frameon=False, loc="lower right")
title(ax, "2-bit split features match JPEG-q90 accuracy with 36% fewer bytes",
      "22 measured configurations, VisDrone val (137 images); dashed = Pareto front on payload vs mAP")
plt.savefig(f"{FIG}/fig4_profile.png", dpi=200, bbox_inches="tight"); plt.close()

# ---------- Fig 5: E1 sweep
e1 = S["E1"]; x = np.array(e1["rates_mbps"])
fig, ax = plt.subplots(figsize=(8.5, 5))
show = [("D_n", LV["decision"], "-"), ("D_s", LV["decision"], "--"), ("P_hevc960_crf28", LV["pixel"], "--"),
        ("P_jpg960_q70", LV["pixel"], "-"), ("F_q2", LV["feature"], "-"), ("F_q4", LV["feature"], "--")]
for n, c, ls in show:
    y = [v[0] for v in e1["curves"][n]]
    ax.plot(x, y, color=c, ls=ls, lw=1.6, alpha=0.75)
    ax.text(x[-1] * 1.06, y[-1], NICE[n], fontsize=8, color=INK, va="center")
yo = [v[0] for v in e1["curves"]["oracle"]]; ys = [v[0] for v in e1["curves"]["selector"]]
ax.plot(x, yo, color=MUTED, lw=4, alpha=0.45, solid_capstyle="round")
ax.plot(x, ys, color=INK, lw=2.2)
yl = [v[0] for v in e1["curves"]["selector_light"]]
ax.plot(x, yl, color=INK, lw=1.6, ls=(0, (1, 1.5)))
ax.text(x[2], yl[2] + 0.006, "Selector, light UAV (dotted)", fontsize=8.5, color=INK)
ax.text(x[0], ys[0] + 0.012, "Selector (black) vs oracle (grey band)", fontsize=8.5, color=INK)
ax.set_xscale("log"); ax.set_xlabel("Mean link throughput (Mbit/s, log scale)"); ax.set_ylabel("Deadline-aware mAP@0.5")
ax.grid(True, color=GRID, lw=0.6); ax.set_xlim(x[0], x[-1] * 3.2); ax.set_ylim(0, 0.27)
ax.set_title("No fixed cut point wins everywhere; the selector tracks the upper envelope", loc="left",
             fontsize=12, fontweight="bold", color=INK, pad=10)
plt.savefig(f"{FIG}/fig5_e1_sweep.png", dpi=200, bbox_inches="tight"); plt.close()


# ---------- Fig 6: E2/E3 bars
def bars(E, fname, ttl):
    d = S[E]
    order = ["oracle", "selector", "selector_energy", "selector_untuned", "bandit", "selector_light",
             "fixed:D_s", "fixed:D_n", "fixed:P_hevc960_crf28", "fixed:P_jpg960_q70", "fixed:F_q2", "fixed:P_jpg960_q90", "fixed:F_q4"]
    lab = {"oracle": "Oracle", "selector": "Selector (tuned)", "selector_energy": "Selector, energy-aware",
           "selector_untuned": "Selector, untuned", "bandit": "Contextual bandit", "selector_light": "Selector, light UAV (no D_s)"}
    names = [lab[k] if k in lab else "Fixed: " + NICE.get(k.split(":")[-1], k) for k in order]
    m = [np.mean(d[k]["map_ontime"]) for k in order]; sd = [np.std(d[k]["map_ontime"]) for k in order]
    col = [MUTED if k == "oracle" else (ACC if k.startswith("selector") or k == "bandit" else "#c9c9c9") for k in order]
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    yy = np.arange(len(order))[::-1]
    ax.barh(yy, m, xerr=sd, color=col, height=0.62, error_kw=dict(ecolor=QUIET, lw=0.8))
    for y_, v in zip(yy, m):
        ax.text(v + 0.004, y_, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=9); ax.set_xlim(0, 0.26)
    ax.set_xlabel("Deadline-aware mAP@0.5 (mean ± s.d., 5 seeds)"); ax.grid(True, axis="x", color=GRID, lw=0.6)
    title(ax, ttl)
    plt.savefig(f"{FIG}/{fname}", dpi=200, bbox_inches="tight"); plt.close()


bars("E2", "fig6_e2.png", "Markov link: tuned selector +4% over the best fixed cut point, 97% of oracle")

# ---------- Fig 7: E3 trace
tr = S["E3_trace"]; t = np.arange(len(tr["rate_mbps"])) / 5
lvl = {None: -1, "D_n": 0, "D_s": 1, "P_jpg960_q70": 2, "F_q2": 3, "P_jpg960_q90": 4, "F_q3": 5, "F_q4": 6}
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
a1.plot(t, tr["rate_mbps"], color=MUTED, lw=0.8); a1.set_yscale("symlog", linthresh=0.5)
a1.set_ylabel("Throughput (Mbit/s)"); a1.grid(True, color=GRID, lw=0.6)
d = np.array(tr["dist"]); a1b = a1.twinx(); a1b.plot(t, d / 1000, color=INK, lw=1, ls=":"); a1b.set_ylabel("Distance (km, dotted)", color=QUIET)
a1b.spines["right"].set_visible(True)
ch = [lvl[c] for c in tr["choice_selector"]]
cc = [MUTED if c < 0 else LV["decision"] if c <= 1 else (LV["pixel"] if c in (2, 4) else LV["feature"]) for c in ch]
a2.scatter(t, ch, c=cc, s=4, marker="|")
a2.set_yticks(list(lvl.values())); a2.set_yticklabels(["missed (outage)"] + [NICE[k] for k in lvl if k], fontsize=8)
a2.set_xlabel("Flight time (s): out to 4 km and back at 15 m/s"); a2.grid(True, axis="x", color=GRID, lw=0.6)
a1.set_title("Mobility: the selector climbs to rich features near the station and falls back to decisions far out",
             loc="left", fontsize=11.5, fontweight="bold", color=INK)
plt.savefig(f"{FIG}/fig7_e3_trace.png", dpi=200, bbox_inches="tight"); plt.close()
bars("E3", "fig7b_e3_bars.png", "Mobility trace: selector reaches 97% of oracle and beats every fixed cut point")

# ---------- Fig 8: energy vs accuracy, E3
d = S["E3"]
fig, ax = plt.subplots(figsize=(8.5, 5))
for k, v in d.items():
    e, mm = np.mean(v["energy_mJ"]), np.mean(v["map_ontime"])
    is_sel = k.startswith("selector") or k in ("bandit", "oracle")
    c = MUTED if k == "oracle" else (ACC if is_sel else "#c9c9c9")
    ax.scatter(e, mm, s=60, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    nm = {"oracle": "Oracle", "selector": "Selector", "selector_energy": "Selector (energy-aware)",
          "selector_light": "Selector, light UAV", "bandit": "Bandit", "selector_untuned": "", "fixed:P_jpg960_q50": "JPEG 960 q50"}.get(k, NICE.get(k.split(":")[-1], k))
    if nm:
        off = {"selector_energy": (-170, 22), "selector": (8, -4), "oracle": (-4, 9)}.get(k, (8, -3))
        ax.annotate(nm, (e, mm), textcoords="offset points", xytext=off, fontsize=8, color=INK,
                    arrowprops=(dict(arrowstyle="-", color=QUIET, lw=0.6) if k == "selector_energy" else None))
ax.set_xlabel("Mean energy per frame (mJ): onboard compute + radio"); ax.set_ylabel("Deadline-aware mAP@0.5")
ax.grid(True, color=GRID, lw=0.6); ax.set_xlim(200, 960); ax.set_ylim(0, 0.25)
title(ax, "Selector beats always-onboard YOLOv8s with 12% less energy per frame", "E3 mobility trace, mean of 5 seeds")
plt.savefig(f"{FIG}/fig8_energy.png", dpi=200, bbox_inches="tight"); plt.close()
print("ok")
