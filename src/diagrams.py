"""Static diagrams: screening flow (Fig 1), cut-point axis (Fig 2), pipeline (Fig 3)."""
import os as _os
BASE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG = _os.path.join(BASE, "figures")
INK, QUIET, EDGE, ACC = "#1f2328", "#57606a", "#8c959f", "#2f6fdb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def box(ax, x, y, w, h, title, body="", accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=((0.18,0.43,0.86,0.12) if accent else "white"), ec=(ACC if accent else EDGE), lw=1.4))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=10, fontweight="bold", color=INK)
    if body:
        ax.text(x + w / 2, y + h - 0.45, body, ha="center", va="top", fontsize=8.3, color=QUIET, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.2))
    if label:
        ax.text((x1 + x2) / 2 + 0.08, (y1 + y2) / 2, label, fontsize=8, color=QUIET, va="center")


# ---------------- Fig 1: screening flow
fig, ax = plt.subplots(figsize=(7.5, 4.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis("off")
ax.text(0.2, 6.0, "Screening flow: four database stages, then snowballing", fontsize=12, fontweight="bold", color=INK)
stages = [("Identification", "IEEE Xplore, ACM DL, Scopus,\nGoogle Scholar, arXiv (2021-2026)"),
          ("Title / abstract screening", "Inclusion & exclusion criteria\n(Section 3.2)"),
          ("Full-text eligibility", "Needs task metric + system metric\n+ wireless delivery"),
          ("Included", "8 core papers (Table 5)\n+ 12 background / standards")]
for k, (t, b) in enumerate(stages):
    y = 4.6 - k * 1.35
    box(ax, 0.6, y, 4.6, 1.0, t, b, accent=(k == 3))
    if k < 3:
        arrow(ax, 2.9, y, 2.9, y - 0.35)
box(ax, 6.2, 2.0, 3.4, 1.4, "Snowballing", "backward + forward citations\nof the included set")
arrow(ax, 6.2, 2.7, 5.2, 0.95 + 0.5)
box(ax, 6.2, 4.0, 3.4, 1.2, "Excluded", "duplicates, no link dimension,\nno visual payload")
arrow(ax, 5.2, 3.75, 6.2, 4.4)
plt.savefig(f"{FIG}/fig1_screening.png", dpi=200, bbox_inches="tight"); plt.close()

# ---------------- Fig 2: cut-point axis
fig, ax = plt.subplots(figsize=(10, 4.2)); ax.set_xlim(0, 12.4); ax.set_ylim(0, 5.2); ax.axis("off")
ax.text(0.1, 5.0, "Moving the cut point later trades onboard compute for orders of magnitude fewer bits",
        fontsize=12, fontweight="bold", color=INK)
lv = [("L0 Pixel", "JPEG / HEVC\n10-150 kB"), ("L1 Latent", "learned codec,\nDeepJSCC"),
      ("L2 Feature", "DNN head +\nfeature codec"), ("L3 Semantic", "task-relevant\nunits"),
      ("L4 Decision", "boxes + labels\n~0.3 kB"), ("L5 Hybrid", "switch per frame\n(this work)")]
for k, (t, b) in enumerate(lv):
    box(ax, 0.2 + k * 2.03, 2.2, 1.85, 1.6, t, b, accent=(k == 5))
ax.annotate("", xy=(12.2, 1.6), xytext=(0.2, 1.6), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5))
ax.text(0.2, 1.15, "more onboard compute, lower bitrate, more robust to a bad link  →", fontsize=9, color=INK)
ax.text(0.2, 0.65, "←  edge keeps the full scene and can re-analyse it; UAV stays simple", fontsize=9, color=QUIET)
ax.text(0.2, 4.2, "UAV side: sensor → [onboard processing up to the cut point] → radio link → edge server finishes the task",
        fontsize=9, color=QUIET)
plt.savefig(f"{FIG}/fig2_taxonomy.png", dpi=200, bbox_inches="tight"); plt.close()

# ---------------- Fig 3: pipeline
fig, ax = plt.subplots(figsize=(10, 4.4)); ax.set_xlim(0, 12.4); ax.set_ylim(0, 5.6); ax.axis("off")
ax.text(0.1, 5.4, "Payloads and detections are measured; timing, power and the channel are modelled",
        fontsize=12, fontweight="bold", color=INK)
box(ax, 0.2, 3.0, 2.2, 1.6, "VisDrone val", "137 images\n6 mapped classes")
box(ax, 2.9, 3.0, 2.8, 1.6, "Encode at cut point", "JPEG / HEVC / split\nfeatures / decisions\n(22 configurations)")
box(ax, 6.2, 3.0, 2.6, 1.6, "Decode + detect", "YOLOv8s tail or full\nYOLOv8n onboard")
box(ax, 9.3, 3.0, 2.9, 1.6, "Measured profile", "bytes per image,\ndetections per image,\nmAP@0.5, GFLOPs")
for x1, x2 in [(2.4, 2.9), (5.7, 6.2), (8.8, 9.3)]:
    arrow(ax, x1, 3.8, x2, 3.8)
box(ax, 0.2, 0.3, 3.0, 1.8, "Link model", "E1 sweep, E2 Markov,\nE3 A2G mobility +\noutages")
box(ax, 3.7, 0.3, 2.8, 1.8, "Timing & energy", "Orin NX-calibrated\ncompute, radio power")
box(ax, 7.0, 0.3, 2.4, 1.8, "Strategy", "fixed / selector /\nbandit / oracle", accent=True)
box(ax, 9.9, 0.3, 2.3, 1.8, "Frame simulator", "on-time mAP, on-time\nrate, energy, AoI")
arrow(ax, 10.75, 3.0, 11.05, 2.1)
for x1, x2 in [(3.2, 3.7), (6.5, 7.0), (9.4, 9.9)]:
    arrow(ax, x1, 1.2, x2, 1.2)
plt.savefig(f"{FIG}/fig3_pipeline.png", dpi=200, bbox_inches="tight"); plt.close()
print("ok")
