# Task-Oriented Visual Data Delivery in UAV Networks — code

Tahreem Zafar (547588) · Aiman Asghar (560448) · EE-353 Computer Networks

## Quick demo (no dataset needed)
results/ already holds every measured payload and detection, so the experiments rerun at once:

    python -m venv .venv
    .venv\Scripts\activate         # Windows; on macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python src/sim.py        # E1-E3: prints mAP per configuration, then the E2/E3 comparison table
    python src/plots.py      # rebuilds figures/fig4 ... fig8

Use Python 3.9 to 3.13. Run time depends on the machine: on our Windows laptop sim.py took about 39 minutes
and plots.py about 10 seconds. plots.py can be run on its own, because results/ already holds the sim.py output.

## Full measurement (~20 min on a laptop CPU)
1. Download VisDrone2019-DET-val and unzip it into data/ (data/VisDrone2019-DET-val/images, .../annotations):
   https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip
2. Put yolov8s.pt and yolov8n.pt into weights/:
   https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
   https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
3. Install FFmpeg with libx265 and make sure it is on the PATH (Windows: winget install Gyan.FFmpeg).
4. Back up results/ first: measure.py overwrites results/_gt.pkl as soon as it starts.
5. Delete the .pkl files in results/ you want to recompute, then run: python src/measure.py
6. python src/tune.py, python src/sim.py, python src/plots.py

## Folders
- report/        final report (Word and PDF)
- presentation/  final slides (PowerPoint and PDF)
- src/           code
- results/       saved measurements and simulation results
- figures/       charts used in the report and slides
- data/, weights/  empty; needed only for the full measurement

## Files
- src/common.py      data loading, class mapping, layer-by-layer YOLOv8 forward with the split hook, mAP@0.5 evaluator
- src/cutcodecs.py   JPEG, HEVC-intra, quantised features + LZMA, PCA + HEVC mosaic, decision message size
- src/measure.py     runs all 22 cut-point configurations on 137 images
- src/sim.py         profiles, Pareto set, timing/energy model, link traces, selector, bandit, oracle, E1-E3
- src/tune.py        selector tuning on held-out traces
- src/plots.py, src/diagrams.py   figures
