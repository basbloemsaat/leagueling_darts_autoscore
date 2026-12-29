# The model only finds keypoints; geometry does the scoring

_ADR 0014 changes how Calibration is done: by the board's colours, with the model's Calibration points as the fallback._

The ML model answers one narrow question per camera image: where are the dart tips and **Calibration points**? Everything else is deterministic geometry. Frame differencing detects that something changed. Once the board is still, the model locates the new tip in each camera. Each camera's **Calibration** (a homography) maps the tip onto the board plane, the three estimates are fused by consensus with outlier rejection, and standard board dimensions turn the position into a **Segment** and **Bed**. Calibration is automatic and is redone whenever the board is empty, with manual point-clicking only as a fallback.

This keeps the model small enough for a Pi 5 CPU (see ADR 0005), lets the scoring logic be tested without ML, and means the model (currently Ultralytics YOLO11n-pose, exported to ONNX) can be swapped behind an "image in, keypoints out" interface.

## Considered Options

- **End-to-end classifier (image → score)**: rejected; it needs far more data, can't explain its errors, and fails at wire boundaries.
- **Full 3D triangulation of the dart**: unnecessary; the tip touches the board plane, so per-camera homographies are enough.
- **Fine-tuned vision-language model**: rejected; too slow for a Pi CPU, and not precise to the millimetre.
