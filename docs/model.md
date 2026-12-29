# The keypoint model

The keypoint model finds where dart tips and **Calibration points** are in a camera's image; everything else is geometry (see [ADR 0007](adr/0007-keypoints-plus-geometry-pipeline.md)). It's trained on labeled **Recordings** (see [labeling.md](labeling.md)), on a computer of your own: training needs PyTorch, which never goes onto a Board's computer. The engine will use the model to find each Throw's tip (roadmap step 6). For now it only helps with automatic **Calibration**, which works without a model too (see [below](#automatic-calibration)).

The model is a YOLO11n pose model, exported to ONNX and run with ONNX Runtime on the CPU (see [ADR 0005](adr/0005-cpu-only-raspberry-pi-5-floor.md)). It knows 21 classes: class 0 is a dart's tip (the middle of the circle where its point enters the board, see [ADR 0013](adr/0013-a-tip-is-a-circle.md)), and class 1 + *i* is Calibration point *i*, numbered as in `labels.json` (point 0 is between 20 and 1). Each object is a square 3% of the image's width, centred on its point, which is also its one keypoint. See [ADR 0011](adr/0011-one-class-per-calibration-point.md) for why.

## From Labels to a model

```sh
# 1. Make a dataset from labeled Recordings, keeping some Recordings apart to validate on.
uv run leagueling_darts_autoscore dataset ~/leagueling_darts_autoscore-dataset ~/leagueling_darts_autoscore-recordings --val 'board-91c0d7aa-*'

# 2. Train. The first time, this downloads PyTorch and the pretrained YOLO11n pose model.
uv run --group train leagueling_darts_autoscore train ~/leagueling_darts_autoscore-dataset --out ~/leagueling_darts_autoscore-model

# 3. Measure it against labeled Recordings it wasn't trained on.
uv run leagueling_darts_autoscore check-model ~/leagueling_darts_autoscore-model/keypoints.onnx ~/leagueling_darts_autoscore-recordings/board-91c0d7aa-*
```

Training runs on the fastest device there is: a CUDA GPU, or `--device mps` on an Apple Silicon Mac; on a CPU it's much slower. `--epochs`, `--imgsz` and `--batch` are passed on to Ultralytics; `--imgsz` is the width of the images the model sees, by default the full width of the images in the dataset, so nothing is scaled down (see [ADR 0012](adr/0012-full-resolution-at-ten-frames-per-second.md)). That takes about 5 GB of memory on the GPU at the default `--batch` of 8; use a smaller batch if that's too much. A model keeps the size it was trained at, so one trained at 640 has to be trained again to see full-resolution images. Everything Ultralytics writes, including its plots and the PyTorch weights, is in `<out>/training/`; the model the engine uses is `<out>/keypoints.onnx`.

For a fair measure, validate on Recordings of boards and lighting that aren't in the training data, as the [v1 accuracy target](../README.md#v1-targets) requires: name them with `--val`, as often as needed. Without `--val`, the last fifth of every Recording is used for validation, which says little about boards the model hasn't seen.

## What goes into a dataset

Each image is one camera's frame just after a labeled Throw or Takeout, with every dart tip in the board and every Calibration point that can be seen. Anything visible that isn't labeled teaches the model that it isn't there, so `leagueling_darts_autoscore dataset` only uses an image when everything in it is known:

- The darts in the board are the Throws since the last Takeout. Frames are skipped from the start of a Recording until its first labeled Takeout (there may have been darts in the board already), and from any detected change that hasn't been labeled until the next labeled Takeout.
- After a change of lighting or camera position, the earlier darts' tips may have moved in the image, so frames are skipped until the next Takeout.
- A camera's image is skipped while a dart's tip hasn't been labeled in it (a tip labeled hidden is fine), and when the camera has no Calibration that applies, as in the labeling tool, but not across a change of lighting or camera position.

So label every change from a Takeout onwards, and recalibrate after a camera moves. `leagueling_darts_autoscore dataset` prints how many images it got from each Recording.

The dataset is a directory in the form Ultralytics reads:

```
leagueling_darts_autoscore-dataset/
  data.yaml                        classes and keypoint shape, for Ultralytics
  dataset.json                     what went in: Recordings, images, tips, Calibration points
  images/train/board-3f2a9c1e-20261220-213000_cam1_000017.jpg
  labels/train/board-3f2a9c1e-20261220-213000_cam1_000017.txt
  images/val/…
  labels/val/…
```

Images are hard links to the Recording's own JPEGs where possible, so a dataset takes little room. Each label line is one object: class, the box's centre, width and height, and the keypoint's x, y and visibility (always 2), as fractions of the image's width and height.

## What check-model says

It prints something like this for each Recording (the numbers here are only an example):

```
board-91c0d7aa-20261221-200000:
  412 images, 38 ms each on this computer
  tips: found 501 of 510 (98.2%), off by 1.1 px (median), 3.0 px (95%); 6 found that aren't there
  automatic Calibration: 409 of 412 (99.3%), off by up to 0.6 mm (median), 1.4 mm (95%)
    failed 3x: only 6 of the 11 Calibration points found agree, 8 needed
```

A tip counts as found if the model is at least 50% sure of a tip within half a box (1.5% of the image's width) of the labeled one. The automatic Calibration here is the one the engine would make from that image with the model alone, not by the board's colours. It's compared with the labeled Calibration, with both corrected for the lens, by where the two put spots spread over the scoring area: "off by up to" is the largest distance between them on the board, in mm. A wire is about 1 mm wide, so that is what matters for scoring. The time is what the model takes here, not on a Raspberry Pi.

## Putting a model on a Board

The engine looks for the model in this order:

1. `--model FILE` given to `leagueling_darts_autoscore run`;
2. `keypoints.onnx` in the data directory (`/var/lib/leagueling_darts_autoscore` on an installed Board, see [setup.md](setup.md));
3. `src/leagueling_darts_autoscore/models/keypoints.onnx`, if one comes with leagueling darts autoscore.

```sh
scp ~/leagueling_darts_autoscore-model/keypoints.onnx board3:/tmp/
ssh board3 'sudo cp /tmp/keypoints.onnx /var/lib/leagueling_darts_autoscore/ && sudo systemctl restart leagueling_darts_autoscore'
```

Without a model, the engine runs as before, and calibrates by the board's colours only.

## Automatic Calibration

The engine calibrates each camera when it starts, after every Takeout (the board is empty then, so no dart hides part of it), after a change of lighting or camera position, and when someone presses **Calibrate now** in the web interface. It finds the board in a still frame by its colours (see [setup.md](setup.md#calibration) and [ADR 0014](adr/0014-calibrate-by-the-boards-colours.md)). The model is used in two cases:

- **Nobody has clicked the 20 in that camera yet.** Colours don't show which Segment is 20, so the model says so.
- **The colours can't be made out.** Then the Calibration is fitted to the Calibration points the model finds.

For either, it runs the model on the same frame, keeps the Calibration points it is at least 50% sure of, and fits a Calibration to those that agree with each other to within about 5 pixels at 1280×720, leaving out the rest. At least 8 must agree. The Calibration also corrects for the lens, which bends the image a little, just as the labeling tool does. If that fails too, the camera keeps the Calibration it had, and it's tried again a minute later.

Each camera's preview in the web interface shows the board's lines and the 20 where its Calibration puts them, so anyone can see at a glance whether it's right. If automatic Calibration can't be used, or gets it wrong, an admin can **Calibrate by hand**: click where four wires meet the outside of the double ring, then correct any point the lines show is off. Automatic Calibration replaces that as soon as it succeeds, so switch it off in the settings to keep a Calibration made by hand.

Calibrations are kept in `calibration.json` in the data directory, so they survive a restart. A camera that's replaced, or whose images change size, is calibrated afresh.
