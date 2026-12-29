# Cameras are calibrated by the board's colours; a person says once where the 20 is

Every steel-tip board has the same pattern of red, green, black and cream, which contrasts well and has edges in known places. So automatic **Calibration** finds the board by its colours, without a model: the red and green rings give a rough view, which is then fitted, lens distortion included, to hundreds of spots along the edges between the colours. The colour of every Bed is checked afterwards, so a fit that went wrong is refused rather than used.

Colours can't say which **Segment** is 20: a board that's turned by two Segments looks the same. A person clicks the 20 once per camera. Its direction in the image is remembered and followed from one Calibration to the next, so a camera that's nudged doesn't need another click; one that's mounted differently does. Every camera image in the web interface shows where the engine thinks the 20 is, because the board's lines look right even when it's wrong.

This replaces the part of ADR 0011 in which Calibration is fitted to the **Calibration points** the keypoint model finds. The model still finds them, for two purposes: to say which Segment is 20 as long as nobody has clicked it, and to calibrate when the colours can't be made out. The labeling tool finds the board in the same way, so a labeler no longer has to place Calibration points one by one.

## Why

On the first labeled Recording (one Board, three cameras, 48 images of the empty board), measured by how far the middle of the bull, which none of the methods is fitted to, is from where the Calibration puts it (medians, per camera):

| Calibration | Off by |
|---|---|
| By hand, from four points, without lens correction | 3.3 to 4.2 mm |
| Model, trained on that Recording and those Calibrations | 1.5 to 4.5 mm |
| Colours | 1.1 to 1.2 mm |

Colours worked in all 48 images. In all 543 images, most of which have darts or a hand in them, they worked in 82%, and in none of those was the bull more than 3 mm off. About 1 mm is also as well as the bull can be measured this way, as its raised wire hides part of it. An image takes 0.2 to 0.3 seconds on one core of a development PC; this hasn't been measured on a Raspberry Pi 5.

It also means a new Board can be calibrated before there's a model that knows such boards, and that a model learns from better Labels.

This has been tried on one board in one venue. Worn or faded boards and coloured lighting may need other thresholds.

## Considered Options

- **Only the keypoint model** (as in ADR 0011): rejected; it's no more precise than the Calibrations it's trained on, and needs Recordings of many boards before it can be trusted on a new one.
- **Reading the numbers to find the 20**: maybe later; number rings differ between brands and are seen at a steep angle. It would save one click per camera.
- **Assuming where the cameras are mounted**: rejected; rigs differ, and a wrong guess turns the whole board by two Segments without anything looking wrong.
