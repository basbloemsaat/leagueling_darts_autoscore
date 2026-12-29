# Each Calibration point is a class of its own, found as a small object

_ADR 0014 replaces part of this: Calibration is now fitted to the board's colours, and the Calibration points the model finds are only used to tell which Segment is 20, or when the colours can't be made out._

The keypoint model (ADR 0007) is a YOLO pose model with 21 classes: a dart's tip, and each of the 20 **Calibration points** as a separate class, named after the two Segments either side of it (`20/1`, `1/18`, …). Every object is a square 3% of the image's width, centred on its point, and that point is the object's one keypoint. So the model says not only where Calibration points are, but which ones, and **Calibration** can be fitted to them straight away, leaving out any that don't agree with the rest. The tip has the same shape, so tips and Calibration points are found by one model in one pass per image.

A Calibration point is told apart from its neighbours by what surrounds it, chiefly the number ring just outside it, and by where it is in the image: boards are hung with 20 at the top and cameras are mounted at fixed places around them. A mistaken identity shows up as a point that disagrees with the others, and is left out of the fit.

Labels only give points (where the tip enters the board, where a wire meets the double ring), not boxes, so the boxes are made up around the points; the keypoint makes the point itself what the model learns to place. Mirroring is left out of training augmentation: a mirrored board doesn't exist, and its Calibration points would go round the wrong way.

## Considered Options

- **One "board" object with the 20 Calibration points as its keypoints**: rejected; YOLO places all the keypoints of an object as offsets from one grid cell, which for an object as large as the board is a coarse cell far from most of them, while a small object is placed from a fine grid cell next to its point. This hasn't been measured on our footage.
- **One class for every Calibration point, identified afterwards by geometry**: rejected; the points lie on an ellipse in order, so only the rotation is in doubt, but resolving it needs a guess about how the camera is mounted, and one wrong guess turns the whole board by a Segment.
- **Boxes around the whole dart, with the tip as keypoint**: maybe later; the labels don't have such boxes, and the difference between the frames before and after a Throw could make them.
