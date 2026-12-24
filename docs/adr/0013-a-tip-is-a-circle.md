# A dart's tip is labeled as a circle, not a spot

A steel dart's point is about 2 mm thick, so where it enters the board is a circle about 2 mm wide. The labeling tool therefore has the labeler place a circle of that size on the board, drawn as each camera sees it according to its **Calibration**. A **Throw**'s tip is the middle of that circle, in the Labels, in what the model learns, and in the **Score**.

A camera only sees the circle's near edge; the rest is behind the point. Clicking the end of the point that can be seen puts the dart up to 1 mm too close to that camera. That cancels out when three cameras around the board all see the dart, but not when one or two do. A dart beside a wire has its middle only about 1.5 mm from the middle of the wire, so an error of 1 mm uses up most of what there is to spare. The circle has a visible size and edge to line up, too, so different labelers place it the same way.

The size is fixed (`POINT_DIAMETER`), so Labels only store the middle of the circle, as a position in the image, in the same format as before. Drawing the circle needs a Calibration, so Recordings are calibrated before their Throws are labeled.

## Considered Options

- **Clicking the edge that can be seen, and moving it 1 mm away from the camera in software**: rejected; the model would have to learn a spot whose meaning differs per camera, and everything that uses a tip would have to correct for it.
- **Storing each circle's size**: rejected; points differ by a few tenths of a mm, which moves the middle by half of that at most.
