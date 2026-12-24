# Images are used at full resolution, 10 times a second

Every image is used at the resolution the camera gives, 1280x720 on the reference rig's OV9732 cameras: by change detection, by the keypoint model in training and on the Board, in Recordings, for labeling, and in the web interface. That is all the detail the sensor has, and at that size a pixel already covers 0.5 to 1 mm of the board, while a treble is 8 mm wide. Until now change detection worked at 320 pixels wide and the model at 640.

To make room for that, cameras are read at 10 frames per second, as many as change detection looks at, instead of 30. A dart is scored from still images from before and after it landed, so frames in between add nothing. A camera that can't go that slow is still read at its own rate, but the frames in between aren't decoded.

On our first labeled Recording (30 Throws, one board), change detection at full resolution told the same 37 of 39 changes right as at 320 wide, with its blur and noise filter widened to match. A model trained at 1280 wide found 87% of the tips in its training images instead of 77%, and placed them more precisely (3.1 instead of 5.5 pixels off on the validation images); on so little data, it didn't find more tips in the validation images.

The price is the model: it takes four times as long per image as at 640 wide (83 instead of 21 ms on a development PC with two threads). For Calibration, in the background, that doesn't matter. For finding tips it may not fit three cameras within the 1 second allowed per dart on a Raspberry Pi 5, which hasn't been measured. If it doesn't, the way out is to run the model on a full-resolution crop around what changed, not on a smaller image.

## Considered Options

- **Cameras with a higher resolution**: not now; the reference rig's sensor is 1280x720, and asking it for more only gives enlarged images.
- **A frame rate setting**: rejected; more than change detection uses is wasted, and fewer would make it slower to notice a dart.
- **Fewer frames in Recordings, too**: rejected; they keep 4 per second, which is needed to see the board between two darts, and compacting removes the rest.
