# Train on recordings from target rigs, not the DeepDarts dataset

Training data comes from real recordings on Autodarts-compatible rigs: first one development board, then the league's other boards for variety. Darts are labeled by clicking the tip in a difference crop. Synthetic (Blender) data is added only if real data plateaus. The DeepDarts dataset (CC BY 4.0, about 16k images) is the obvious public starting point, but it is skipped: its mostly front-on smartphone shots look nothing like side-mounted cameras at 35–55° to the board, so it would add noise rather than signal.
