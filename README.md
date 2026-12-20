# ochewatch

Open-source steel-tip darts autoscoring. ochewatch watches a dartboard through three cameras and reports the score of every dart that lands in it to a Scorekeeper (for example, league software) over HTTP.

See [GLOSSARY.md](GLOSSARY.md) for terminology and [docs/adr/](docs/adr/) for design decisions.

## v1 targets

- **Hardware:** Autodarts-compatible 3-camera rigs with standard USB webcams, on a Raspberry Pi 5 (4 GB), CPU only.
- **Accuracy:** ≥97% of darts scored correctly with no manual correction. This is measured on recorded sessions from boards and lighting not used for training, against a person's record of the true Segment and Bed. A dart counts as correct only if both Segment and Bed match, and a dart that landed but wasn't reported counts as wrong, unless it's beyond the double ring where no camera can see it.
- **Coverage:** the cameras only have to see the scoring area of the board, out to the double ring. Anything beyond that may be partly in frame: a dart that lands there and is seen is reported as Outside, but missing one that isn't seen is not an error.
- **Latency:** each dart reported within 1 second of landing.
- **Offline:** no account, no internet connection required.

## Roadmap

1. Test Scorekeeper (`POST localhost:12345/score/{boardnumber}`) and the reporting client
2. Board geometry: board-plane position → Segment and Bed, with unit tests
3. Three-camera capture, recording and change detection, with the web interface for configuration and status
4. Labeling tool; collect the first ~5,000 labeled darts
5. Train the tip and Calibration point model; automatic Calibration
6. Multi-camera fusion and the end-to-end pipeline
7. Evaluate against the 97% target on unseen boards

## Development

Requires Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```sh
uv run pytest

# Try the reporting client against the test Scorekeeper:
uv run test-scorekeeper
uv run python examples/fake_throws.py --board 3 --count 9
```

The JSON that ochewatch POSTs to a Scorekeeper is described in [docs/scorekeeper-api.md](docs/scorekeeper-api.md).

## License

[AGPL-3.0](LICENSE) (see [ADR 0003](docs/adr/0003-agpl-license.md))
