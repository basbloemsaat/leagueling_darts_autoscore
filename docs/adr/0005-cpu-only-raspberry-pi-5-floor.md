# Must meet its targets CPU-only on a Raspberry Pi 5 (4 GB)

The reference host is a Raspberry Pi 5 with 4 GB and no GPU or NPU, the same floor Autodarts users run on (Pi 5s and old x86 thin clients). Requiring an accelerator would strand the hardware league members already own. This caps model size and resolution: models must be small enough for ONNX Runtime on a Pi 5 CPU, and cameras run at 640x480–1280x720, where Autodarts reports no gain from higher resolutions. Faster hardware may be supported, but it's never required.
