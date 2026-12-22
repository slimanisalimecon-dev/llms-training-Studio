# Pure C99 SSD-Streaming MoE Inference Engine

Zero-dependency portable C99 engine (`streaming_moe.c`) demonstrating the exact systems architecture behind [`FareedKhan-dev/kimi-k3-in-c`](https://github.com/FareedKhan-dev/kimi-k3-in-c):

- **Packed 4-bit block quantization** (32 weights/block + FP32 scale) multiplied directly without expanding full tensors to FP32.
- **Disk-backed MoE expert streaming** using `fseek`/`fread` with a bounded **LRU expert cache** controlled by `--ram-budget-mb`.
- **Sparse Top-K routing**: only active experts load per token, keeping RAM bounded while preserving **bit-identical** outputs versus full-RAM caching.
- **Zero Python / PyTorch / CUDA dependencies**.

## Important Honesty Note
- **Inference ONLY** — NOT training. Training a 2.78T parameter model requires massive GPU clusters.
- To run the **full official 2.78T Moonshot AI Kimi K3 checkpoint** (~1.56 TB MXFP4 on NVMe SSD, ~8.24 GB peak RAM, ~26–30+ s/token), clone the official repository on a host meeting those requirements:
  ```bash
  git clone https://github.com/FareedKhan-dev/kimi-k3-in-c.git
  cd kimi-k3-in-c
  make
  ./scripts/k3-doctor.sh
  ```

## Build & Verify Locally
```bash
cd workers/c-streaming-moe
make
make doctor
make test
```
