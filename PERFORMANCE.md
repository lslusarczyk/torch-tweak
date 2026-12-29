<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->

# Torch Tweak performance

Torch Tweak 0.6.0 on 23 cases, on two Intel GPUs: the Arc Pro B70 and the Arc B580.
The cases cover 15 models across image classification, segmentation, depth estimation, text and protein encoders, speech, and text-to-image generation.
Each runs at one or two input sizes.

Most of each speedup comes from the backends: XPU graph capture, Torch Inductor, and OpenVINO.
Torch Tweak measures them on each model, with one call to `tweak`, and keeps the fastest one whose output matches eager PyTorch.
In 7 cases on the B70 and 6 on the B580, Torch Tweak adds speed of its own: it cuts the model into parts and runs each part in its fastest backend.
That adds 0.02x to 0.65x over the fastest single backend on the whole model; the largest gain is on ESM2: 0.65x on the B70 and 0.59x on the B580.
The backends it selects run these models 1.49x faster than eager PyTorch on the Arc Pro B70 and 1.60x faster on the Arc B580, as a geometric mean over the cases it could tune.
Small convolutional networks gain the most: ResNet-50 at batch size 1 runs 4.0x faster in OpenVINO on the B70, and MobileNetV3 6.4x faster in OpenVINO on the B580.
Large transformers at large batch sizes gain little: ViT-Base at batch size 32 stays in eager PyTorch, because no backend beats it.

No backend wins everywhere.
On the whole model, Torch Inductor is fastest in 7 cases on the B70, XPU graph capture and OpenVINO in 5 each, and eager PyTorch in 3.
On the B580, XPU graph capture and OpenVINO are fastest in 6 cases each, Torch Inductor in 5, and eager PyTorch in 3.
The same model can pick a different backend on the other GPU.
A backend that is 6x slower than eager on one model therefore costs tuning time, not speed.

Torch Tweak 0.6.0 tunes every case on the B70 and all but Stable Diffusion XL on the B580.
The default search stops at cut depth 2; the 0.5.1 report went to depth 5.
[Where backends fail](#where-backends-fail) lists every failure.

Performance varies by use, configuration and other factors.
Every number below can be reproduced with the commands in [Reproduce](#reproduce).

## Summary

![Speedup of the selected backends on the Arc Pro B70](benchmarks/performance/results/0.6.0/figures/speedup-arc-pro-b70.svg)

![Speedup of the selected backends on the Arc B580](benchmarks/performance/results/0.6.0/figures/speedup-arc-b580.svg)

*Figure 1. Speedup of the backends that `tweak` selected over the same model in eager PyTorch, one chart per GPU.
Each bar names the backends that run the selected cut and the cut depth when it is deeper than the whole model.
The green end of a bar, and "incl. TT" in its label, is the part of the speedup above the fastest single backend on the whole model.
It comes from the cut: Torch Tweak runs the parts of the model in different backends.
`Eager ×5` means that eager PyTorch runs five modules of the cut; a backend without a count runs the whole cut.
End-to-end latency of one batch, median of 10 runs.
The cases that failed are left out; the table lists them.*

<!-- BEGIN summary -->
| Case | Task | Input | Batch | Arc Pro B70 | Arc B580 |
|---|---|---|---|---|---|
| [resnet50-b1](#resnet50-b1) | Image classification | 224x224 | 1 | **3.98x**, depth 0: OpenVINO | **3.60x**, depth 0: OpenVINO |
| [resnet50-b32](#resnet50-b32) | Image classification | 224x224 | 32 | **3.10x**, depth 0: OpenVINO | **3.39x**, depth 0: OpenVINO |
| [vit-base-b1](#vit-base-b1) | Image classification | 224x224 | 1 | **1.52x**, depth 0: XPU graph | **1.60x**, depth 0: XPU graph |
| [vit-base-b32](#vit-base-b32) | Image classification | 224x224 | 32 | **1.00x**, left in eager | **1.00x**, left in eager |
| [convnext-tiny-b32](#convnext-tiny-b32) | Image classification | 224x224 | 32 | **1.17x**, depth 0: OpenVINO | **1.15x**, depth 0: OpenVINO |
| [efficientnet-b0-b32](#efficientnet-b0-b32) | Image classification | 224x224 | 32 | **2.54x**, depth 0: OpenVINO | **3.25x**, depth 0: OpenVINO |
| [mobilenetv3-b1](#mobilenetv3-b1) | Image classification | 224x224 | 1 | **3.15x**, depth 0: XPU graph | **6.35x**, depth 0: OpenVINO |
| [segformer-512](#segformer-512) | Semantic segmentation | 512x512 | 1 | **2.53x**, depth 0: XPU graph | **2.50x**, depth 0: XPU graph |
| [segformer-1024](#segformer-1024) | Semantic segmentation | 1024x1024 | 1 | **1.10x**, depth 0: XPU graph | **1.00x**, left in eager |
| [depth-anything-518](#depth-anything-518) | Depth estimation | 518x518 | 1 | **1.27x** (incl. TT 0.04x), depth 1: Inductor ×2, XPU graph ×1 | **1.28x**, depth 0: XPU graph |
| [depth-anything-784](#depth-anything-784) | Depth estimation | 784x784 | 1 | **1.09x**, depth 0: Inductor | **1.08x**, depth 0: Inductor |
| [bert-base-s128](#bert-base-s128) | Text encoder | 128 tokens | 8 | **1.14x**, depth 0: XPU graph | **1.13x**, depth 0: XPU graph |
| [bert-base-s512](#bert-base-s512) | Text encoder | 512 tokens | 8 | **1.09x** (incl. TT 0.09x), depth 1: OpenVINO ×1, Inductor ×1, XPU graph ×1 | **1.09x** (incl. TT 0.09x), depth 1: OpenVINO ×1, Inductor ×1, XPU graph ×1 |
| [distilbert-s128](#distilbert-s128) | Text encoder | 128 tokens | 32 | **1.09x**, depth 0: Inductor | **1.06x**, depth 0: Inductor |
| [e5-large-s512](#e5-large-s512) | Text embedding | 512 tokens | 8 | **1.09x** (incl. TT 0.09x), depth 1: OpenVINO ×1, Inductor ×1, Eager ×1 | **1.09x** (incl. TT 0.09x), depth 1: OpenVINO ×1, Inductor ×1, Eager ×1 |
| [esm2-150m-s256](#esm2-150m-s256) | Protein language model | 256 residues | 8 | **1.96x** (incl. TT 0.36x), depth 2: Inductor ×30, Eager ×5 | **2.33x** (incl. TT 0.31x), depth 1: Inductor ×2, OpenVINO ×1, XPU graph ×1 |
| [esm2-150m-s1024](#esm2-150m-s1024) | Protein language model | 1024 residues | 2 | **1.66x** (incl. TT 0.65x), depth 1: Inductor ×2, OpenVINO ×1, Eager ×1 | **2.07x** (incl. TT 0.59x), depth 1: Inductor ×2, OpenVINO ×1, XPU graph ×1 |
| [wav2vec2-5s](#wav2vec2-5s) | Speech recognition | 5 s audio | 1 | **1.34x** (incl. TT 0.30x), depth 1: Eager ×2, Inductor ×1 | **1.28x** (incl. TT 0.02x), depth 1: Inductor ×1, XPU graph ×1, Eager ×1 |
| [wav2vec2-20s](#wav2vec2-20s) | Speech recognition | 20 s audio | 1 | **1.16x** (incl. TT 0.10x), depth 2: Eager ×2, Inductor ×1, OpenVINO ×1, XPU graph ×1 | **1.27x** (incl. TT 0.25x), depth 2: XPU graph ×2, Inductor ×1, OpenVINO ×1, Eager ×1 |
| [whisper-small-encoder](#whisper-small-encoder) | Speech encoder | 30 s log-mel | 4 | **1.25x**, depth 0: OpenVINO | **1.28x**, depth 0: OpenVINO |
| [sd15-512](#sd15-512) | Text to image | 512x512, 20 steps | 1 | **1.21x**, depth 0: OpenVINO ×2, XPU graph ×2, Inductor ×1 | **1.27x**, depth 0: OpenVINO ×2, XPU graph ×2, Inductor ×1 |
| [sd15-768](#sd15-768) | Text to image | 768x768, 20 steps | 1 | **1.13x**, depth 0: OpenVINO ×2, XPU graph ×2, Inductor ×1 | **1.12x**, depth 0: OpenVINO ×2, XPU graph ×2, Inductor ×1 |
| [sdxl-1024](#sdxl-1024) | Text to image | 1024x1024, 20 steps | 1 | **1.07x**, depth 0: untuned ×2, XPU graph ×2, OpenVINO ×1 | failed |
| **Geometric mean** |  |  |  | **1.49x** over 23 cases | **1.60x** over 22 cases |
<!-- END summary -->

Each cell gives the speedup, the cut depth that `tweak` selected, and the backends that run the modules of that cut, with the number of modules of each.
"incl. TT" is the part of the speedup above the fastest single backend on the whole model, which is the speedup measured at depth 0, or 1x when no backend beats eager there.
A pipeline has several modules already at depth 0, and no measurement runs it in one backend, so its cells show no such part.
"Left in eager" means no depth beat eager PyTorch by more than 3%.
The geometric means cover different case sets: the B70 ran all 23 cases, while the B580 failed on Stable Diffusion XL.
Over the 22 cases that ran on both GPUs, the means are 1.51x on the B70 and 1.60x on the B580.

Speedups shrink as the work per call grows.
At batch size 1, ResNet-50 gains 4.0x on the B70; at batch size 32, 3.1x.
SegFormer gains 2.5x at 512x512 and 1.1x at 1024x1024.
Stable Diffusion 1.5 gains 1.21x at 512x512 and 1.13x at 768x768.
Small inputs leave the GPU waiting for the CPU to launch kernels.
XPU graph capture and OpenVINO remove most of that wait; large inputs keep the GPU busy anyway.

## Which backend wins

![Throughput of every backend on the whole model](benchmarks/performance/results/0.6.0/figures/backends.svg)

*Figure 2. Throughput of every backend on the whole model, relative to eager PyTorch.
Blue is faster than eager, red is slower, gray marks a backend that failed.
Cases whose whole model has more than one input graph are left out.*

<!-- BEGIN wins -->
| GPU | XPU graph | Inductor | OpenVINO | Eager | Cases |
|---|---|---|---|---|---|
| Arc Pro B70, fastest on the whole model | 5 | 7 | 5 | 3 | 20 |
| Arc Pro B70, modules of the selected cuts | 14 | 42 | 14 | 11 |  |
| Arc B580, fastest on the whole model | 6 | 5 | 6 | 3 | 20 |
| Arc B580, modules of the selected cuts | 14 | 12 | 15 | 3 |  |
<!-- END wins -->

The first row of each GPU counts the backend that profiled fastest on the whole model.
The second counts the backends of every module in the cuts that `tweak` selected.

Each backend has its own territory.
OpenVINO wins ResNet-50, EfficientNet, ConvNeXt, and the Whisper encoder on both GPUs.
XPU graph capture wins small inputs where launch time dominates: ViT-Base at batch size 1, MobileNetV3 on the B70, SegFormer at 512x512, Depth Anything at 518x518 on the B580, and BERT at 128 tokens.
Torch Inductor wins Depth Anything at 784x784 and DistilBERT.
The 42 Inductor modules of the selected cuts on the B70 mostly come from ESM2 at 256 residues, which runs 30 encoder layers in Inductor.

The territories move with the GPU.
MobileNetV3 picks XPU graph capture on the B70 (3.15x) and OpenVINO on the B580 (6.35x).
Depth Anything at 518x518 picks depth 1 on the B70 and XPU graph capture at depth 0 on the B580.
SegFormer at 1024x1024 picks XPU graph capture on the B70 (1.10x) and stays in eager PyTorch on the B580, where no depth beats eager by more than 3%.
wav2vec2 on 5 s of audio picks a cut with two eager modules and one Inductor module on the B70, and Inductor, XPU graph capture, and eager on the B580.

A backend that wins one model can lose badly on the next.
OpenVINO runs Depth Anything at 784x784 at 0.17x of eager speed on the B70 and 0.15x on the B580, and wav2vec2 on 20 s of audio at 0.49x and 0.47x.
On ViT-Base at batch size 32 it reaches 0.65x on the B70 and 0.68x on the B580, and no other backend beats eager by more than 3%.

The cuts mix backends.
BERT at 512 tokens runs its embeddings, encoder, and pooler in three different backends on both GPUs.
ESM2 at 256 residues runs 30 encoder layers in Inductor and five modules in eager PyTorch at depth 2 on the B70, and splits over Inductor, OpenVINO, and XPU graph capture at depth 1 on the B580.
Stable Diffusion 1.5 splits its five modules over three backends on both GPUs.

## Where to cut

![Speedup at every cut depth](benchmarks/performance/results/0.6.0/figures/depths.svg)

*Figure 3. End-to-end speedup of the tuned model at every cut depth.
The box marks the depth that `tweak` selected.
Gray marks a depth that failed or was not measured.*

The whole model, depth 0, wins 15 of the 22 tuned cases on the B70 and 14 of 20 on the B580.
Depth 1 wins 5 cases on each GPU, and depth 2 wins 2 on the B70 and 1 on the B580.
Deeper cuts split the model at more module boundaries.
Each boundary returns to Python, and it stops a backend from fusing across it.
ResNet-50 at batch size 1 runs at 4.0x as one module, at 1.15x cut into 10 modules, and at 0.50x cut into 23 on the B70.

Deeper cuts win in two situations.
When a backend gives a wrong output on the whole model, a deeper cut tunes the parts it handles correctly.
Inductor differs from eager beyond the bfloat16 tolerance on the whole E5-Large model, so `tweak` picks depth 1 there.
When parts of a model favor different backends, a deeper cut gives each part its own.
BERT at 512 tokens runs its embeddings, encoder, and pooler in three different backends.
ESM2 at 256 residues runs 30 encoder layers in Inductor and five modules in eager PyTorch at depth 2 on the B70, and splits over Inductor, OpenVINO, and XPU graph capture at depth 1 on the B580.

In both situations the cut beats the backend that runs the whole model at depth 0, and the green end of the bars in Figure 1 shows by how much.
ESM2 at 1024 residues on the B70 runs at 1.02x as one module and at 1.66x at depth 1, the largest such gain.
wav2vec2 on 20 s of audio on the B70 runs at 1.06x as one module and at 1.16x at depth 2.
The gains are 0.02x to 0.65x, far above the variation between runs that [Limitations](#limitations) gives.

## Where backends fail

A backend that fails on a module costs tuning time, not speed: the strategy keeps another backend for that module.
A case fails only when `tweak` itself stops.

**Whole cases.**

- Stable Diffusion XL at 1024x1024 fails on the B580 before tuning starts.
  On the warmup run the Level Zero driver reports a lost device (`UR_RESULT_ERROR_DEVICE_LOST`), and `tweak` stops, because the next work on that device can hang the process.
  The case completes on the B70.

**Parts of cases.**

- On Stable Diffusion XL no backend tunes the VAE decoder or `post_quant_conv`.
  The pipeline casts the VAE to float32 for the decode and back to float16 after it.
  `tweak` records the float32 input and computes the reference output after the call, with float16 weights.
  Both modules run in eager PyTorch.

**Backends.**
Most backend failures come from modules that do no work on the device: `Dropout`, `Identity`, `Flatten`.
XPU graph capture refuses them because the capture records no device work.
On the Whisper encoder, OpenVINO fails on the self-attention layers because `forward()` returns `None` among its values and the OpenVINO conversion needs tensors.
On the Stable Diffusion 1.5 safety checker, XPU graph capture reports `UR_RESULT_ERROR_GRAPH_CAPTURE_UNSUPPORTED`, and OpenVINO rejects the module because it calls `.numpy()` on a tensor subclass.
Inductor gives a wrong output on the whole E5-Large model, beyond the tolerance of the dtype.
The tables count every tuned module at every depth.

<!-- BEGIN failures -->
| Case | GPU | Error |
|---|---|---|
| [sdxl-1024](#sdxl-1024) | Arc B580 | `DeviceFailedError: The XPU runtime failed: level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST) Torch Tweak stops, because the next work on th` |

| Backend | Error | Tuned modules | Case runs |
|---|---|---|---|
| XPU graph | `RuntimeError: XPU graph capture recorded no device work` | 66 | 30 |
| OpenVINO | `RuntimeError: forward() returns values that are not tensors, the OpenVINO conversion needs tensors: [None]` | 24 | 2 |
| XPU graph | `RuntimeError: level_zero backend failed with error: N (UR_RESULT_ERROR_GRAPH_CAPTURE_UNSUPPORTED)` | 4 | 4 |
| OpenVINO | `RuntimeError: .numpy() is not supported for tensor subclasses.` | 4 | 4 |
| Inductor | `output differs from eager beyond the tolerance` | 2 | 2 |
<!-- END failures -->

## Method

**What runs.**
Every case calls the public API once, as a user would:

```python
tweaked = tt.tweak(model_or_pipeline, dataset, batch_sizes=[batch_size], clear_cache=True)
```

`tweak` cuts the model at every depth from 0 to `max_depth` (2 by default).
Depth 0 is the whole model.
Depth 1 is its direct submodules, and so on.
At every depth it tunes each module with the default strategy.
The strategy profiles four backends on the module and keeps the one with the highest throughput:
XPU graph capture, Torch Inductor, OpenVINO, and eager PyTorch.
A backend whose output differs from eager PyTorch beyond the tolerance of the dtype is rejected.
A backend must reach 1.01x the throughput of eager PyTorch on a module to rank above it.
Then `tweak` measures the whole tuned model end to end at every depth.
Only depths faster than eager by more than 3% are candidates.
The shallowest candidate within 3% of the fastest one wins.
With no candidate, the model stays in eager PyTorch.

**What is measured.**
Latency is the wall time of one call on one batch, after 5 warmup calls, median of 10 calls.
The eager baseline is the lower of two eager measurements, one before and one after tuning.
The speedup is the eager latency over the tuned latency.
For image generation, one call is the whole pipeline: text encoders, every denoising step, and the VAE decoder.

**Per-module numbers.**
The backend tables per case come from the profiling inside the strategy, not from end-to-end timing.
The strategy measures each module alone.
A tuned model can be faster than its modules suggest, for example when XPU graph capture removes the launch gaps between them.

**Inputs.**
Inputs are synthetic and fixed by seed 0.
Image models get random pixels, text models get random token ids.
Image generation uses the prompt "A photograph of an astronaut riding a horse on the moon".
Each case uses one input shape and one batch size.

**Isolation.**
Every case runs in its own process with an empty Torch Tweak cache.
One GPU is visible to the process.
The cases run one after another, with no other GPU work on the host.

## Setup

The package under test is a wheel of Torch Tweak 0.6.0, built from tag [`v0.6.0`](https://github.com/intel/torch-tweak/releases/tag/v0.6.0)
(commit [`5734784`](https://github.com/intel/torch-tweak/commit/5734784)) the way the release workflow builds it, and installed with `pip` into a fresh Python environment.
Both hosts have identical Python packages, pinned in
[`constraints.txt`](benchmarks/performance/results/0.6.0/constraints.txt).

<!-- BEGIN environment -->
|  | Arc Pro B70 | Arc B580 |
|---|---|---|
| GPU | Intel(R) Arc(TM) Pro B70 Graphics | Intel(R) Arc(TM) B580 Graphics |
| GPU memory | 31.9 GiB | 11.9 GiB |
| Level Zero driver | 1.17.39758+17 | 1.17.39758+17 |
| `libze-intel-gpu1` | 26.35.39758.17-1~24.04~ppa1 | 26.35.39758.17-1~26.04~ppa1 |
| `intel-opencl-icd` | 26.35.39758.17-1~24.04~ppa1 | 26.35.39758.17-1~26.04~ppa1 |
| `libze1` | 1.32.0-1~24.04~ppa1 | 1.32.0-1~26.04~ppa1 |
| CPU | Intel(R) Core(TM) i9-14900K | Intel(R) Xeon(R) w9-3575X |
| OS | Linux Mint 22.3 | Ubuntu 26.04 LTS |
| Linux kernel | 6.18.17-061817-generic | 7.0.0-14-generic |
| Python | 3.14.8 | 3.14.8 |
| EnableLEO | 1 | 1 |
| `torch-tweak` | 0.6.0 | 0.6.0 |
| `torch` | 2.16.0+xpu | 2.16.0+xpu |
| `torchao` | 0.18.0+xpu | 0.18.0+xpu |
| `openvino` | 2026.5.1 | 2026.5.1 |
| `triton-xpu` | 3.9.1 | 3.9.1 |
| `intel-sycl-rt` | 2026.2.0 | 2026.2.0 |
| `timm` | 1.0.32 | 1.0.32 |
| `transformers` | 5.27.1 | 5.27.1 |
| `diffusers` | 0.43.0 | 0.43.0 |
| `numpy` | 2.5.5 | 2.5.5 |
<!-- END environment -->

## Reproduce

Install Torch Tweak 0.6.0 with the XPU dependencies, and the libraries of the models.

```bash
python3.14 -m venv venv
venv/bin/pip install --index-url https://download.pytorch.org/whl/xpu \
  --extra-index-url https://pypi.org/simple \
  -c benchmarks/performance/results/0.6.0/constraints.txt \
  "torch-tweak[xpu]==0.6.0" torchvision timm transformers diffusers accelerate pillow sentencepiece
```

Run every case, or single cases with `--case`:

```bash
cd benchmarks/performance
EnableLEO=1 ZE_AFFINITY_MASK=0 ../../venv/bin/python run.py --output results/mine
EnableLEO=1 ZE_AFFINITY_MASK=0 ../../venv/bin/python run.py --output results/mine --case resnet50-b32
```

`EnableLEO=1` turns on OpenCL on Level Zero in the GPU driver.
OpenVINO needs it on Battlemage GPUs.
Without it OpenVINO fails on every module and the speedups are lower.
`ZE_AFFINITY_MASK=0` keeps one GPU visible.

Each case writes a JSON file with the environment, the latency of every depth, and the result of every backend on every tuned module.
Build the tables and figures of this page from your own results:

```bash
pip install matplotlib
python report.py --results results/mine --report ../../PERFORMANCE.md
```

The cases are defined in [`benchmarks/performance/cases.py`](benchmarks/performance/cases.py).

## Limitations

- One input shape and one batch size per case.
  `tweak` tunes for the shapes it sees; other shapes can select other backends.
- Synthetic inputs.
  Models whose speed depends on the data, such as early exit, are not covered.
- The time spent tuning is reported per case but not included in the speedup.
  Each case starts with an empty Torch Tweak cache.
  The Inductor and Triton caches persist between cases, so a case that shares kernels with an earlier one tunes faster.
- Image generation is measured at 20 denoising steps.
  More steps raise the share of the UNet in the total time.
- The two GPUs sit in different hosts, with a different CPU, OS, and kernel.
  The results compare `tweak` with eager PyTorch on each host, not one GPU with the other.
- Stable Diffusion XL ran only on the B70, so the geometric mean of the B580 covers 22 cases and that of the B70 covers 23.
- `tweak` searches cut depths up to 2 by default; the 0.5.1 report searched up to 5.
  A deeper cut can beat the depths measured here on a model whose parts favor more backends.
- Each number comes from one run of `tweak`.
  A repeat of two cases on the B70, with warm compile caches and `max_depth=0`, gave 4.74x instead of 3.15x for MobileNetV3 at batch size 1, where OpenVINO won the repeat instead of XPU graph capture.
  It gave 1.08x instead of 1.09x for DistilBERT.
  Speedups below about 1.1x are within the variation between runs.

## Earlier releases

- [Torch Tweak 0.5.1](benchmarks/performance/results/0.5.1/) ([figures](benchmarks/performance/results/0.5.1/figures/)).

## Results per case

Each case lists the eager and tuned latency, the end-to-end latency at every depth, and the backends on the modules of the selected cut.
The module table shows the throughput of every backend relative to eager, from the profiling of the strategy.
"failed" marks a backend that raised an error or produced a wrong result on that module.
"-" marks a backend that was not tried.

<!-- BEGIN details -->
### resnet50-b1

Image classification. `resnet50.a1_in1k`, 224x224, batch size 1, bfloat16.

**Arc Pro B70**

Eager 2.16 ms, tuned 0.54 ms, speedup 3.98x, selected depth 0, tuning took 1.3 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 0.54 | 3.98x | selected |
| 1 | 10 | 1.88 | 1.15x |  |
| 2 | 23 | 4.35 | 0.50x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ResNet` | 2.526 | 2.45x | 1.82x | **3.27x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 29 tuned modules (`global_pool.flatten`): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 2.50 ms, tuned 0.69 ms, speedup 3.60x, selected depth 0, tuning took 2.2 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 0.69 | 3.60x | selected |
| 1 | 10 | 1.70 | 1.47x |  |
| 2 | 23 | 3.14 | 0.79x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ResNet` | 2.867 | 2.44x | 1.59x | **4.14x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 29 tuned modules (`global_pool.flatten`): `RuntimeError: XPU graph capture recorded no device work`

### resnet50-b32

Image classification. `resnet50.a1_in1k`, 224x224, batch size 32, bfloat16.

**Arc Pro B70**

Eager 13.24 ms, tuned 4.27 ms, speedup 3.10x, selected depth 0, tuning took 2.3 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 4.27 | 3.10x | selected |
| 1 | 10 | 7.29 | 1.82x |  |
| 2 | 23 | 8.58 | 1.54x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ResNet` | 13.394 | 1.03x | 2.12x | **3.25x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 29 tuned modules (`global_pool.flatten`): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 19.56 ms, tuned 5.77 ms, speedup 3.39x, selected depth 0, tuning took 2.7 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 5.77 | 3.39x | selected |
| 1 | 10 | 9.47 | 2.07x |  |
| 2 | 23 | 12.81 | 1.53x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ResNet` | 19.625 | 1.01x | 2.11x | **3.43x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 29 tuned modules (`global_pool.flatten`): `RuntimeError: XPU graph capture recorded no device work`

### vit-base-b1

Image classification. `vit_base_patch16_224.augreg2_in21k_ft_in1k`, 224x224, batch size 1, bfloat16.

**Arc Pro B70**

Eager 2.03 ms, tuned 1.33 ms, speedup 1.52x, selected depth 0, tuning took 1.1 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 1.33 | 1.52x | selected |
| 1 | 9 | 1.33 | 1.53x |  |
| 2 | 21 | 2.50 | 0.81x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `VisionTransformer` | 2.168 | **1.63x** | 1.45x | 1.41x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 6 of 24 tuned modules (`pos_drop`, `head_drop`, `fc_norm`, ...): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 2.54 ms, tuned 1.59 ms, speedup 1.60x, selected depth 0, tuning took 1.2 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 1.59 | 1.60x | selected |
| 1 | 9 | 1.93 | 1.32x |  |
| 2 | 21 | 2.01 | 1.26x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `VisionTransformer` | 2.761 | **1.76x** | 1.34x | 1.60x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 6 of 24 tuned modules (`pos_drop`, `head_drop`, `norm_pre`, ...): `RuntimeError: XPU graph capture recorded no device work`

### vit-base-b32

Image classification. `vit_base_patch16_224.augreg2_in21k_ft_in1k`, 224x224, batch size 32, bfloat16.

**Arc Pro B70**

Eager 13.85 ms, tuned 13.85 ms, speedup 1.00x, selected depth None, tuning took 1.2 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 13.85 | 1.00x |  |
| 1 | 9 | 13.98 | 0.99x |  |
| 2 | 21 | 14.34 | 0.97x |  |

Backend failures during tuning, at any depth:

- XPU graph failed on 6 of 24 tuned modules (`pos_drop`, `head_drop`, `patch_drop`, ...): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 19.45 ms, tuned 19.45 ms, speedup 1.00x, selected depth None, tuning took 1.3 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 19.48 | 1.00x |  |
| 1 | 9 | 19.43 | 1.00x |  |
| 2 | 21 | 20.01 | 0.97x |  |

Backend failures during tuning, at any depth:

- XPU graph failed on 6 of 24 tuned modules (`pos_drop`, `head_drop`, `fc_norm`, ...): `RuntimeError: XPU graph capture recorded no device work`

### convnext-tiny-b32

Image classification. `convnext_tiny.fb_in1k`, 224x224, batch size 32, bfloat16.

**Arc Pro B70**

Eager 9.23 ms, tuned 7.91 ms, speedup 1.17x, selected depth 0, tuning took 1.4 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 7.91 | 1.17x | selected |
| 1 | 4 | 8.15 | 1.13x |  |
| 2 | 13 | 8.45 | 1.09x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ConvNeXt` | 9.272 | 1.01x | 1.16x | **1.16x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 4 of 17 tuned modules (`norm_pre`, `head.flatten`, `head.drop`, ...): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 12.88 ms, tuned 11.17 ms, speedup 1.15x, selected depth 0, tuning took 1.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 11.17 | 1.15x | selected |
| 1 | 4 | 11.24 | 1.15x |  |
| 2 | 13 | 12.57 | 1.03x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `ConvNeXt` | 12.902 | 1.01x | 1.16x | **1.17x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 4 of 17 tuned modules (`norm_pre`, `head.flatten`, `head.drop`, ...): `RuntimeError: XPU graph capture recorded no device work`

### efficientnet-b0-b32

Image classification. `efficientnet_b0.ra_in1k`, 224x224, batch size 32, bfloat16.

**Arc Pro B70**

Eager 8.52 ms, tuned 3.35 ms, speedup 2.54x, selected depth 0, tuning took 2.0 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 3.35 | 2.54x | selected |
| 1 | 7 | 5.23 | 1.63x |  |
| 2 | 16 | 5.77 | 1.48x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `EfficientNet` | 8.577 | 1.03x | 1.63x | **2.73x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 3 of 21 tuned modules (`global_pool.flatten`, `bn1.drop`, `bn2.drop`): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 12.35 ms, tuned 3.80 ms, speedup 3.25x, selected depth 0, tuning took 2.3 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 3.80 | 3.25x | selected |
| 1 | 7 | 4.72 | 2.61x |  |
| 2 | 16 | 6.21 | 1.99x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `EfficientNet` | 12.427 | 1.02x | 1.73x | **3.32x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 3 of 21 tuned modules (`global_pool.flatten`, `bn1.drop`, `bn2.drop`): `RuntimeError: XPU graph capture recorded no device work`

### mobilenetv3-b1

Image classification. `mobilenetv3_large_100.ra_in1k`, 224x224, batch size 1, bfloat16.

**Arc Pro B70**

Eager 2.70 ms, tuned 0.86 ms, speedup 3.15x, selected depth 0, tuning took 1.7 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 0.86 | 3.15x | selected |
| 1 | 9 | 1.92 | 1.41x |  |
| 2 | 17 | 1.92 | 1.41x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `MobileNetV3` | 2.830 | **3.45x** | 1.66x | 2.73x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 4 of 21 tuned modules (`flatten`, `norm_head`, `bn1.drop`, ...): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 3.07 ms, tuned 0.48 ms, speedup 6.35x, selected depth 0, tuning took 1.7 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 0.48 | 6.35x | selected |
| 1 | 9 | 1.21 | 2.54x |  |
| 2 | 17 | 1.80 | 1.71x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `MobileNetV3` | 3.533 | 4.82x | 1.58x | **6.11x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 4 of 21 tuned modules (`flatten`, `norm_head`, `bn1.drop`, ...): `RuntimeError: XPU graph capture recorded no device work`

### segformer-512

Semantic segmentation. `nvidia/segformer-b0-finetuned-ade-512-512`, 512x512, batch size 1, bfloat16.

**Arc Pro B70**

Eager 3.75 ms, tuned 1.49 ms, speedup 2.53x, selected depth 0, tuning took 2.0 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 1.49 | 2.53x | selected |
| 1 | 2 | 1.60 | 2.35x |  |
| 2 | 13 | 3.19 | 1.18x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `SegformerForSemanticSegmentation` | 4.150 | **2.84x** | 1.56x | 2.25x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 16 tuned modules (`decode_head.dropout`): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 4.44 ms, tuned 1.77 ms, speedup 2.50x, selected depth 0, tuning took 1.7 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 1.77 | 2.50x | selected |
| 1 | 2 | 1.84 | 2.41x |  |
| 2 | 13 | 1.91 | 2.32x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `SegformerForSemanticSegmentation` | 5.007 | **2.86x** | 1.52x | 2.40x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 16 tuned modules (`decode_head.dropout`): `RuntimeError: XPU graph capture recorded no device work`

### segformer-1024

Semantic segmentation. `nvidia/segformer-b0-finetuned-ade-512-512`, 1024x1024, batch size 1, bfloat16.

**Arc Pro B70**

Eager 5.20 ms, tuned 4.71 ms, speedup 1.10x, selected depth 0, tuning took 1.8 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 4.71 | 1.10x | selected |
| 1 | 2 | 4.78 | 1.09x |  |
| 2 | 13 | 4.79 | 1.09x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `SegformerForSemanticSegmentation` | 5.467 | **1.15x** | 0.99x | 0.76x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 16 tuned modules (`decode_head.dropout`): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 6.88 ms, tuned 6.88 ms, speedup 1.00x, selected depth None, tuning took 1.7 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 6.69 | 1.03x |  |
| 1 | 2 | 6.77 | 1.02x |  |
| 2 | 13 | 6.75 | 1.02x |  |

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 16 tuned modules (`decode_head.dropout`): `RuntimeError: XPU graph capture recorded no device work`

### depth-anything-518

Depth estimation. `depth-anything/Depth-Anything-V2-Small-hf`, 518x518, batch size 1, bfloat16.

**Arc Pro B70**

Eager 4.25 ms, tuned 3.36 ms, speedup 1.27x, selected depth 1, tuning took 1.9 min.

**Notes**

Depth 0 runs the whole model in Inductor at 3.47 ms (1.23x). Depth 1 reaches 3.36 ms (1.27x) by running the backbone in XPU graph capture (2.54 ms vs 2.74 ms in Inductor), the neck in Inductor (0.93 ms), and the head in Inductor (0.31 ms). The 0.04x cut gain is small and within run-to-run variation.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 3.47 | 1.23x |  |
| 1 | 3 | 3.36 | 1.27x | selected |
| 2 | 14 | 3.64 | 1.17x |  |

<details>
<summary>Backends on the 3 modules of the selected cut (3 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `backbone` | 3.174 | **1.25x** | 1.16x | 0.58x | 1.00x |
| `neck` | 1.098 | 0.98x | **1.18x** | 0.79x | 1.00x |
| `head` | 0.850 | 0.90x | **2.73x** | 1.23x | 1.00x |

</details>

**Arc B580**

Eager 5.32 ms, tuned 4.17 ms, speedup 1.28x, selected depth 0, tuning took 2.1 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 4.17 | 1.28x | selected |
| 1 | 3 | 4.18 | 1.27x |  |
| 2 | 14 | 4.47 | 1.19x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `DepthAnythingForDepthEstimation` | 6.079 | **1.47x** | 1.45x | 0.80x | 1.00x |

</details>

### depth-anything-784

Depth estimation. `depth-anything/Depth-Anything-V2-Small-hf`, 784x784, batch size 1, bfloat16.

**Arc Pro B70**

Eager 8.14 ms, tuned 7.47 ms, speedup 1.09x, selected depth 0, tuning took 2.2 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 7.47 | 1.09x | selected |
| 1 | 3 | 7.84 | 1.04x |  |
| 2 | 14 | 8.16 | 1.00x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `DepthAnythingForDepthEstimation` | 8.137 | 1.01x | **1.09x** | 0.17x | 1.00x |

</details>

**Arc B580**

Eager 10.58 ms, tuned 9.76 ms, speedup 1.08x, selected depth 0, tuning took 2.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 9.76 | 1.08x | selected |
| 1 | 3 | 10.57 | 1.00x |  |
| 2 | 14 | 11.49 | 0.92x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `DepthAnythingForDepthEstimation` | 10.640 | 1.02x | **1.09x** | 0.15x | 1.00x |

</details>

### bert-base-s128

Text encoder. `bert-base-uncased`, 128 tokens, batch size 8, bfloat16.

**Arc Pro B70**

Eager 3.30 ms, tuned 2.90 ms, speedup 1.14x, selected depth 0, tuning took 1.2 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 2.90 | 1.14x | selected |
| 1 | 3 | 2.89 | 1.14x |  |
| 2 | 19 | 4.34 | 0.76x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `BertModel` | 3.540 | **1.25x** | 1.19x | 0.99x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 23 tuned modules (`embeddings.dropout`): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 3.79 ms, tuned 3.35 ms, speedup 1.13x, selected depth 0, tuning took 1.3 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 3.35 | 1.13x | selected |
| 1 | 3 | 3.66 | 1.03x |  |
| 2 | 19 | 4.85 | 0.78x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `BertModel` | 4.318 | **1.30x** | 1.15x | 1.21x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 23 tuned modules (`embeddings.dropout`): `RuntimeError: XPU graph capture recorded no device work`

### bert-base-s512

Text encoder. `bert-base-uncased`, 512 tokens, batch size 8, bfloat16.

**Arc Pro B70**

Eager 9.62 ms, tuned 8.80 ms, speedup 1.09x, selected depth 1, tuning took 1.2 min.

**Notes**

Depth 0 stays in eager PyTorch (9.87 ms, 0.97x of the baseline), because no whole-model backend beats eager. Depth 1 reaches 8.80 ms (1.09x) by running the encoder in OpenVINO (8.42 ms vs 9.51 ms in eager), embeddings in Inductor (0.097 ms), and the pooler in XPU graph capture (0.063 ms). The 0.09x cut gain comes from choosing a different backend for each part.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 9.87 | 0.97x |  |
| 1 | 3 | 8.80 | 1.09x | selected |
| 2 | 19 | 10.24 | 0.94x |  |

<details>
<summary>Backends on the 3 modules of the selected cut (3 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder` | 9.514 | 0.99x | 1.05x | **1.13x** | 1.00x |
| `embeddings` | 0.102 | 0.84x | **1.05x** | 0.43x | 1.00x |
| `pooler` | 0.095 | **1.51x** | 1.21x | 0.35x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 23 tuned modules (`embeddings.dropout`): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 13.32 ms, tuned 12.21 ms, speedup 1.09x, selected depth 1, tuning took 1.4 min.

**Notes**

Depth 0 stays in eager PyTorch (13.38 ms, 1.00x), because no whole-model backend beats eager. Depth 1 reaches 12.21 ms (1.09x) by running the encoder in OpenVINO (11.72 ms vs 13.00 ms in eager), embeddings in Inductor (0.123 ms), and the pooler in XPU graph capture (0.067 ms). The 0.09x cut gain comes from choosing a different backend for each part.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 13.38 | 1.00x |  |
| 1 | 3 | 12.21 | 1.09x | selected |
| 2 | 19 | 13.77 | 0.97x |  |

<details>
<summary>Backends on the 3 modules of the selected cut (3 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder` | 12.998 | 1.01x | 1.06x | **1.11x** | 1.00x |
| `embeddings` | 0.153 | 0.87x | **1.24x** | 0.62x | 1.00x |
| `pooler` | 0.072 | **1.07x** | 0.80x | 0.35x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 23 tuned modules (`embeddings.dropout`): `RuntimeError: XPU graph capture recorded no device work`

### distilbert-s128

Text encoder. `distilbert-base-uncased`, 128 tokens, batch size 32, bfloat16.

**Arc Pro B70**

Eager 4.57 ms, tuned 4.21 ms, speedup 1.09x, selected depth 0, tuning took 0.7 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 4.21 | 1.09x | selected |
| 1 | 2 | 4.30 | 1.06x |  |
| 2 | 10 | 4.69 | 0.98x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `DistilBertModel` | 4.576 | 1.00x | **1.09x** | 0.95x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 13 tuned modules (`embeddings.dropout`): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 6.26 ms, tuned 5.89 ms, speedup 1.06x, selected depth 0, tuning took 0.8 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 5.89 | 1.06x | selected |
| 1 | 2 | 5.79 | 1.08x |  |
| 2 | 10 | 6.50 | 0.96x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `DistilBertModel` | 6.329 | 1.02x | **1.09x** | 0.97x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 13 tuned modules (`embeddings.dropout`): `RuntimeError: XPU graph capture recorded no device work`

### e5-large-s512

Text embedding. `intfloat/e5-large-v2`, 512 tokens, batch size 8, bfloat16.

**Arc Pro B70**

Eager 28.33 ms, tuned 25.93 ms, speedup 1.09x, selected depth 1, tuning took 2.1 min.

**Notes**

Depth 0 stays in eager PyTorch (28.52 ms, 0.99x), because Inductor gives an output that differs from eager beyond the bfloat16 tolerance on the whole model. Depth 1 reaches 25.93 ms (1.09x) by running the encoder in OpenVINO (25.42 ms vs 27.98 ms in eager), embeddings in Inductor (0.087 ms), and the pooler in eager (0.059 ms). The 0.09x cut gain comes from running parts of the model in backends that are rejected or slower on the whole model.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 28.52 | 0.99x |  |
| 1 | 3 | 25.93 | 1.09x | selected |
| 2 | 31 | 29.69 | 0.95x |  |

<details>
<summary>Backends on the 3 modules of the selected cut (3 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder` | 27.977 | 1.00x | 1.05x | **1.10x** | 1.00x |
| `embeddings` | 0.320 | 2.03x | **3.68x** | 0.51x | 1.00x |
| `pooler` | 0.059 | 0.38x | 0.50x | 0.36x | **1.00x** |

</details>

Backend failures during tuning, at any depth:

- Inductor gave a wrong output on 1 of 35 tuned modules (`BertModel`).
- XPU graph failed on 1 of 35 tuned modules (`embeddings.dropout`): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 41.58 ms, tuned 38.09 ms, speedup 1.09x, selected depth 1, tuning took 2.5 min.

**Notes**

Depth 0 stays in eager PyTorch (41.77 ms, 1.00x), because Inductor gives an output that differs from eager beyond the bfloat16 tolerance on the whole model. Depth 1 reaches 38.09 ms (1.09x) by running the encoder in OpenVINO (37.46 ms vs 41.31 ms in eager), embeddings in Inductor (0.123 ms), and the pooler in eager (0.067 ms). The 0.09x cut gain comes from running parts of the model in backends that are rejected or slower on the whole model.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 41.77 | 1.00x |  |
| 1 | 3 | 38.09 | 1.09x | selected |
| 2 | 31 | 44.31 | 0.94x |  |

<details>
<summary>Backends on the 3 modules of the selected cut (3 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder` | 41.307 | 1.00x | 1.06x | **1.10x** | 1.00x |
| `embeddings` | 0.263 | 1.00x | **2.14x** | 0.88x | 1.00x |
| `pooler` | 0.067 | 0.90x | 0.74x | 0.33x | **1.00x** |

</details>

Backend failures during tuning, at any depth:

- Inductor gave a wrong output on 1 of 35 tuned modules (`BertModel`).
- XPU graph failed on 1 of 35 tuned modules (`embeddings.dropout`): `RuntimeError: XPU graph capture recorded no device work`

### esm2-150m-s256

Protein language model. `facebook/esm2_t30_150M_UR50D`, 256 residues, batch size 8, bfloat16.

**Arc Pro B70**

Eager 19.79 ms, tuned 10.08 ms, speedup 1.96x, selected depth 2, tuning took 2.8 min.

**Notes**

Depth 0 runs the whole model in Inductor at 12.36 ms (1.60x), depth 1 reaches 10.42 ms (1.90x), and depth 2 reaches 10.08 ms (1.96x). The first jump is the same whole-model compile effect as in the 1024-residue case: Transformers materializes a 4D bidirectional attention mask while tracing, so SDPA takes the slower masked path instead of the fast no-mask path. Depth 1 compiles the encoder separately and mixes OpenVINO (encoder), Inductor (embeddings), and eager PyTorch (rotary embeddings and pooler). Depth 2 adds 0.06x by running 30 encoder layers in Inductor and leaving the small modules in eager; the many cut boundaries keep that additional gain small.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 12.36 | 1.60x |  |
| 1 | 4 | 10.42 | 1.90x |  |
| 2 | 35 | 10.08 | 1.96x | selected |

<details>
<summary>Backends on the 35 modules of the selected cut (15 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder.layer.28` | 1.521 | 1.50x | **2.51x** | 1.44x | 1.00x |
| `encoder.layer.20` | 1.515 | 1.49x | **2.56x** | 1.62x | 1.00x |
| `encoder.layer.10` | 1.514 | 2.30x | **2.54x** | 1.74x | 1.00x |
| `encoder.layer.21` | 1.468 | 1.58x | **2.39x** | 1.76x | 1.00x |
| `encoder.layer.9` | 1.459 | 1.23x | **2.38x** | 1.72x | 1.00x |
| `encoder.layer.8` | 1.452 | 2.19x | **2.50x** | 1.44x | 1.00x |
| `encoder.layer.16` | 1.446 | 2.18x | **2.44x** | 1.73x | 1.00x |
| `encoder.layer.27` | 1.440 | 2.19x | **2.45x** | 1.72x | 1.00x |
| `encoder.layer.11` | 1.438 | 1.60x | **2.38x** | 1.52x | 1.00x |
| `encoder.layer.12` | 1.434 | 2.13x | **2.41x** | 1.68x | 1.00x |
| `encoder.layer.19` | 1.402 | 2.13x | **2.36x** | 1.57x | 1.00x |
| `encoder.layer.26` | 1.292 | 1.90x | **2.94x** | 1.73x | 1.00x |
| `encoder.layer.7` | 1.239 | 1.83x | **2.62x** | 1.67x | 1.00x |
| `encoder.layer.3` | 1.130 | 1.13x | **1.82x** | 1.41x | 1.00x |
| `encoder.layer.29` | 1.065 | 1.58x | **1.82x** | 1.24x | 1.00x |

</details>

**Arc B580**

Eager 28.32 ms, tuned 12.15 ms, speedup 2.33x, selected depth 1, tuning took 3.2 min.

**Notes**

Depth 0 runs the whole model in Inductor at 14.04 ms (2.02x), and depth 1 reaches 12.15 ms (2.33x) with the encoder in OpenVINO, embeddings and rotary embeddings in Inductor, and the pooler in XPU graph capture. The jump is the same whole-model compile effect as in the 1024-residue case: Transformers materializes a 4D bidirectional mask while tracing, so the compiled whole model cannot use the fast no-mask SDPA path. Compiling the encoder separately avoids that path, and per-part backend selection adds the rest. Depth 2 is slower (18.74 ms, 1.51x) because the per-layer boundaries and mixed backends cost more than they save.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 14.03 | 2.02x |  |
| 1 | 4 | 12.15 | 2.33x | selected |
| 2 | 35 | 18.74 | 1.51x |  |

<details>
<summary>Backends on the 4 modules of the selected cut (4 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder` | 28.013 | 1.05x | 2.27x | **2.52x** | 1.00x |
| `embeddings` | 0.380 | 1.82x | **6.32x** | 1.40x | 1.00x |
| `pooler` | 0.095 | **1.78x** | 1.00x | 0.66x | 1.00x |
| `rotary_emb` | 0.091 | 1.19x | **2.01x** | 0.57x | 1.00x |

</details>

### esm2-150m-s1024

Protein language model. `facebook/esm2_t30_150M_UR50D`, 1024 residues, batch size 2, bfloat16.

**Arc Pro B70**

Eager 22.11 ms, tuned 13.28 ms, speedup 1.66x, selected depth 1, tuning took 2.7 min.

**Notes**

Most of the 0.65x cut gain is real. Depth 0 runs the whole `EsmModel` in Inductor at 21.74 ms (1.02x). Depth 1 reaches 13.28 ms (1.66x) with the encoder in OpenVINO, embeddings and rotary embeddings in Inductor, and the pooler in eager PyTorch.

The compile scope changes how Transformers builds the attention mask. `create_bidirectional_mask` skips the mask in eager when no token is padded, but its XPU helper `_can_skip_bidirectional_mask_xpu` returns False while a tensor is being traced. Compiling the whole model therefore materializes a `(2, 1, 1024, 1024)` bfloat16 mask and passes it to `_scaled_dot_product_fused_attention_overrideable`, which cannot use the fast no-mask path. In a profile of this case, the SDPA kernel took about 379 us per layer in the whole-model graph vs about 127 us in the encoder-only graph; across 30 layers that is about 7.6 ms, matching most of the gap. The encoder tuned on its own sees `attention_mask=None` and avoids that path. The mix of backends adds the rest of the gain.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 21.74 | 1.02x |  |
| 1 | 4 | 13.28 | 1.66x | selected |
| 2 | 35 | 15.41 | 1.44x |  |

<details>
<summary>Backends on the 4 modules of the selected cut (4 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder` | 22.121 | 1.03x | 1.69x | **1.82x** | 1.00x |
| `embeddings` | 0.301 | 1.53x | **6.01x** | 1.10x | 1.00x |
| `pooler` | 0.069 | 0.81x | 0.86x | 0.52x | **1.00x** |
| `rotary_emb` | 0.062 | 0.36x | **1.55x** | 0.37x | 1.00x |

</details>

**Arc B580**

Eager 31.96 ms, tuned 15.44 ms, speedup 2.07x, selected depth 1, tuning took 3.2 min.

**Notes**

Depth 0 runs the whole `EsmModel` in Inductor at 21.64 ms (1.48x). Depth 1 reaches 15.44 ms (2.07x) with the encoder in OpenVINO, embeddings and rotary embeddings in Inductor, and the pooler in XPU graph capture. The 0.59x cut gain is real.

As in the B70 run, compiling the whole model makes Transformers materialize the 4D bidirectional attention mask because its XPU skip check returns False while tracing. The compiled whole model then takes the slower masked SDPA path, while the separately compiled encoder sees `attention_mask=None` and uses the fast no-mask path. Per-module backend selection accounts for the rest of the gain.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 21.64 | 1.48x |  |
| 1 | 4 | 15.44 | 2.07x | selected |
| 2 | 35 | 20.13 | 1.59x |  |

<details>
<summary>Backends on the 4 modules of the selected cut (4 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `encoder` | 31.458 | 1.03x | 1.98x | **2.12x** | 1.00x |
| `embeddings` | 0.379 | 1.79x | **6.11x** | 1.34x | 1.00x |
| `rotary_emb` | 0.091 | 1.11x | **1.92x** | 0.59x | 1.00x |
| `pooler` | 0.073 | **1.26x** | 0.78x | 0.41x | 1.00x |

</details>

### wav2vec2-5s

Speech recognition. `facebook/wav2vec2-base-960h`, 5 s audio, batch size 1, bfloat16.

**Arc Pro B70**

Eager 3.05 ms, tuned 2.27 ms, speedup 1.34x, selected depth 1, tuning took 0.8 min.

**Notes**

The table reports 2.93 ms at depth 0 (1.04x) and 2.27 ms at depth 1 (1.34x), which gives a 0.30x cut gain. Most of that gain is a timing artifact, not a real effect of cutting. `tweak` measures depth 0 immediately after Torch Inductor compilation with only 5 warmup calls. On the B70 the first calls of that measurement took about 3.3 to 3.5 ms while the GPU clocks were still ramping; by the tenth call they had dropped to about 2.17 ms, so the median stayed near 2.9 ms. A warm `torch.compile` of the whole model takes about 2.1 to 2.4 ms, close to depth 1's 2.27 ms. Treat the real cut gain here as near zero; the 0.30x bar is inflated by the cold depth-0 measurement.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 2.93 | 1.04x |  |
| 1 | 3 | 2.27 | 1.34x | selected |
| 2 | 5 | 2.42 | 1.26x |  |

<details>
<summary>Backends on the 3 modules of the selected cut (3 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `wav2vec2` | 3.368 | 1.15x | **1.30x** | 0.77x | 1.00x |
| `lm_head` | 0.045 | 0.69x | 0.67x | 0.15x | **1.00x** |
| `dropout` | 0.010 | failed | 0.47x | 0.05x | **1.00x** |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 7 tuned modules (`dropout`): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 4.36 ms, tuned 3.41 ms, speedup 1.28x, selected depth 1, tuning took 1.0 min.

**Notes**

Depth 0 is 3.45 ms (1.26x), depth 1 is 3.41 ms (1.28x), and depth 2 is 3.35 ms (1.30x). Depth 2 is slightly faster than depth 1 but within the 3% tie tolerance, so `tweak` keeps the shallower depth 1. The 0.02x cut gain is below run-to-run variation.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 3.45 | 1.26x |  |
| 1 | 3 | 3.41 | 1.28x | selected |
| 2 | 5 | 3.35 | 1.30x |  |

<details>
<summary>Backends on the 3 modules of the selected cut (3 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `wav2vec2` | 4.388 | 1.05x | **1.28x** | 0.88x | 1.00x |
| `lm_head` | 0.056 | **1.36x** | 0.75x | 0.45x | 1.00x |
| `dropout` | 0.014 | failed | 0.53x | 0.10x | **1.00x** |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 7 tuned modules (`dropout`): `RuntimeError: XPU graph capture recorded no device work`

### wav2vec2-20s

Speech recognition. `facebook/wav2vec2-base-960h`, 20 s audio, batch size 1, bfloat16.

**Arc Pro B70**

Eager 7.00 ms, tuned 6.03 ms, speedup 1.16x, selected depth 2, tuning took 0.9 min.

**Notes**

Depth 0 is 6.61 ms (1.06x), depth 1 is 6.52 ms (1.07x), and depth 2 is 6.03 ms (1.16x). Depth 1 compiles `.wav2vec2` as one module in Inductor (6.43 ms). Depth 2 splits it into the encoder in Inductor (3.68 ms), the feature extractor in OpenVINO (2.13 ms vs 2.93 ms in eager and 2.78 ms in Inductor), and the feature projection in XPU graph capture (0.09 ms). Choosing a backend per part gives the 0.10x cut gain.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 6.61 | 1.06x |  |
| 1 | 3 | 6.52 | 1.07x |  |
| 2 | 5 | 6.03 | 1.16x | selected |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `wav2vec2.encoder` | 4.123 | 1.02x | **1.12x** | 0.33x | 1.00x |
| `wav2vec2.feature_extractor` | 2.931 | 1.05x | 1.05x | **1.38x** | 1.00x |
| `wav2vec2.feature_projection` | 0.097 | **1.07x** | 0.40x | 0.42x | 1.00x |
| `lm_head` | 0.063 | 1.01x | 0.88x | 0.30x | **1.00x** |
| `dropout` | 0.010 | failed | 0.47x | 0.04x | **1.00x** |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 7 tuned modules (`dropout`): `RuntimeError: XPU graph capture recorded no device work`

**Arc B580**

Eager 9.18 ms, tuned 7.22 ms, speedup 1.27x, selected depth 2, tuning took 1.0 min.

**Notes**

Depth 0 is 9.03 ms (1.02x), depth 1 is 9.06 ms (1.01x), and depth 2 is 7.22 ms (1.27x). Depth 1 runs `.wav2vec2` as one XPU graph (9.01 ms). Depth 2 cuts it into the encoder in Inductor (4.57 ms vs 5.12 ms in XPU graph capture), the feature extractor in OpenVINO (2.26 ms vs 3.99 ms in eager), and the feature projection in XPU graph capture (0.10 ms). The 0.25x cut gain is real: no single backend runs the whole base model as fast as the sum of these parts.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 9.03 | 1.02x |  |
| 1 | 3 | 9.06 | 1.01x |  |
| 2 | 5 | 7.22 | 1.27x | selected |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `wav2vec2.encoder` | 5.244 | 1.02x | **1.15x** | 0.30x | 1.00x |
| `wav2vec2.feature_extractor` | 3.992 | 1.03x | 0.83x | **1.76x** | 1.00x |
| `wav2vec2.feature_projection` | 0.113 | **1.09x** | 1.08x | 0.49x | 1.00x |
| `lm_head` | 0.051 | **1.31x** | 0.65x | 0.36x | 1.00x |
| `dropout` | 0.013 | failed | 0.49x | 0.07x | **1.00x** |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 7 tuned modules (`dropout`): `RuntimeError: XPU graph capture recorded no device work`

### whisper-small-encoder

Speech encoder. `openai/whisper-small`, 30 s log-mel, batch size 4, bfloat16.

**Arc Pro B70**

Eager 19.70 ms, tuned 15.71 ms, speedup 1.25x, selected depth 0, tuning took 3.8 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 15.71 | 1.25x | selected |
| 1 | 16 | 20.04 | 0.98x |  |
| 2 | 76 | 20.16 | 0.98x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `WhisperEncoder` | 19.846 | 1.01x | 1.06x | **1.26x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- OpenVINO failed on 12 of 89 tuned modules (`layers.0.self_attn`, `layers.5.self_attn`, `layers.10.self_attn`, ...): `RuntimeError: forward() returns values that are not tensors, the OpenVINO conversion needs tensors: [None]`

**Arc B580**

Eager 28.72 ms, tuned 22.36 ms, speedup 1.28x, selected depth 0, tuning took 4.2 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 1 | 22.36 | 1.28x | selected |
| 1 | 16 | 25.73 | 1.12x |  |
| 2 | 76 | 28.33 | 1.01x |  |

<details>
<summary>Backends on the 1 module of the selected cut (1 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `WhisperEncoder` | 28.729 | 1.00x | 1.07x | **1.29x** | 1.00x |

</details>

Backend failures during tuning, at any depth:

- OpenVINO failed on 12 of 89 tuned modules (`layers.5.self_attn`, `layers.0.self_attn`, `layers.10.self_attn`, ...): `RuntimeError: forward() returns values that are not tensors, the OpenVINO conversion needs tensors: [None]`

### sd15-512

Text to image. `stable-diffusion-v1-5/stable-diffusion-v1-5`, 512x512, 20 steps, batch size 1, float16.

**Arc Pro B70**

Eager 838.23 ms, tuned 695.06 ms, speedup 1.21x, selected depth 0, tuning took 17.5 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 5 | 695.06 | 1.21x | selected |
| 1 | 30 | 794.78 | 1.05x |  |
| 2 | 95 | 884.65 | 0.95x |  |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `vae.decoder` | 38.112 | 0.96x | 1.16x | **1.25x** | 1.00x |
| `unet` | 36.892 | 1.01x | 0.85x | **1.22x** | 1.00x |
| `safety_checker` | 6.414 | failed | **1.36x** | failed | 1.00x |
| `text_encoder` | 3.152 | **3.42x** | 1.50x | 2.15x | 1.00x |
| `vae.post_quant_conv` | 0.047 | **1.14x** | 0.12x | 0.34x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: level_zero backend failed with error: 72 (UR_RESULT_ERROR_GRAPH_CAPTURE_UNSUPPORTED)`
- OpenVINO failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: .numpy() is not supported for tensor subclasses.`

**Arc B580**

Eager 1027.93 ms, tuned 811.82 ms, speedup 1.27x, selected depth 0, tuning took 21.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 5 | 811.82 | 1.27x | selected |
| 1 | 30 | 911.32 | 1.13x |  |
| 2 | 95 | 1125.83 | 0.91x |  |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `vae.decoder` | 52.845 | 0.99x | 1.08x | **1.32x** | 1.00x |
| `unet` | 44.668 | 1.00x | 0.90x | **1.26x** | 1.00x |
| `safety_checker` | 8.216 | failed | **1.39x** | failed | 1.00x |
| `text_encoder` | 3.816 | **3.68x** | 1.48x | 2.39x | 1.00x |
| `vae.post_quant_conv` | 0.065 | **1.55x** | 0.64x | 0.54x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: level_zero backend failed with error: 72 (UR_RESULT_ERROR_GRAPH_CAPTURE_UNSUPPORTED)`
- OpenVINO failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: .numpy() is not supported for tensor subclasses.`

### sd15-768

Text to image. `stable-diffusion-v1-5/stable-diffusion-v1-5`, 768x768, 20 steps, batch size 1, float16.

**Arc Pro B70**

Eager 1933.25 ms, tuned 1716.24 ms, speedup 1.13x, selected depth 0, tuning took 16.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 5 | 1716.24 | 1.13x | selected |
| 1 | 30 | 1804.48 | 1.07x |  |
| 2 | 95 | 1958.47 | 0.99x |  |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `vae.decoder` | 87.312 | 0.99x | 1.07x | **1.21x** | 1.00x |
| `unet` | 85.896 | 0.99x | 0.95x | **1.12x** | 1.00x |
| `safety_checker` | 6.305 | failed | **1.40x** | failed | 1.00x |
| `text_encoder` | 2.992 | **3.32x** | 1.61x | 1.69x | 1.00x |
| `vae.post_quant_conv` | 0.043 | **1.10x** | 0.55x | 0.42x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: level_zero backend failed with error: 72 (UR_RESULT_ERROR_GRAPH_CAPTURE_UNSUPPORTED)`
- OpenVINO failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: .numpy() is not supported for tensor subclasses.`

**Arc B580**

Eager 2672.68 ms, tuned 2388.38 ms, speedup 1.12x, selected depth 0, tuning took 24.5 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 5 | 2388.38 | 1.12x | selected |
| 1 | 30 | 2498.19 | 1.07x |  |
| 2 | 95 | 2679.24 | 1.00x |  |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `vae.decoder` | 126.362 | 1.00x | 1.11x | **1.34x** | 1.00x |
| `unet` | 118.708 | 0.98x | 0.99x | **1.11x** | 1.00x |
| `safety_checker` | 7.586 | failed | **1.26x** | failed | 1.00x |
| `text_encoder` | 3.711 | **3.60x** | 1.55x | 2.30x | 1.00x |
| `vae.post_quant_conv` | 0.059 | **1.36x** | 0.60x | 0.46x | 1.00x |

</details>

Backend failures during tuning, at any depth:

- XPU graph failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: level_zero backend failed with error: 72 (UR_RESULT_ERROR_GRAPH_CAPTURE_UNSUPPORTED)`
- OpenVINO failed on 1 of 117 tuned modules (`safety_checker`): `RuntimeError: .numpy() is not supported for tensor subclasses.`

### sdxl-1024

Text to image. `stabilityai/stable-diffusion-xl-base-1.0`, 1024x1024, 20 steps, batch size 1, float16.

**Arc Pro B70**

Eager 4300.49 ms, tuned 4025.83 ms, speedup 1.07x, selected depth 0, tuning took 19.6 min.

| Depth | Modules | Latency (ms) | Speedup | Status |
|---|---|---|---|---|
| 0 | 5 | 4025.83 | 1.07x | selected |
| 1 | 30 | 4098.50 | 1.05x |  |
| 2 | 86 | 4244.63 | 1.01x |  |

<details>
<summary>Backends on the 5 modules of the selected cut (5 slowest in eager shown)</summary>

Throughput of every backend relative to eager, from the profiling of the tune strategy. The selected backend is in bold.

| Module | Eager call (ms) | XPU graph | Inductor | OpenVINO | Eager |
|---|---|---|---|---|---|
| `unet` | 172.427 | 1.00x | 1.02x | **1.08x** | 1.00x |
| `text_encoder_2` | 7.608 | **1.94x** | 1.52x | 1.17x | 1.00x |
| `text_encoder` | 3.289 | **3.51x** | 1.64x | 1.72x | 1.00x |
| `vae.decoder` | - | - | - | - | - |
| `vae.post_quant_conv` | - | - | - | - | - |

</details>

**Arc B580**

The case failed: `DeviceFailedError: The XPU runtime failed: level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST) Torch Tweak stops, because the next work on this device can hang the process. Start a new process. After an out-of-memory error, also lower the batch sizes or tune fewer modules at once.`
<!-- END details -->
