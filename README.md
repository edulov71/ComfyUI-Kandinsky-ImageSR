# ComfyUI-Kandinsky-ImageSR

[Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) inside ComfyUI: a one-step image
upscaler at x1 (enhancement at the same size), x2 or x4, running the pruned 2.7B model or the official 4.5B one, on
NVIDIA CUDA, Apple MPS or the CPU.

This is a fork of [Lachezar Vladikov's LVNodes PyTorch port](https://huggingface.co/lvladikov/ComfyUI-Nodes-and-Workflows/tree/main/LVNodes/ComfyUI-Kandinsky-ImageSR).
The nodes, the model support and the picture quality are his work. What changed here is the memory policy, because on a
6 GB card the original spent most of its time moving weights between PCIe lanes instead of moving pixels.

## Why this fork exists

ComfyUI's VAE wrapper asks its memory manager for a fixed number of bytes before every encode and decode. For one
1024 px tile those formulas demand 3.49 GiB to encode and 4.25 GiB to decode, plus your `--reserve-vram`. A 6 GB card
cannot report that much free memory while a 2.1 GB transformer is sitting on it, so the manager does the only thing it
can: it evicts the transformer, runs the VAE, then loads the transformer back. Every phase change pays a PCIe round
trip, and the card never actually runs out of memory. The real peak for a whole tile, transformer and VAE included,
measures about 2.5 GiB.

This fork makes the numbers honest instead of making the model travel:

- **Both models stay resident.** The transformer and the VAE are loaded together once at the start of a run.
- **The VAE's paper reservations are capped for the duration of the run**, to 1.30 GiB for encode and 1.85 GiB for
  decode, and restored in a `finally`. ComfyUI's own OOM retry is still the safety net if a card disagrees with the cap.
- **One pipeline, not three waves.** Each tile goes enlarge, encode, step, decode, blend, in that order. The old
  encode-all / step-all / decode-all staging and its double buffers are gone.
- **`vae_tile` is retired.** The VAE now sees exactly one 1024 px model tile. ComfyUI's internal tiled decode averages
  three tile scales, which is three times the work; that was most of a 22 s decode.

The result on the machine this fork was built on, a 1248 x 1680 image at x2 (12 tiles, int8 file, RTX 2060 6 GB,
`--reserve-vram 0.35`):

| | original release | this fork |
|---|---|---|
| per tile | ~30.6 s | ~5 s |
| whole job | 366.7 s | ~6x faster |
| transformer crossings of PCIe per run | 4 | 1 |

Same card, same model file, same workflow. Timings come from the node's own clock, not from a stopwatch.

## What else is different

- **`STEP_MEMORY` 3 GiB to 1.5 GiB.** Measured peak allocation with the int8 file was 2.54 GiB, weights included. The
  old figure was a guess with a large margin, and an inflated figure causes exactly the eviction it was meant to prevent.
- **`upscale_frames()`.** A batch of images is processed in one pass, with the tile grid built once.
- **A residency probe.** The console prints a line every time the transformer's weights change device. One line at the
  start is the healthy case. A line per tile means some other node or program is still outbidding the caps, and now you
  can see it instead of guessing from a VRAM graph.
- **A cheaper int8 fallback.** When ComfyUI's own int8 kernels are unavailable, the fallback rotates the raw codes and
  keeps the GEMM in fp16, cutting eager traffic from 27 to 11 bytes per parameter.
- **`residual_dtype`.** Optional, only under float16 precision: keep the residual stream in float32 (default, the
  reference numerics) or try float16. It was an experiment on a 2060 with no measurable speed change; float32 remains
  the sane default.

## What this fork does not do

It does not stream the transformer. Upstream has since added a dynamic-VRAM hybrid loader that chooses between keeping
and streaming at load time. That is a good answer when the model genuinely does not fit. This fork takes the other
road: make the fit real, and keep both models on the card. If your GPU cannot hold the transformer, the VAE and one
tile even after the caps, upstream's streaming path is the better fit for you, and ComfyUI's OOM retry here will be a
fallback rather than a plan.

## Nodes

| Node | What it does |
|---|---|
| **Kandinsky ImageSR Model** (`LVKandinskySRModel`) | Loads the transformer from `models/diffusion_models`: a single `.safetensors` file, or the official release folder placed there (listed by folder name). Precision: bfloat16 (default), float16 (for GPUs without bfloat16) or float32. Under float16, an optional `residual_dtype` controls the residual stream. |
| **Kandinsky ImageSR Upscale** (`LVKandinskySRUpscale`) | The model, FLUX.1's VAE (from Load VAE) and an image or batch. `upscale_by` 1, 2 or 4; `creativity` 0 to 8 (4 is the release default); `overlap` between tiles (0.25 is the release default). Returns the IMAGE at 1x, 2x or 4x. |

The picture is cut into tiles of 512 px (x2) or 256 px (x4) with 25 percent overlap. Each tile is enlarged bicubically
to 1024 px, encoded by FLUX.1's VAE, corrected by one transformer pass and decoded; the tiles are blended with Hanning
windows. There is no seed and no noise, so the same input gives the same output.

## Install

No pip packages beyond what ComfyUI already ships (torch, numpy, safetensors).

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/edulov71/ComfyUI-Kandinsky-ImageSR
```

Restart ComfyUI. The nodes appear under `image/upscaling/Kandinsky ImageSR`.

If you already use LVNodes, do not install this next to it. Pick one, they register the same node names.

## Model files

Put these in `ComfyUI/models/diffusion_models/`:

- `kandinsky_imagesr_2.0_2.7B.safetensors`, the pruned 2.7B model (4.3 GB), or
- `kandinsky_imagesr_2.0_2.7B_int8_convrot.safetensors`, the same model with its 300 block layers in int8 (2.2 GB), or
- the official 4.5B release: download [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
  into `ComfyUI/models/diffusion_models/Kandinsky-ImageSR-2.0/` and pick `Kandinsky-ImageSR-2.0/` in the loader.

And FLUX.1's VAE in `ComfyUI/models/vae/`:

- `ae.safetensors` from [Comfy-Org's copy](https://huggingface.co/Comfy-Org/z_image_turbo/blob/main/split_files/vae/ae.safetensors),
  byte-identical to the gated original in `black-forest-labs/FLUX.1-schnell` (Apache-2.0). FLUX.2's VAE does not fit.

The int8 file runs on ComfyUI's own int8 kernels from v0.27 on, after checking at load that they reproduce the stored
weights. On older builds, or a GPU without those kernels, the node dequantizes per call and keeps the memory saving.
On Apple MPS use the full file: there is no int8 product there.

## Example workflow

`examples/kandinsky_imagesr_2.7B_upscale_image.json`: Load Image, Kandinsky ImageSR Model, Load VAE, Kandinsky ImageSR
Upscale, Save Image. Point the loader at the int8 file to run the smaller variant; everything else stays the same.

## Compatibility

Tested on ComfyUI 0.47 with an RTX 2060 6 GB. The nodes run on releases before v0.18 as well. Files in ComfyUI's
`fp8_scaled` format load too.

## Credits and license

MIT. The PyTorch port and the ComfyUI nodes are Lachezar Vladikov's, built on kandinskylab's MIT-licensed
[kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr). The model weights are MIT. FLUX.1's VAE is
Apache-2.0. The changes in this fork are released under the same MIT license. See `LICENSE` and `CHANGES.md`.

If something looks wrong, open an issue with the console lines around `[Kandinsky ImageSR] transformer weights ->`.
That single line usually says whether the problem is the node or the memory plan of the whole workflow.