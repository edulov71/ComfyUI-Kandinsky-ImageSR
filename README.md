# ComfyUI-Kandinsky-ImageSR

[Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) inside ComfyUI: a one-step image
upscaler at x1 (enhancement at the same size), x2 or x4, running the pruned 2.7B model or the official 4.5B one, on
NVIDIA CUDA, Apple MPS or the CPU.

This is a fork of [Lachezar Vladikov's LVNodes PyTorch port](https://huggingface.co/lvladikov/ComfyUI-Nodes-and-Workflows/tree/main/LVNodes/ComfyUI-Kandinsky-ImageSR).
The nodes, the model support and the picture quality are his work. What changed here is the memory policy, because on a
card with little free memory the original spent most of its time moving weights across the bus instead of processing
tiles.

## Why this fork exists

Before every VAE call, ComfyUI's VAE wrapper asks the memory manager to reserve a fixed amount of memory. That amount
comes from a formula written for the worst case, and on a small card it is larger than what can actually be free while
the transformer is sitting on the GPU. The manager does the only thing it can: it evicts the transformer, runs the VAE,
then brings the transformer back. The card was never full. The accounting was pessimistic, and the model paid for it in
transfers.

This fork makes the accounting match the work instead of making the model travel:

- **Both models stay resident.** The transformer and the VAE are loaded together at the start of a run, and the node
  keeps them there.
- **The VAE's per-call reservations are capped for the duration of the run**, then restored in a `finally`. The cap is a
  conservative estimate of what one tile actually needs, not the formula's worst case. ComfyUI's own out-of-memory
  retry remains the safety net if a card disagrees.
- **One pass per tile.** A tile is cropped, enlarged bicubically to the size the transformer expects, encoded into
  FLUX.1's latent space, corrected by one transformer pass, decoded back to pixels, and blended into the output canvas.
  The blend is a flat-top window: pixels away from a seam keep weight one, and only a band of `band_px` output pixels
  along each shared edge gets a raised-cosine feather. The next tile starts after that one is blended. The old code
  split the run into encode-all, step-all and decode-all stages and kept double buffers for every tile; with the
  reservations capped, that staging bought nothing.
- **`vae_tile` is retired.** The VAE now works on exactly one model tile at a time. ComfyUI's internal tiled decode
  repeats the work at several scales, which cost more than it saved. The keyword is still accepted and ignored, so
  existing workflows keep loading.

The effect on a small card is that a run becomes a sequence of tile computations instead of a sequence of weight
transfers. It runs much faster, and it uses the memory it has instead of the memory a formula asked for. The model, the
correction step and the tile geometry are untouched.

## Blending: why the widget is not `overlap`

Upstream blends tiles with Hann windows and exposes an `overlap` fraction. A Hann window only sums to a constant when
consecutive windows are shifted by half their width. At any other fraction the sum ripples, and that ripple shows up as
periodic banding along the seams. So the mathematically correct Hann setting is the expensive one: half-tile overlap
in each axis, several times more tiles than a narrow seam needs.

This fork uses a flat-top window instead. Weight is one across the tile and falls to zero only inside a `band_px` strip
at each seam, with the neighbouring tile rising by the same profile. The weights sum to one by construction, the
interior is never recomputed, and tiles overlap by the width of the band rather than by half a tile. Same continuity
at the seams, far less work.

## What else is different

- **A smaller `STEP_MEMORY`.** The old value was a large blanket margin, and an inflated reservation causes exactly the
  eviction it was meant to prevent. The new value is based on measured working set.
- **`upscale_frames()`.** A batch of images is processed in one pass, with the tile grid built once.
- **A residency probe.** The console prints a line every time the transformer's weights change device. One line at the
  start is the healthy case. A line per tile means some other node or program is still outbidding the caps, and now you
  can see it instead of guessing from a VRAM graph.
- **A cheaper int8 fallback.** When ComfyUI's own int8 kernels are unavailable, the fallback rotates the raw codes and
  keeps the matrix multiply in fp16, so it moves fewer bytes per parameter without changing the result.
- **`residual_dtype`.** Optional, only under float16 precision: keep the residual stream in float32 (default, the
  reference numerics) or try float16. On the reference card the speed difference was noise, so float32 stays the
  default.

## What this fork does not do

It does not stream the transformer. Upstream has since added a dynamic-VRAM hybrid loader that chooses between keeping
and streaming at load time. That is a good answer when the model genuinely does not fit. This fork takes the other
road: make the fit real, and keep both models on the card. If your GPU cannot hold the transformer, the VAE and one
tile even after the caps, upstream's streaming path is the better fit for you, and ComfyUI's out-of-memory retry here
will be a fallback rather than a plan.

## Nodes

| Node | What it does |
|---|---|
| **Kandinsky ImageSR Model** (`LVKandinskySRModel`) | Loads the transformer from `models/diffusion_models`: a single `.safetensors` file, or the official release folder placed there (listed by folder name). Precision: bfloat16 (default), float16 (for GPUs without bfloat16) or float32. Under float16, an optional `residual_dtype` controls the residual stream. |
| **Kandinsky ImageSR Upscale** (`LVKandinskySRUpscale`) | The model, FLUX.1's VAE (from Load VAE) and an image or batch. `upscale_by` 1, 2 or 4; `creativity` 0 to 8 (4 is the release default); `band_px`, the width in output pixels of the seam blend band (64 by default, a multiple of 8). Returns the IMAGE at 1x, 2x or 4x. |

The picture is cut into overlapping tiles. Each tile is enlarged to the transformer's working size, encoded by
FLUX.1's VAE, corrected by one transformer pass and decoded. The tiles are combined with a flat-top window: weight one
across the tile, with a raised-cosine feather only inside the `band_px` band along each seam, so pixels that no seam
touches are not altered at all. There is no seed and no noise, so the same input gives the same output.

## Install

No pip packages beyond what ComfyUI already ships (torch, numpy, safetensors).

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/edulov71/ComfyUI-Kandinsky-ImageSR
```

Restart ComfyUI. The nodes appear under `image/upscaling/Kandinsky ImageSR`.

If you already use LVNodes, do not install this next to it. Pick one, they register the same node names.

## Model files

Put one of these in `ComfyUI/models/diffusion_models/`:

- `kandinsky_imagesr_2.0_2.7B.safetensors`, the pruned 2.7B model, or
- `kandinsky_imagesr_2.0_2.7B_int8_convrot.safetensors`, the same model with its block layers in int8, which is
  smaller and fits smaller cards, or
- the official 4.5B release: download [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
  into `ComfyUI/models/diffusion_models/Kandinsky-ImageSR-2.0/` and pick `Kandinsky-ImageSR-2.0/` in the loader.

And FLUX.1's VAE in `ComfyUI/models/vae/`:

- `ae.safetensors` from [Comfy-Org's copy](https://huggingface.co/Comfy-Org/z_image_turbo/blob/main/split_files/vae/ae.safetensors),
  byte-identical to the gated original in `black-forest-labs/FLUX.1-schnell` (Apache-2.0). FLUX.2's VAE does not fit.

The int8 file runs on ComfyUI's own int8 kernels from v0.27 on, after checking at load that they reproduce the stored
weights. On older builds, or a GPU without those kernels, the node dequantizes per call and keeps the memory saving.
On Apple MPS use the full file: there is no int8 product there.

## Workflow compatibility

Graphs are otherwise identical to upstream: same nodes, same sockets, same model inputs. The one difference is the
blend widget, `band_px` in pixels instead of `overlap` as a fraction. When loading an upstream graph, set `band_px` to
64, the default, and the rest runs as before. No example JSON is bundled, because there is nothing else to change.

## Compatibility

Tested on ComfyUI 0.47 with an NVIDIA RTX 2060. The nodes run on releases before v0.18 as well. Files in ComfyUI's
`fp8_scaled` format load too.

## Credits and license

MIT. The PyTorch port and the ComfyUI nodes are Lachezar Vladikov's, built on kandinskylab's MIT-licensed
[kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr). The model weights are MIT. FLUX.1's VAE is
Apache-2.0. The changes in this fork are released under the same MIT license. See `LICENSE` and `CHANGES.md`.

If something looks wrong, open an issue with the console lines around `[Kandinsky ImageSR] transformer weights ->`.
That single line usually says whether the problem is the node or the memory plan of the whole workflow.