# Changes against upstream

Base: the LVNodes `ComfyUI-Kandinsky-ImageSR` release of 30 November 2026, before the dynamic-VRAM hybrid loader
commit. Upstream lives at
[huggingface.co/lvladikov/ComfyUI-Nodes-and-Workflows](https://huggingface.co/lvladikov/ComfyUI-Nodes-and-Workflows/tree/main/LVNodes/ComfyUI-Kandinsky-ImageSR).
Node names, inputs and outputs are unchanged, so existing workflows load as they are, with one exception noted below.

## Memory policy

- `STEP_MEMORY` is reduced from a large blanket margin to a figure based on the measured working set of one tile. An
  inflated reservation causes the eviction it is meant to prevent.
- New `VAE_MEM_ENCODE` and `VAE_MEM_DECODE`. During a run the node wraps `vae.memory_used_encode` and
  `vae.memory_used_decode` so they return at most these conservative per-tile figures, and restores the original bound
  methods in a `finally`. This stops ComfyUI's `free_memory()` from evicting the transformer to satisfy a reservation
  larger than the tile's actual working set.
- `mm.load_models_gpu([patcher, vae.patcher], ...)` at the start of a run, so both models are resident before the first
  tile. The old code loaded only the transformer, then let the VAE evict it.
- Residency probe: `_residency_note()` prints `[Kandinsky ImageSR] transformer weights -> <device>` whenever the
  transformer's first parameter changes device. One line per run is expected.

## Pipeline

- `ksr_torch.upscale_frames()` replaces the per-frame `upscale_image()` loop inside the node. The tile grid is built
  once for the batch, and each tile runs crop, enlarge, encode, step, decode and blend back to back.
- The three-stage wave split (encode all, step all, decode all) and its per-tile double buffers are removed. With the
  reservation caps in place the split bought nothing and kept more latents alive than needed.
- `upscale_image()` remains as a thin single-image wrapper around `upscale_frames()`.
- The progress bar lives inside `upscale_frames()` now: it owns the tile grid, so it counts its own tiles and reports
  `n_tiles` back to the node alongside the image. The separate `count_tiles()` pre-pass, the `on_tile` callback and two
  debug prints (`KSR quant:`, `KSR paths:`) are gone; the bar and the model no longer disagree about the tile count.
- The `vae_tile` widget is removed. The keyword is still accepted, and ignored, so workflows saved with a positional or
  keyword value do not fail to bind. The VAE now works on exactly one model tile at a time. ComfyUI's tiled decode
  repeats the work at several scales, so this also removes that overhead.
- The blend widget is `band_px` in output pixels, not upstream's `overlap` fraction. A Hann window only sums to a
  constant at half-tile hops; any other fraction leaves a periodic ripple, so exact Hann blending costs several times
  the tiles. The flat-top window feathers only a `band_px` strip at every seam and sums to one by construction.

## Precision

- `load_transformer(..., residual="float32")` and an optional `residual_dtype` widget on the model loader, effective
  only under float16 precision. `float32` keeps the reference numerics; `float16` reduces residual stream traffic. On
  the reference card there was no clear speed benefit, so float32 is the default.
- The model summary line now reports the residual dtype when float16 is selected.

## int8 / quantization

- `quant.py`: in the `int8_convrot` fallback with fp16 compute on CUDA compute capability 7.0 or newer, the raw int8
  codes are rotated instead of dequantized to fp16 and then multiplied. `(q * s) @ R.T == (q @ R.T) * s` because the
  scale is per output row, so the result is unchanged while the fallback moves fewer bytes per parameter. This path
  only runs when ComfyUI's own int8 kernels are unavailable; the load-time agreement check against ComfyUI's kernels
  is untouched.

## Not changed

- Model loading formats, tile geometry, the flat-top seam-band window and its `band_px`, the VAE scale, the
timestep tables, node names and sockets.
- No streaming path. Upstream's later hybrid loader is intentionally not merged; see the README section "What this
  fork does not do".