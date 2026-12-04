# Changes against upstream

Base: the LVNodes `ComfyUI-Kandinsky-ImageSR` release of 30 November 2026, before the dynamic-VRAM hybrid loader
commit. Upstream lives at
[huggingface.co/lvladikov/ComfyUI-Nodes-and-Workflows](https://huggingface.co/lvladikov/ComfyUI-Nodes-and-Workflows/tree/main/LVNodes/ComfyUI-Kandinsky-ImageSR).
Node names, inputs and outputs are unchanged, so existing workflows load as they are, with one exception noted below.

## Memory policy

- `STEP_MEMORY` 3 GiB to 1.5 GiB, based on a measured peak allocation of 2.54 GiB for a whole tile with the int8 file
  on an RTX 2060. The comment in the source records the measurement.
- New `VAE_MEM_ENCODE` (1.30 GiB) and `VAE_MEM_DECODE` (1.85 GiB). During a run the node wraps
  `vae.memory_used_encode` and `vae.memory_used_decode` so they return at most these values, and restores the original
  bound methods in a `finally`. This stops ComfyUI's `free_memory()` from evicting the transformer to satisfy a
  reservation larger than the tile's actual working set.
- `mm.load_models_gpu([patcher, vae.patcher], ...)` at the start of a run, so both models are resident before the first
  tile. The old code loaded only the transformer, then watched the VAE evict it.
- Residency probe: `_residency_note()` prints `[Kandinsky ImageSR] transformer weights -> <device>` whenever the
  transformer's first parameter changes device. One line per run is expected.

## Pipeline

- `ksr_torch.upscale_frames()` replaces the per-frame `upscale_image()` loop inside the node. The tile grid is built
  once for the batch, and each tile runs enlarge, encode, step, decode, blend back to back.
- The three-stage wave split (encode all, step all, decode all) and its `z` / `v` double buffers are removed. With the
  reservation caps in place the split bought nothing and doubled the live latents.
- `upscale_image()` remains as a thin single-image wrapper around `upscale_frames()`.
- The `vae_tile` widget is removed. The keyword is still accepted, and ignored, so workflows saved with a positional
  or keyword value do not fail to bind. The VAE now sees exactly one 1024 px model tile. ComfyUI's tiled decode
  averages three tile scales, so this also removes a 3x decode cost.

## Precision

- `load_transformer(..., residual="float32")` and an optional `residual_dtype` widget on the model loader, effective
  only under float16 precision. `float32` keeps the reference numerics; `float16` halves residual stream traffic. On
  the 2060 the speed difference was noise-level, so float32 is the default.
- The model summary line now reports the residual dtype when float16 is selected.

## int8 / quantization

- `quant.py`: in `int8_convrot` fallback with fp16 compute on CUDA compute capability 7.0 or newer, the raw int8 codes
  are rotated instead of dequantized to fp16 and then multiplied. `(q * s) @ R.T == (q @ R.T) * s` because the scale is
  per output row, so the result is unchanged while eager traffic drops from 27 to 11 bytes per parameter. This path
  only runs when ComfyUI's own int8 kernels are unavailable; the load-time agreement check against ComfyUI's kernels
  is untouched.

## Not changed

- Model loading formats, tile geometry, Hanning blending, the VAE scale, the timestep tables, node names and sockets.
- No streaming path. Upstream's later hybrid loader is intentionally not merged; see the README section "What this
  fork does not do".