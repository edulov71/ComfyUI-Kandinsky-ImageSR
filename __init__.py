"""LVNodes/ComfyUI-Kandinsky-ImageSR: Kandinsky ImageSR 2.0 (kandinskylab's one-step image upscaler) in PyTorch, inside
ComfyUI: the pruned Kandinsky-ImageSR-2.0-Prune-2.7B or the official 4.5B model, x1 (native-resolution enhancement), x2 or x4.

Two nodes. Kandinsky ImageSR Model loads the transformer from models/diffusion_models: a single .safetensors file
(Kandinsky-ImageSR-2.0-Prune-2.7B ships as one) or the official release folder downloaded there. Kandinsky ImageSR Upscale
runs it with FLUX.1's VAE (ae.safetensors from Load VAE): the picture is cut into tiles, each enlarged bicubically to
1024 px, encoded, corrected by one transformer pass and decoded, and the tiles are blended back (ksr_torch.py). The
transformer is handed to ComfyUI's model management like its own upscale models, so it moves to the GPU when it runs and
is unloaded when another model needs the room.
"""
import os
import time

import torch

import comfy.model_management as mm
import comfy.model_patcher
import comfy.utils
import folder_paths

from . import ksr_torch as K

FOLDER = "diffusion_models"
DEFAULT_FILE = "kandinsky_imagesr_2.0_2.7B.safetensors"
KANDINSKY_SR = "KANDINSKY_SR"
CATEGORY = "image/upscaling/Kandinsky ImageSR"
#: what one transformer pass on a 1024 x 1024 tile needs beside its weights: measured on an RTX 2060 with the int8
# file (KSR_TIMING=1: peak allocation 2.54 GiB with 2.10 GiB of weights, so ~0.45 GiB of activations and attention),
# tripled for margin; a bigger number does not buy safety here, it buys a VAE eviction on every step call
STEP_MEMORY = 3 * 1024 ** 3 // 2
#: caps on the VAE's own per-call reservations, for exactly one model tile (ComfyUI's formulas ask 1767 B/px of a
# 1024^2 image for encode = 3.49 GiB and 4.25 GiB for decode - paper demands that on a 6 GB card always exceed what
# is free beside the transformer, so free_memory() evicts the transformer on every VAE call; the tile's real working
# set fits with room to spare, so the node caps the demands during a run and ComfyUI's own OOM-retry covers a
# underestimate on an unusual card)
VAE_MEM_ENCODE = int(1.30 * 1024 ** 3)
VAE_MEM_DECODE = int(1.85 * 1024 ** 3)
_HEADERS = {}        # path -> ((size, mtime), is a transformer file)
_LOADED = {}         # (path, stamp, precision) -> KandinskySRModel; only the last one is kept


def _intermediate_dtype():
    """the dtype ComfyUI passes images between nodes in (a newer ComfyUI's setting); float32 in one without it"""
    f = getattr(mm, "intermediate_dtype", None)
    return f() if callable(f) else torch.float32


def _stamp(path):
    st = os.stat(path)
    return st.st_size, st.st_mtime_ns


def _is_transformer_file(path):
    try:
        stamp = _stamp(path)
    except OSError:
        return False
    hit = _HEADERS.get(path)
    if hit is None or hit[0] != stamp:
        hit = (stamp, K.is_transformer_file(path))
        _HEADERS[path] = hit
    return hit[1]


def _release_folders():
    """official release folders (or their transformer folders) inside models/diffusion_models, as 'name/'"""
    out = []
    for base in folder_paths.get_folder_paths(FOLDER):
        if not os.path.isdir(base):
            continue
        for root, dirs, _files in os.walk(base, followlinks=True):
            depth = os.path.relpath(root, base).count(os.sep)
            dirs[:] = sorted(d for d in dirs if not d.startswith(".")) if depth < 2 else []
            if root == base:
                continue
            if K.release_transformer_dir(root) and os.path.basename(root) != "transformer":
                out.append(os.path.relpath(root, base).replace(os.sep, "/") + "/")
                dirs[:] = []
    return out


def _choices():
    files = [n for n in folder_paths.get_filename_list(FOLDER)
             if n.endswith(".safetensors") and _is_transformer_file(folder_paths.get_full_path(FOLDER, n) or "")]
    names = sorted(set(files)) + sorted(set(_release_folders()))
    return names or [DEFAULT_FILE]


def _resolve(name):
    if name.endswith("/"):
        for base in folder_paths.get_folder_paths(FOLDER):
            path = os.path.join(base, name.rstrip("/"))
            if os.path.isdir(path) and K.release_transformer_dir(path):
                return path
    else:
        path = folder_paths.get_full_path(FOLDER, name)
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(f"Kandinsky ImageSR: '{name}' is not in ComfyUI/models/{FOLDER}. Put "
                            f"{DEFAULT_FILE} there (or the official Kandinsky-ImageSR-2.0 folder).")


class KandinskySRModel:
    """what Kandinsky ImageSR Model hands to the upscaler: the transformer inside ComfyUI's model patcher"""

    def __init__(self, transformer, name, precision):
        self.transformer = transformer
        self.name, self.precision = name, precision
        self.baked = transformer.baked
        cfg = transformer.cfg
        self.tile = int(cfg.get("baked_latent_size", K.TILE // 8)) * 8
        # the classic patcher: ComfyUI's dynamic VRAM (v0.16 on) cannot stream a model of plain torch layers and copies all
        # of it to the GPU again at every load call, one per tile (twice the time a tile on an RTX 4090; the same pixels).
        # KSR_PATCHER=core gives the transformer to ComfyUI's default patcher instead (to compare)
        if os.environ.get("KSR_PATCHER", "classic") == "core":
            patcher_cls = getattr(comfy.model_patcher, "CoreModelPatcher", comfy.model_patcher.ModelPatcher)
        else:
            patcher_cls = comfy.model_patcher.ModelPatcher
        self.patcher = patcher_cls(transformer, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device())
        heads = sorted({inner // sum(transformer.axes) for inner, _ in transformer.block_dims})
        ffs = sorted({ff for _, ff in transformer.block_dims})
        # a quantized layer's int8 / fp8 weight is a parameter too; its scales are not weights
        n = sum(p.numel() for name, p in transformer.named_parameters() if not name.endswith(".weight_scale"))
        q = getattr(transformer, "quantized", {}) or {}
        impl = getattr(transformer, "quant_impl", {}) or {}
        checks = getattr(transformer, "quant_checks", {}) or {}

        def qdesc(fmt, count):
            chk = checks.get(fmt)
            if impl.get(fmt) == "comfy":
                how = f"ComfyUI's quantized kernels, checked: {chk:.1%} off the stored weights"
            else:
                why = f"{chk:.1%} off in ComfyUI's check" if isinstance(chk, float) else (chk or "")
                how = "this node's own layers" + (f"; {why}" if why else "")
            return f", {fmt} in {count} layers ({how})"
        qtxt = "".join(qdesc(fmt, c) for fmt, c in sorted(q.items()))
        resid = f", residual {str(transformer.residual_dtype).split('.')[-1]}" if transformer.compute_dtype == torch.float16 else ""
        self.summary = (f"{len(transformer.block_dims)} blocks, {'/'.join(map(str, heads))} heads, feed-forward "
                        f"{'/'.join(map(str, ffs))}, {n / 1e9:.2f} B weights in the blocks and layers, {precision}{resid}{qtxt}")


class LVKandinskySRModel:
    CATEGORY = CATEGORY
    RETURN_TYPES = (KANDINSKY_SR,)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = ("Loads Kandinsky ImageSR 2.0's transformer from models/diffusion_models: "
                   "kandinsky_imagesr_2.0_2.7B.safetensors (the pruned 2.7B: 12 of 20 heads and half the feed-forward "
                   "in every block, healed by distillation) or the official release folder (4.5B). The modulation "
                   "layers are folded into per-timestep tables at load.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transformer": (_choices(), {"tooltip": "A Kandinsky ImageSR transformer in ComfyUI/models/"
                                "diffusion_models: kandinsky_imagesr_2.0_2.7B.safetensors, or the official "
                                "kandinskylab/Kandinsky-ImageSR-2.0 folder downloaded there (listed as its folder name)."}),
                "precision": (list(K.DTYPES), {"default": "float16", "tooltip": "bfloat16: the release's own "
                              "precision (recommended). float16: for GPUs without bfloat16; the residual stream stays "
                              "float32. float32: exact but slow and twice the memory."}),
            },
            "optional": {
                "residual_dtype": (["float32", "float16"], {"default": "float32", "tooltip":
                              "Only under float16 precision: the dtype of the residual stream through the 50 blocks. "
                              "float32 is the reference's numerics. Measured on an RTX 2060 with the int8 file: "
                              "float16 changes nothing in speed (the pass is GEMM-bound; 4 alternating pairs, "
                              "noise-level ±4%) and stays within 56 dB PSNR, max 14/255 a pixel, no overflows: "
                              "keep float32 unless a future card makes the stream traffic matter."}),
            },
        }

    def load(self, transformer, precision="bfloat16", residual_dtype="float32"):
        path = _resolve(transformer)
        key = (path, _stamp(path) if os.path.isfile(path) else None, precision, residual_dtype)
        if key not in _LOADED:
            _LOADED.clear()
            model = KandinskySRModel(K.load_transformer(path, precision, check_device=mm.get_torch_device(),
                                                        residual=residual_dtype),
                                     transformer, precision)
            print(f"[Kandinsky ImageSR] {transformer}: {model.summary}", flush=True)
            _LOADED[key] = model
        return (_LOADED[key],)


class LVKandinskySRUpscale:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    DESCRIPTION = ("Enhances an image at its own size (x1) or upscales it x2 or x4 with Kandinsky ImageSR 2.0, one "
                   "transformer pass a tile: the picture "
                   "is cut into tiles, each enlarged to 1024 px, encoded by FLUX.1's VAE, corrected and decoded, and "
                   "the tiles are blended. Deterministic: the same input gives the same output.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (KANDINSKY_SR, {"tooltip": "From Kandinsky ImageSR Model."}),
                "vae": ("VAE", {"tooltip": "FLUX.1's VAE (ae.safetensors, from Load VAE): the model works in its "
                                "latent space. FLUX.2's VAE does not fit."}),
                "image": ("IMAGE",),
                "upscale_by": ("INT", {"default": 2, "min": 1, "max": 4, "step": 1, "tooltip": "1 = enhance at the "
                               "same size (x1: the 2.7B of this release and the official release of 28 Nov 2026 or "
                               "later), 2 or 4 = upscale. 3 is not one of the model's factors."}),
                "creativity": ("INT", {"default": 4, "min": 0, "max": 8, "tooltip": "How much the model redraws (the "
                               "timestep of its pass). 4 = the release's default (t 0.05 at x1, 0.15 at x2, 0.244 at x4). x1: 0.005, "
                               "0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118. x2: 0.07, "
                               "0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30. x4: 0.17, 0.1885, 0.207, 0.2255, "
                               "0.244, 0.278, 0.312, 0.346, 0.38. Lower keeps closer to the input, higher invents more "
                               "detail."}),
            },
            "optional": {
                "band_px": ("INT", {"default": K.BAND_PX, "min": 8, "max": 512, "step": 8, "tooltip":
                            "Width of the blend band between neighbouring tiles, in output pixels (multiples of 8). "
                            "Wider hides tile disagreement better; narrower means fewer tiles and a faster run."}),
            },
        }

    def upscale(self, model, vae, image, upscale_by, creativity, band_px=K.BAND_PX, vae_tile=None):
        # vae_tile is gone: the picture arrives at the VAE in the model's own tiles already (1024 px, exactly what
        # the transformer is baked for) and passes untiled through it - sub-tiling would only triple the VAE's work
        # (ComfyUI's tiler averages three tile scales) while, with the reservation caps below, nothing needs evicting
        # anymore; the keyword stays so older saved workflows still bind positionally
        factor = int(upscale_by)
        band_px = max(8, 8 * round(int(band_px) / 8))
        if factor not in K.FACTORS:
            raise ValueError(f"Kandinsky ImageSR: upscale_by is 1, 2 or 4, got {upscale_by}")
        t = K.resolve_t(factor, creativity, model.baked)
        if int(getattr(vae, "latent_channels", 16)) != 16:
            raise ValueError("Kandinsky ImageSR works in FLUX.1's latent space: load FLUX.1's VAE (ae.safetensors) "
                             f"in Load VAE (this one has {vae.latent_channels} latent channels).")
        alpha = None
        if image.shape[-1] == 4:
            alpha, image = image[..., 3:4], image[..., :3]
        frames, height, width = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        n_tiles = K.count_tiles(height, width, factor, model.tile, band_px=band_px)
        bar = comfy.utils.ProgressBar(frames * n_tiles)
        patcher = model.patcher
        mm.load_models_gpu([patcher, vae.patcher], memory_required=STEP_MEMORY + VAE_MEM_DECODE,
                           force_full_load=True)   # both resident up front; the capped VAE calls below no longer evict
        ti = torch.tensor([K.t_index(t, model.baked)], dtype=torch.long)

        # residency probe: a line every time the transformer's weights change sides of the PCIe bus. With the VAE
        # reservations capped for the duration of the run it must print exactly one line here (-> cuda:0) and never
        # again until another model of the workflow needs the room; a cuda:0/cpu alternation per tile means some
        # other reservation on this machine still outbids the caps below - raise them, they are conservative
        _seen = {"dev": None}

        def _residency_note():
            dev = str(next(patcher.model.parameters()).device)
            if dev != _seen["dev"]:
                print(f"[Kandinsky ImageSR] transformer weights -> {dev}", flush=True)
                _seen["dev"] = dev

        # the VAE wrapper asks ComfyUI's memory manager for its formula's bytes per call and the manager evicts any
        # model that is not in the call's own list to satisfy it - for one 1024 px tile that is a 3.49/4.25 GiB paper
        # demand a 6 GB card cannot report beside the transformer, so every encode and decode used to dump the
        # weights to RAM. During this run only, cap those two formulas at the tile's measured working set: the real
        # peak of a full-size VAE pass over one 1024 px tile stays far under the cap, and if some card says otherwise
        # the VAE's own OOM fallback (tiled retry) still catches it
        orig_mem = (vae.memory_used_encode, vae.memory_used_decode)
        vae.memory_used_encode = lambda shape, dtype, _o=orig_mem[0]: min(_o(shape, dtype), VAE_MEM_ENCODE)
        vae.memory_used_decode = lambda shape, dtype, _o=orig_mem[1]: min(_o(shape, dtype), VAE_MEM_DECODE)

        def encode(px):
            mm.throw_exception_if_processing_interrupted()
            _residency_note()
            return vae.encode(px).float() * K.VAE_SCALE

        def step(z):
            _residency_note()
            mm.load_models_gpu([patcher], memory_required=STEP_MEMORY, force_full_load=True)   # kept loaded: a no-op
            device = patcher.load_device
            with torch.inference_mode():
                return patcher.model(z.to(device, torch.float32), ti.to(device)).float()

        def decode(z):
            _residency_note()
            return vae.decode(z / K.VAE_SCALE)

        device = patcher.load_device
        cuda = getattr(device, "type", "") == "cuda"
        # KSR_TIMING=1: the time of the VAE's encode, the transformer and the VAE's decode, each synchronized (a little
        # slower overall; off by default)
        timing = cuda and os.environ.get("KSR_TIMING", "0") not in ("", "0")
        spent = {"encode": 0.0, "transformer": 0.0, "decode": 0.0}

        def timed(name, fn):
            if not timing:
                return fn

            def run(x):
                torch.cuda.synchronize(device)
                t1 = time.perf_counter()
                y = fn(x)
                torch.cuda.synchronize(device)
                spent[name] += time.perf_counter() - t1
                return y
            return run

        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        K.Q.reset_paths()
        t0 = time.perf_counter()
        try:
            out = K.upscale_frames(image, factor, t, timed("transformer", step), timed("encode", encode),
                                   timed("decode", decode), tile=model.tile, band_px=band_px,
                                   on_tile=lambda: bar.update(1))
        finally:
            vae.memory_used_encode, vae.memory_used_decode = orig_mem
        out = out.to(mm.intermediate_device(), _intermediate_dtype())
        if cuda:
            torch.cuda.synchronize(device)
        dt, n = time.perf_counter() - t0, frames * n_tiles
        peak = f", peak {torch.cuda.max_memory_allocated(device) / 1024 ** 3:.2f} GiB allocated" if cuda else ""
        split = ""
        if timing:
            split = " [" + ", ".join(f"{k} {v / max(n, 1):.3f}" for k, v in spent.items()) + \
                    f", the rest {(dt - sum(spent.values())) / max(n, 1):.3f} s a tile]"
        print(f"[Kandinsky ImageSR] {model.name} x{factor} t {t:g}: {width}x{height} -> {out.shape[2]}x{out.shape[1]}, "
              f"{n} tile(s) in {dt:.1f} s ({dt / max(n, 1):.2f} s a tile){peak}{split}", flush=True)
        if "node" in (getattr(model.transformer, "quant_impl", None) or {}).values():  # the node's own layers' paths
            print(f"[Kandinsky ImageSR] {K.Q.path_report()}", flush=True)
        if alpha is not None:
            a = comfy.utils.common_upscale(alpha.movedim(-1, 1).float(), out.shape[2], out.shape[1], "bilinear",
                                           "disabled")
            out = torch.cat((out, a.movedim(1, -1).to(out)), dim=-1)
        return (out,)


NODE_CLASS_MAPPINGS = {"LVKandinskySRModel": LVKandinskySRModel, "LVKandinskySRUpscale": LVKandinskySRUpscale}
NODE_DISPLAY_NAME_MAPPINGS = {"LVKandinskySRModel": "Kandinsky ImageSR Model",
                              "LVKandinskySRUpscale": "Kandinsky ImageSR Upscale"}
