"""Kandinsky ImageSR 2.0 in PyTorch, inference only: the baked transformer, its loading and the tiled upscale.

Kandinsky ImageSR 2.0 (kandinskylab, MIT) is a one-step image super-resolution model: a Kandinsky 5 DiT (50 visual blocks,
width 2560, heads of 128 channels, an exact-GELU feed-forward, 2x2 patches, a 3D RoPE on axes of 32 / 48 / 48 channels)
working in FLUX.1's latent space (16 channels, 8x). The release bakes its zero-text conditioning: there is no text tower,
each block carries one cross-attention bias vector per supported timestep, and the time embedding is a table of the 19
timesteps the model supports. This file follows the reference pipeline of github.com/kandinskylab/kandinsky-image-sr
(pipeline.py, baked_transformer.py, tiling.py).

Two kinds of weights load here, both under the release's tensor names:
  * a whole transformer in one .safetensors file, its config in the metadata (format "kandinsky-imagesr-2.0"), such as
    Kandinsky-ImageSR-2.0-Prune-2.7B (every block pruned to 12 of 20 heads and half the feed-forward, then healed);
  * the official release folder (transformer/config.json and its sharded weights), or that transformer/ folder itself.
Each block's attention width and feed-forward width are read off the tensors' shapes, so pruned and full models load the
same way. The modulation layers depend only on the timestep: they are evaluated once at load for the 19 baked timesteps
(float32, as the reference computes them) and only those tables are kept.

Numerics, as the reference: layer norms, modulation and the residual adds in float32; the linear layers and attention
in the compute dtype (bfloat16 by default; float16 keeps the residual stream in float32 for its range; float32 on
request); RoPE in float32 with the rotated queries and keys rounded to bfloat16 (the reference's apply_rotary casts to
bfloat16 in every mode).

A picture's path (upscale_frames):
  2. each tile is enlarged bicubically to 1024 x 1024 (torch's bicubic, align_corners=False), clamped to 0..1 and encoded
     by the FLUX.1 VAE: z = the posterior mean x 0.3611 (the scaling only; FLUX.1's 0.1159 shift is not subtracted);
  3. one transformer pass at timestep t predicts a velocity v and the corrected latent is z - t v (no noise is added, so
     a run is deterministic);
  4. the VAE decodes it, and the tiles are combined with a flat-top window: weight one across the tile, a raised-cosine
     feather only inside the band_px strip along each seam, and the picture's outer edges stay flat.
t sets how much the model redraws: 0.15 at x2 and 0.244 at x4 by default (creativity 4); creativity 0..8 runs x2
0.07 .. 0.30 and x4 0.17 .. 0.38.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:                                    # the quantized layers (int8_convrot, fp8_scaled): a sibling module
    from . import quant as Q
except ImportError:                     # imported as a plain module (tests, scripts)
    import quant as Q  # type: ignore

FORMAT = "kandinsky-imagesr-2.0"
#: the reference pipeline's creativity levels 0..8 per factor (level 4 = the default); x1 = native-resolution
#: enhancement, in the release of 28 Nov 2026 (its tables carry the x1 timesteps; earlier files have x2 and x4 only)
CREATIVITY_T = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
DEFAULT_T = {f: v[4] for f, v in CREATIVITY_T.items()}
FACTORS = (1, 2, 4)
TILE = 1024                     # the release is baked for 128 x 128 latents
BAND_PX = 64                    # the blend band in output pixels; a multiple of 8
VAE_SCALE = 0.3611              # FLUX.1's VAE scaling factor; the pipeline applies no shift
EPS32 = float(np.finfo(np.float32).eps)      # torch's RMSNorm(eps=None) on float32
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
#: the release's transformer config, for a whole-transformer file that carries none
RELEASE_CONFIG = {
    "attention_type": "regular", "axes_dims": [32, 48, 48], "baked_latent_size": 128,
    "baked_timesteps": [0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27,
                        0.278, 0.3, 0.312, 0.346, 0.38],
    "ff_dim": 10240, "in_visual_dim": 16, "model_dim": 2560, "num_visual_blocks": 50, "out_visual_dim": 16,
    "patch_size": [1, 2, 2], "time_dim": 512, "visual_cond": False}
_SHARD = re.compile(r"-\d{5}-of-\d{5}\.safetensors$")


def resolve_t(factor: int, creativity: int = 4, baked=None) -> float:
    factor = int(factor)
    if factor not in FACTORS:
        raise ValueError(f"Kandinsky ImageSR: x{factor}; the model works at x1 (enhancement), x2 or x4")
    creativity = int(creativity)
    if not 0 <= creativity <= 8:
        raise ValueError(f"Kandinsky ImageSR: creativity is 0..8, got {creativity}")
    t = CREATIVITY_T[factor][creativity]
    if baked is not None:
        if factor == 1 and not any(abs(t - float(b)) <= 1e-6 for b in baked):
            raise ValueError("Kandinsky ImageSR: this transformer has no x1 timesteps (x1 came with the release of "
                             "28 Nov 2026); upscale x2 or x4, or load a file packaged with x1")
        t_index(t, baked)
    return t


def t_index(value: float, baked) -> int:
    for i, b in enumerate(baked):
        if abs(float(value) - float(b)) <= 1e-6:
            return i
    raise ValueError(f"Kandinsky ImageSR: t = {value:g} is not one of this model's timesteps "
                     f"({', '.join(f'{float(b):g}' for b in baked)})")


# ── the transformer ───────────────────────────────────────────────────────────────────────────────────────────────────

def rope_tables(h2: int, w2: int, axes=(32, 48, 48), max_period: float = 10000.0):
    """cos / sin (1, h2 w2, 1, sum(axes) / 2) float32 of the 3D RoPE for one frame of h2 x w2 tokens (time position 0),
    channel pairs (2i, 2i + 1) rotated by the i-th angle"""
    def freqs(dim):
        return np.exp(np.float32(-math.log(max_period)) * np.arange(dim, dtype=np.float32) / np.float32(dim)).astype(
            np.float32)
    ft, fh, fw = (freqs(a // 2) for a in axes)
    at = np.zeros((h2, w2, ft.size), np.float32)
    ah = np.broadcast_to(np.outer(np.arange(h2, dtype=np.float32), fh)[:, None, :], (h2, w2, fh.size))
    aw = np.broadcast_to(np.outer(np.arange(w2, dtype=np.float32), fw)[None, :, :], (h2, w2, fw.size))
    args = np.concatenate([at, ah, aw], axis=-1).reshape(1, h2 * w2, 1, -1).astype(np.float32)
    return torch.from_numpy(np.cos(args)), torch.from_numpy(np.sin(args))


def _rope(x, cos, sin):
    b, l, h, d = x.shape
    p = x.float().reshape(b, l, h, d // 2, 2)
    x0, x1 = p[..., 0], p[..., 1]
    return torch.stack([cos * x0 - sin * x1, sin * x0 + cos * x1], dim=-1).reshape(b, l, h, d)


def _ln32(x):
    return F.layer_norm(x.float(), (x.shape[-1],), eps=1e-5)


def _rms32(x, w):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS32) * w.float()


class _Weight(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))


class Attention(nn.Module):
    def __init__(self, dim: int, inner: int, head_dim: int):
        super().__init__()
        self.heads, self.head_dim = inner // head_dim, head_dim
        self.to_query, self.to_key, self.to_value = nn.Linear(dim, inner), nn.Linear(dim, inner), nn.Linear(dim, inner)
        self.query_norm, self.key_norm = _Weight(head_dim), _Weight(head_dim)
        self.out_layer = nn.Linear(inner, dim)

    def forward(self, x, cos, sin):
        b, l, _ = x.shape
        cdt = x.dtype
        shape = (b, l, self.heads, self.head_dim)
        q = _rms32(self.to_query(x).view(shape), self.query_norm.weight).to(cdt)
        k = _rms32(self.to_key(x).view(shape), self.key_norm.weight).to(cdt)
        v = self.to_value(x).view(shape)
        q = _rope(q, cos, sin).to(torch.bfloat16).to(cdt)
        k = _rope(k, cos, sin).to(torch.bfloat16).to(cdt)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           scale=self.head_dim ** -0.5)
        return self.out_layer(o.transpose(1, 2).reshape(b, l, -1))


class FeedForward(nn.Module):
    def __init__(self, dim: int, ff: int):
        super().__init__()
        self.in_layer, self.out_layer = nn.Linear(dim, ff, bias=False), nn.Linear(ff, dim, bias=False)

    def forward(self, x):
        return self.out_layer(F.gelu(self.in_layer(x)))           # the exact GELU


class Block(nn.Module):
    """a Kandinsky 5 visual block whose zero-text cross-attention is a per-timestep bias"""

    def __init__(self, dim: int, inner: int, ff: int, head_dim: int, n_t: int):
        super().__init__()
        self.self_attention = Attention(dim, inner, head_dim)
        self.feed_forward = FeedForward(dim, ff)
        self.register_buffer("xattn_bias_table", torch.zeros(n_t, dim))
        #: the modulation for each baked timestep (float32): (shift, scale, gate) x (self-attention, cross-attention,
        #: feed-forward); the cross-attention third is unused (its output is the bias above)
        self.register_buffer("mod_table", torch.zeros(n_t, 9 * dim))

    def forward(self, x, cos, sin, ti, cdt, rdt):
        d = x.shape[-1]
        m = self.mod_table[ti][:, None, :]
        h = (_ln32(x) * (m[..., d:2 * d] + 1.0) + m[..., :d]).to(cdt)
        x = (x.float() + m[..., 2 * d:3 * d] * self.self_attention(h, cos, sin).float()).to(rdt)
        x = (x.float() + self.xattn_bias_table[ti][:, None, :]).to(rdt)
        h = (_ln32(x) * (m[..., 7 * d:8 * d] + 1.0) + m[..., 6 * d:7 * d]).to(cdt)
        return (x.float() + m[..., 8 * d:] * self.feed_forward(h).float()).to(rdt)


class _Embed(nn.Module):
    def __init__(self, n_in: int, dim: int):
        super().__init__()
        self.in_layer = nn.Linear(n_in, dim)


class _Out(nn.Module):
    def __init__(self, dim: int, n_out: int, n_t: int):
        super().__init__()
        self.out_layer = nn.Linear(dim, n_out)
        self.register_buffer("mod_table", torch.zeros(n_t, 2 * dim))     # (shift, scale) per baked timestep


class KandinskySRTransformer(nn.Module):
    """(B, 16, H, W) float32 latent + (B,) timestep indices -> the velocity (B, 16, H, W) float32"""

    def __init__(self, cfg: dict, block_dims, compute_dtype=torch.bfloat16, residual_dtype=None):
        super().__init__()
        check_config(cfg)
        self.cfg = dict(cfg)
        self.dim = int(cfg["model_dim"])
        self.axes = tuple(int(a) for a in cfg["axes_dims"])
        self.channels = int(cfg["in_visual_dim"])
        self.baked = tuple(float(v) for v in cfg["baked_timesteps"])
        self.compute_dtype = compute_dtype
        #: the residual stream: the compute dtype, except float32 under float16 (its range) unless asked otherwise
        self.residual_dtype = residual_dtype if residual_dtype is not None else (
            torch.float32 if compute_dtype == torch.float16 else compute_dtype)
        n_t, hd = len(self.baked), sum(self.axes)
        self.block_dims = [(int(i), int(f)) for i, f in block_dims]
        self.visual_embeddings = _Embed(4 * self.channels, self.dim)
        self.visual_transformer_blocks = nn.ModuleList(
            [Block(self.dim, inner, ff, hd, n_t) for inner, ff in self.block_dims])
        self.out_layer = _Out(self.dim, 4 * int(cfg["out_visual_dim"]), n_t)
        self._rope_cache = {}

    def _rope(self, h2, w2, device):
        key = (h2, w2, str(device))
        if key not in self._rope_cache:
            cos, sin = rope_tables(h2, w2, self.axes)
            self._rope_cache = {key: (cos.to(device), sin.to(device))}
        return self._rope_cache[key]

    def forward(self, lat, ti):
        b, c, h, w = lat.shape
        if h % 2 or w % 2 or c != self.channels:
            raise ValueError(f"Kandinsky ImageSR: a latent of {c}x{h}x{w}; {self.channels} channels and even sides")
        h2, w2 = h // 2, w // 2
        cdt, rdt = self.compute_dtype, self.residual_dtype
        x = lat.permute(0, 2, 3, 1).reshape(b, h2, 2, w2, 2, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h2 * w2, 4 * c)
        x = self.visual_embeddings.in_layer(x.to(cdt)).to(rdt)
        cos, sin = self._rope(h2, w2, lat.device)
        for block in self.visual_transformer_blocks:
            x = block(x, cos, sin, ti, cdt, rdt)
        d = self.dim
        m = self.out_layer.mod_table[ti][:, None, :]
        y = self.out_layer.out_layer((_ln32(x) * (m[..., d:] + 1.0) + m[..., :d]).to(cdt)).float()
        # the 64 outputs of a patch are (channel, row, column)
        return y.reshape(b, h2, w2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)


def check_config(cfg: dict) -> None:
    if cfg.get("attention_type", "regular") != "regular":
        raise ValueError("Kandinsky ImageSR: only the release's regular attention is supported")
    if cfg.get("visual_cond", False):
        raise ValueError("Kandinsky ImageSR: a visual-conditioning checkpoint is not this release's layout")
    if list(cfg.get("patch_size", (1, 2, 2))) != [1, 2, 2]:
        raise ValueError(f"Kandinsky ImageSR: patch size {cfg.get('patch_size')}; the release has 1 x 2 x 2")
    if not cfg.get("baked_timesteps"):
        raise ValueError("Kandinsky ImageSR: not a baked (zero-text) release: no baked_timesteps in the config")


def expected_shapes(cfg: dict, block_dims) -> dict:
    """every tensor of the release's transformer (name -> shape), at the given per-block widths. A release with
    "baked_visual_modulation" (kandinskylab's since 28 Nov 2026) stores each block's modulation as a per-timestep table
    (visual_modulation_table: shift, scale, gate of the self-attention and of the feed-forward) instead of the layer"""
    d, n_t = int(cfg["model_dim"]), len(cfg["baked_timesteps"])
    baked = bool(cfg.get("baked_visual_modulation"))
    td, hd = int(cfg["time_dim"]), sum(cfg["axes_dims"])
    c_in, c_out = int(cfg["in_visual_dim"]), int(cfg["out_visual_dim"])
    out = {"time_embed_table": (n_t, td), "visual_embeddings.in_layer.weight": (d, 4 * c_in),
           "visual_embeddings.in_layer.bias": (d,), "out_layer.modulation.out_layer.weight": (2 * d, td),
           "out_layer.modulation.out_layer.bias": (2 * d,), "out_layer.out_layer.weight": (4 * c_out, d),
           "out_layer.out_layer.bias": (4 * c_out,)}
    for i, (inner, ff) in enumerate(block_dims):
        p = f"visual_transformer_blocks.{i}."
        if baked:
            out[p + "visual_modulation_table"] = (n_t, 6 * d)
        else:
            out.update({p + "visual_modulation.out_layer.weight": (9 * d, td),
                        p + "visual_modulation.out_layer.bias": (9 * d,)})
        out.update({p + "xattn_bias_table": (n_t, d), p + "feed_forward.in_layer.weight": (ff, d),
                    p + "feed_forward.out_layer.weight": (d, ff), p + "self_attention.query_norm.weight": (hd,),
                    p + "self_attention.key_norm.weight": (hd,), p + "self_attention.out_layer.weight": (d, inner),
                    p + "self_attention.out_layer.bias": (d,)})
        for n in ("to_query", "to_key", "to_value"):
            out[p + f"self_attention.{n}.weight"] = (inner, d)
            out[p + f"self_attention.{n}.bias"] = (inner,)
    return out


# ── reading the weights ───────────────────────────────────────────────────────────────────────────────────────────────

def read_header(path: str):
    """a safetensors file's (tensor name -> {dtype, shape}, metadata) without reading any tensor"""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        if n <= 0 or n > 100_000_000:
            raise ValueError(f"{os.path.basename(path)} is not a safetensors file")
        header = json.loads(fh.read(n))
    meta = header.pop("__metadata__", None) or {}
    return header, meta


#: the tensors a quantized layer stores beside its weight (ComfyUI's conventions)
QUANT_COMPANIONS = ("weight_scale", "comfy_quant", "input_scale")


def quantized_layers(src) -> dict:
    """layer name -> (format, convrot group) for every layer stored int8 (int8_convrot) or fp8 (fp8_scaled), read from
    the weight's dtype and its comfy_quant descriptor"""
    out = {}
    for name, dt in src.dtypes.items():
        if not name.endswith(".weight") or dt not in ("I8", "F8_E4M3"):
            continue
        lay = name[: -len(".weight")]
        if lay + ".weight_scale" not in src.shapes:
            raise ValueError(f"Kandinsky ImageSR: {name} is {dt} without a weight_scale")
        desc = Q.decode_quant(src.get(lay + ".comfy_quant")) if lay + ".comfy_quant" in src.shapes else {}
        if dt == "I8":
            if desc.get("format") != "int8_tensorwise" or not desc.get("convrot"):
                raise ValueError(f"Kandinsky ImageSR: {name}: int8 without the convrot descriptor ({desc or 'none'}); "
                                 f"only int8_convrot (Comfy-Org's int8_tensorwise + convrot) is read")
            out[lay] = ("int8_convrot", int(desc.get("convrot_groupsize", 256)))
        else:
            out[lay] = ("fp8_scaled", 0)
    return out


class _QuantBuilder:
    """the quantized layers of one file: ComfyUI's own Linear (its comfy-kitchen kernels) where the running ComfyUI reads
    the format and the first layer of that format agrees with this node's reading of the stored weight on `device`,
    else the node's QuantLinear. impl: format -> "comfy" | "node"; checks: format -> the check's error (or why not)"""

    def __init__(self, src, quant: dict, compute_dtype, device):
        self.src, self.quant, self.cdt = src, quant, compute_dtype
        self.device = device if device is not None else torch.device("cpu")
        self.ops, self.formats = Q.comfy_ops(compute_dtype) if quant else (None, set())
        self.impl, self.checks = {}, {}

    def __call__(self, lay: str, bias):
        fmt, group = self.quant[lay]
        w, s = self.src.get(lay + ".weight"), self.src.get(lay + ".weight_scale")
        ref = Q.QuantLinear(fmt, w, s, bias=bias, group=group)
        if self.impl.get(fmt) == "node":
            return ref
        if self.ops is None or Q.COMFY_FORMAT[fmt] not in self.formats:
            self.impl[fmt] = "node"
            self.checks.setdefault(fmt, "this ComfyUI has no quantized Linear for it" if self.ops is None
                                   else f"this ComfyUI does not read {Q.COMFY_FORMAT[fmt]}")
            return ref
        desc = (Q.decode_quant(self.src.get(lay + ".comfy_quant")) if lay + ".comfy_quant" in self.src.shapes
                else Q.descriptor(fmt, group))
        try:
            m = Q.comfy_linear(self.ops, w, s, desc, bias)
            if fmt not in self.impl:              # the first layer of a format is checked before any of them is used
                ok, err = Q.agrees(m, ref, self.device, self.cdt)
                self.checks[fmt] = err
                self.impl[fmt] = "comfy" if ok else "node"
        except Exception as e:                    # noqa: BLE001  (a ComfyUI that cannot hold or run the layer)
            self.checks[fmt] = f"{type(e).__name__}: {str(e)[:160]}"
            self.impl[fmt] = "node"
        return m if self.impl[fmt] == "comfy" else ref


def is_transformer_file(path: str) -> bool:
    """a whole Kandinsky ImageSR transformer in one file: our format tag, or (without metadata) the embedding, the time
    table and the output layer together in a file that is not one shard of a split checkpoint"""
    if not path.endswith(".safetensors") or _SHARD.search(path):
        return False
    try:
        header, meta = read_header(path)
    except (OSError, ValueError):
        return False
    if meta.get("format") == FORMAT:
        return True
    return all(k in header for k in ("time_embed_table", "visual_embeddings.in_layer.weight",
                                     "out_layer.out_layer.weight", "visual_transformer_blocks.0.xattn_bias_table"))


def release_transformer_dir(folder: str):
    """the transformer folder of an official release folder (or that transformer folder itself), else None"""
    for d in (os.path.join(folder, "transformer"), folder):
        if os.path.isfile(os.path.join(d, "config.json")) and (
                os.path.isfile(os.path.join(d, "diffusion_pytorch_model.safetensors.index.json"))
                or os.path.isfile(os.path.join(d, "diffusion_pytorch_model.safetensors"))):
            try:
                cfg = json.load(open(os.path.join(d, "config.json")))
            except (OSError, ValueError):
                continue
            if cfg.get("baked_timesteps") and "model_dim" in cfg:
                return d
    return None


class _Tensors:
    """name -> tensor on the CPU, read one at a time from one file or from a release folder's shards"""

    def __init__(self, path: str):
        from safetensors import safe_open
        self.handles, self.where, self.shapes, self.dtypes = {}, {}, {}, {}
        if os.path.isdir(path):
            tdir = release_transformer_dir(path)
            if tdir is None:
                raise FileNotFoundError(f"Kandinsky ImageSR: {path} holds no release transformer (config.json with "
                                        f"its safetensors)")
            self.cfg = json.load(open(os.path.join(tdir, "config.json")))
            index = os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json")
            files = (sorted(set(json.load(open(index))["weight_map"].values())) if os.path.isfile(index)
                     else ["diffusion_pytorch_model.safetensors"])
            files = [os.path.join(tdir, f) for f in files]
        else:
            _header, meta = read_header(path)
            beside = os.path.join(os.path.dirname(path), "config.json")
            if meta.get("config"):
                self.cfg = json.loads(meta["config"])
            elif os.path.isfile(beside):                          # a release's transformer file, its config beside it
                self.cfg = json.load(open(beside))
            else:
                self.cfg = dict(RELEASE_CONFIG)
            files = [path]
        for f in files:
            header, _ = read_header(f)
            self.handles[f] = safe_open(f, framework="pt", device="cpu")
            for name, info in header.items():
                self.where[name] = f
                self.shapes[name] = tuple(info["shape"])
                self.dtypes[name] = info.get("dtype", "")

    def get(self, name):
        return self.handles[self.where[name]].get_tensor(name)

    def close(self):
        self.handles.clear()


def load_transformer(path: str, precision: str = "bfloat16", check_device=None, residual: str = "float32") -> KandinskySRTransformer:
    """the transformer of a single file or a release folder, on the CPU, its modulation folded into per-timestep tables;
    the linear layers in the compute dtype, norms and tables in float32. A quantized file's layers stay int8 / fp8
    (_QuantBuilder; check_device = where ComfyUI's quantized layers are checked, the device they will run on).
    residual: under float16 precision, "float32" keeps the residual stream in float32 (the reference's numerics),
    "float16" halves its traffic and the casts around it (an experiment: check it on real images before trusting it)"""
    if precision not in DTYPES:
        raise ValueError(f"Kandinsky ImageSR: precision {precision!r}; one of {', '.join(DTYPES)}")
    if residual not in ("float32", "float16"):
        raise ValueError("Kandinsky ImageSR: residual_dtype is float32 or float16")
    wdt = DTYPES[precision]
    rdt = DTYPES[residual] if (wdt == torch.float16 and residual == "float16") else None
    src = _Tensors(path)
    try:
        cfg = src.cfg
        check_config(cfg)
        n, hd, d = int(cfg["num_visual_blocks"]), sum(cfg["axes_dims"]), int(cfg["model_dim"])
        baked = bool(cfg.get("baked_visual_modulation"))
        dims = []
        for i in range(n):
            p = f"visual_transformer_blocks.{i}."
            if p + "self_attention.to_query.weight" not in src.shapes or p + "feed_forward.in_layer.weight" not in src.shapes:
                raise ValueError(f"Kandinsky ImageSR: block {i} is missing from {os.path.basename(path)}")
            inner = src.shapes[p + "self_attention.to_query.weight"][0]
            if inner % hd:
                raise ValueError(f"Kandinsky ImageSR: block {i} has {inner} attention channels, not heads of {hd}")
            dims.append((inner, src.shapes[p + "feed_forward.in_layer.weight"][0]))
        want = expected_shapes(cfg, dims)
        missing = sorted(set(want) - set(src.shapes))
        quant = quantized_layers(src)                # layer -> (format, convrot group), int8_convrot / fp8_scaled
        extra = sorted(k for k in set(src.shapes) - set(want)
                       if not (k.rsplit(".", 1)[0] in quant and k.rsplit(".", 1)[1] in QUANT_COMPANIONS))
        bad = sorted(k for k in want if k in src.shapes and src.shapes[k] != tuple(want[k]))
        if missing or extra or bad:
            raise ValueError(f"Kandinsky ImageSR: {os.path.basename(path)} is not a Kandinsky ImageSR transformer: "
                             f"{len(missing)} tensor(s) missing ({', '.join(missing[:3]) or '-'}), {len(extra)} unexpected "
                             f"({', '.join(extra[:3]) or '-'}), {len(bad)} at another shape ({', '.join(bad[:3]) or '-'})")
        qmods = {}
        qbuild = _QuantBuilder(src, quant, wdt, check_device)
        act = F.silu(src.get("time_embed_table").float())

        def fold(prefix):
            return act @ src.get(prefix + ".weight").float().T + src.get(prefix + ".bias").float()

        sd = {"visual_embeddings.in_layer.weight": src.get("visual_embeddings.in_layer.weight").to(wdt),
              "visual_embeddings.in_layer.bias": src.get("visual_embeddings.in_layer.bias").to(wdt),
              "out_layer.out_layer.weight": src.get("out_layer.out_layer.weight").to(wdt),
              "out_layer.out_layer.bias": src.get("out_layer.out_layer.bias").to(wdt),
              "out_layer.mod_table": fold("out_layer.modulation.out_layer")}
        for i in range(n):
            p = f"visual_transformer_blocks.{i}."
            for name in ("to_query", "to_key", "to_value", "out_layer"):
                lay = p + f"self_attention.{name}"
                if lay in quant:
                    qmods[lay] = qbuild(lay, src.get(lay + ".bias").to(wdt))
                    continue
                for kind in ("weight", "bias"):
                    sd[p + f"self_attention.{name}.{kind}"] = src.get(p + f"self_attention.{name}.{kind}").to(wdt)
            for name in ("query_norm", "key_norm"):
                sd[p + f"self_attention.{name}.weight"] = src.get(p + f"self_attention.{name}.weight").float()
            for name in ("in_layer", "out_layer"):
                lay = p + f"feed_forward.{name}"
                if lay in quant:
                    qmods[lay] = qbuild(lay, None)
                    continue
                sd[p + f"feed_forward.{name}.weight"] = src.get(p + f"feed_forward.{name}.weight").to(wdt)
            sd[p + "xattn_bias_table"] = src.get(p + "xattn_bias_table").float()
            if baked:                       # (n_t, 6 d) -> the (n_t, 9 d) layout: the unused cross-attention third zero
                tab = src.get(p + "visual_modulation_table").float()
                sd[p + "mod_table"] = torch.cat([tab[:, :3 * d], torch.zeros(tab.shape[0], 3 * d), tab[:, 3 * d:]], dim=1)
            else:
                sd[p + "mod_table"] = fold(p + "visual_modulation.out_layer")
    finally:
        src.close()
    with torch.device("meta"):
        model = KandinskySRTransformer(cfg, dims, wdt, residual_dtype=rdt)
    # assign=True: every tensor keeps its own dtype (compute-dtype weights, float32 norms and tables). The float tensors
    # load first and the quantized layers are put in after: a later load_state_dict would empty ComfyUI's quantized Linear
    res = model.load_state_dict({k: v.contiguous() for k, v in sd.items()}, strict=False, assign=True)
    missing = [k for k in res.missing_keys if k.rsplit(".", 1)[0] not in qmods]
    if missing or res.unexpected_keys:
        raise ValueError(f"Kandinsky ImageSR: loading left {len(missing)} tensor(s) missing ({', '.join(missing[:3])}) and "
                         f"{len(res.unexpected_keys)} unexpected ({', '.join(res.unexpected_keys[:3])})")
    for lay, mod in qmods.items():                    # the quantized Linears replace the float ones (int8 / fp8 kept)
        parent, attr = lay.rsplit(".", 1)
        setattr(model.get_submodule(parent), attr, mod)
    model.quantized = {fmt: sum(1 for v in quant.values() if v[0] == fmt) for fmt in {v[0] for v in quant.values()}}
    model.quant_impl, model.quant_checks = dict(qbuild.impl), dict(qbuild.checks)
    print("KSR quant:", model.quantized, model.quant_impl, model.quant_checks)
    return model.eval().requires_grad_(False)


# ── the tiled upscale ─────────────────────────────────────────────────────────────────────────────────────────────────

def tile_positions(length: int, tile: int, stride: int) -> list:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions

#New
def window(height: int, width: int, *, top: bool, bottom: bool, left: bool, right: bool,
           band: int) -> torch.Tensor:
    """Flat-top cosine-skirt window: 1 everywhere except a `band`-px raised-cosine
    feather on each side that faces a neighbouring tile; image-border sides stay flat."""
    def profile(n: int, first: bool, last: bool) -> np.ndarray:
        w = np.ones(n, np.float32)
        b = min(band, n)
        if b > 0:
            ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(b, dtype=np.float32)
                                       / np.float32(max(b - 1, 1)))).astype(np.float32)
            if not first:
                w[:b] = np.minimum(w[:b], ramp)           # 0 -> 1 over the first b px
            if not last:
                w[-b:] = np.minimum(w[-b:], 1.0 - ramp)   # 1 -> 0 over the last b px
        return w
    wy, wx = profile(height, top, bottom), profile(width, left, right)
    return torch.from_numpy(wy[:, None] * wx[None, :])


#New
def plan_tiles(height: int, width: int, factor: int, tile: int = TILE, band_px: int = BAND_PX):
    factor = int(factor)
    if tile <= 0 or tile % factor:
        raise ValueError(f"tile side {tile} must be a positive multiple of {factor}")
    lq = tile // factor
    # explicit band, in OUTPUT pixels
    if not 0 < band_px < tile or band_px % factor:
        raise ValueError("band_px must lie in (0, tile) and be a multiple of factor")
    stride = lq - band_px // factor
    ph, pw = max(height, lq), max(width, lq)
    return lq, (ph, pw), tile_positions(ph, lq, stride), tile_positions(pw, lq, stride), band_px

#New
def count_tiles(height: int, width: int, factor: int, tile: int = TILE, band_px: int = BAND_PX) -> int:
    _lq, _pad, tops, lefts, _band = plan_tiles(height, width, factor, tile, band_px)
    return len(tops) * len(lefts)

@torch.no_grad()
def upscale_frames(imgs: torch.Tensor, factor: int, t: float, step, encode, decode, tile: int = TILE,
                   on_tile=None, band_px: int = BAND_PX):
    """(N, H, W, 3) float32 0..1 -> (N, f H, f W, 3) float32 0..1 on the CPU, the reference pipeline for a batch.
    encode(px (1, T, T, 3) 0..1) -> z (1, 16, T/8, T/8) float32 in the pipeline's scaling (the posterior mean x 0.3611);
    step(z) -> the velocity, the same shape; decode(z) -> px (1, T, T, 3) 0..1. on_tile() runs after each tile.

    One pass over the tiles, exactly the reference pipeline: a tile is enlarged, encoded, corrected and decoded back
    to back, and only its own tensors (a few MB) cross the PCIe bus - the caller keeps the VAE and the transformer
    resident on the GPU together, which fits (measured on an RTX 2060 with the int8 file: one VAE tile pass needs
    ~1 GiB, one transformer step ~0.45 GiB, against 6 GB total). The old three-stage wave split existed only because
    ComfyUI's VAE reservation formulas evicted the transformer between phases; with the caller's capped reservations
    that split buys nothing and its latency double-buffering (z + v of every tile) is gone too."""
    factor = int(factor)
    imgs = imgs.detach().to("cpu", torch.float32)
    n, height, width = int(imgs.shape[0]), int(imgs.shape[1]), int(imgs.shape[2])
    lq, (ph, pw), tops, lefts, band = plan_tiles(height, width, factor, tile, band_px)
    grid = [(top, left) for top in tops for left in lefts]
    outs = []
    for f in range(n):
        x = imgs[f].permute(2, 0, 1)[None]
        if (ph, pw) != (height, width):
            x = F.pad(x, (0, pw - width, 0, ph - height), mode="replicate")      # the edge pixels repeated
        acc = torch.zeros(ph * factor, pw * factor, 3)
        weights = torch.zeros(ph * factor, pw * factor, 1)
        for k, (top, left) in enumerate(grid):
            up = F.interpolate(x[:, :, top:top + lq, left:left + lq], size=(tile, tile), mode="bicubic",
                               align_corners=False).clamp(0.0, 1.0)
            z = encode(up.permute(0, 2, 3, 1).contiguous()).to("cpu", torch.float32)
            v = step(z).to("cpu", torch.float32)
            out = decode(z - float(t) * v).to("cpu", torch.float32)[0].clamp(0.0, 1.0)
            r, c = divmod(k, len(lefts))
            win = window(tile, tile, top=r == 0, bottom=r == len(tops) - 1, left=c == 0,
                         right=c == len(lefts) - 1, band=band)[..., None]
            y0, x0 = top * factor, left * factor
            acc[y0:y0 + tile, x0:x0 + tile] += out * win
            weights[y0:y0 + tile, x0:x0 + tile] += win
            if on_tile is not None:
                on_tile()
        outs.append((acc / weights.clamp_min(1e-6))[: height * factor, : width * factor])
    print("KSR paths:", Q.path_report())
    return torch.stack(outs)


@torch.no_grad()
def upscale_image(img: torch.Tensor, factor: int, t: float, step, encode, decode, tile: int = TILE,
                  on_tile=None, band_px: int = BAND_PX) -> torch.Tensor:
    """one picture through upscale_frames, the single-image entry of this file"""
    return upscale_frames(img[None], factor, t, step, encode, decode, tile=tile, band_px=band_px,
                          on_tile=on_tile)[0]
