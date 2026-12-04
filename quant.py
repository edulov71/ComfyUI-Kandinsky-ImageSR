"""Quantized linear layers for Kandinsky ImageSR 2.0, in ComfyUI's two common checkpoint conventions.

int8_convrot (as Comfy-Org's ``*_int8_convrot.safetensors``): per layer
    <layer>.weight        I8   [out, in]   the weight multiplied by a block-diagonal rotation R, then quantized
    <layer>.weight_scale  F32  [out, 1]    one scale per output channel (symmetric, no zero point)
    <layer>.comfy_quant   U8   JSON        {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
The weight is stored as W @ R (R orthonormal, a Hadamard of order 256 applied per group of 256 input channels), so the
product of the rotated activations with it is the original one: (x R)(W R)^T = x W^T. The rotation spreads each group's
outliers, so one scale per row covers it. R is NOT Sylvester's Hadamard: the exact matrix ships beside this file
(convrot_hadamard_256.npy, a packed sign table) and is checked to be an exact Hadamard on load, since a wrong rotation
renders structured noise without any error.

fp8_scaled (scaled fp8): per layer
    <layer>.weight        F8_E4M3  [out, in]
    <layer>.weight_scale  F32      []         one scale for the whole tensor
    <layer>.comfy_quant   U8       JSON       {"format": "float8_e4m3fn"}

Which code runs a layer (ksr_torch.load_transformer picks, layer kind by layer kind):
  * ComfyUI's own quantized Linear (comfy.ops.mixed_precision_ops, its comfy-kitchen kernels), when the running ComfyUI
    reads the format: the int8 product with the activations quantized inside the kernel, fp8 on the fp8 tensor cores; the
    first layer is checked against this file's own reading of the weight before it is used (``agrees``), so a ComfyUI
    that misreads the format is never used;
  * otherwise ``QuantLinear`` here: fp8 on the fp8 tensor cores of an NVIDIA RTX 40 or later (torch._scaled_mm, one
    dynamic scale for the activations), and everything else (int8, older GPUs, Apple MPS, the CPU, ROCm) weight-only: the
    layer's weight dequantized to the compute dtype per call - the memory saving kept, no speed-up.
``path_report()`` says how many of QuantLinear's products took which path.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROT = {}
#: QuantLinear's products: [on the fp8 tensor cores, weight dequantized], per format
PATHS = {"int8": [0, 0], "fp8": [0, 0]}
FP8_MAX = 448.0
#: the comfy_quant "format" of each of this file's formats
COMFY_FORMAT = {"int8_convrot": "int8_tensorwise", "fp8_scaled": "float8_e4m3fn"}
#: KSR_QUANT_IMPL=node keeps ComfyUI's quantized layers out (QuantLinear everywhere); KSR_QUANT_FALLBACK=1 also keeps
#: QuantLinear off the fp8 tensor cores (the dequantizing path, to check it on a GPU that has the fast one)
_IMPL = os.environ.get("KSR_QUANT_IMPL", "auto").strip().lower()
_FORCE_FALLBACK = os.environ.get("KSR_QUANT_FALLBACK", "0") not in ("", "0")


def convrot_matrix(group: int, device, dtype=torch.float32) -> torch.Tensor:
    """the orthonormal [group, group] rotation, validated as an exact Hadamard, cached per (group, device, dtype)"""
    key = (int(group), str(device), dtype)
    if key not in _ROT:
        path = os.path.join(_DIR, f"convrot_hadamard_{int(group)}.npy")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Kandinsky ImageSR: no convrot rotation for groups of {group} ({path})")
        n = int(group)
        signs = np.where(np.unpackbits(np.load(path), axis=1)[:, :n] > 0, 1, -1).astype(np.int64)
        if signs.shape != (n, n) or not (signs @ signs.T == np.eye(n, dtype=np.int64) * n).all():
            raise ValueError(f"Kandinsky ImageSR: {path} is not an exact Hadamard of order {n}; refusing to use it")
        _ROT[key] = torch.from_numpy(signs.astype(np.float32) * np.float32(n ** -0.5)).to(device=device, dtype=dtype)
    return _ROT[key]


def decode_quant(blob) -> dict:
    """a comfy_quant tensor (uint8 bytes of JSON) -> dict"""
    raw = bytes(blob.cpu().numpy().astype(np.uint8).tobytes()) if isinstance(blob, torch.Tensor) else bytes(blob)
    return json.loads(raw.decode("utf-8"))


def encode_quant(desc: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(desc).encode("utf-8")), dtype=torch.uint8)


def descriptor(fmt: str, group: int = 256) -> dict:
    """the comfy_quant descriptor this file's converter writes for a format"""
    if fmt == "int8_convrot":
        return {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": int(group)}
    if fmt == "fp8_scaled":
        return {"format": "float8_e4m3fn"}
    raise ValueError(f"Kandinsky ImageSR: unknown quantized format {fmt!r}")


def _has_scaled_mm(device) -> bool:
    """fp8 tensor cores on an NVIDIA GPU (not under ROCm: its fp8 kernels are untested here)"""
    if device.type != "cuda" or torch.version.hip is not None or _FORCE_FALLBACK or not hasattr(torch, "_scaled_mm"):
        return False
    return torch.cuda.get_device_capability(device) >= (8, 9)              # Ada (RTX 40) and later


class QuantLinear(nn.Module):
    """a Linear whose weight stays int8 (convrot) or fp8 (scaled) in memory; see the module's docstring"""

    def __init__(self, fmt: str, weight: torch.Tensor, scale: torch.Tensor, bias=None, group: int = 0):
        super().__init__()
        if fmt not in COMFY_FORMAT:
            raise ValueError(f"Kandinsky ImageSR: unknown quantized format {fmt!r}")
        self.fmt, self.group = fmt, int(group)
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])
        # frozen parameters, not buffers: ComfyUI's model patcher moves a module to the GPU by its parameters
        frozen = lambda t: nn.Parameter(t, requires_grad=False)  # noqa: E731
        if fmt == "int8_convrot":
            if weight.dtype != torch.int8 or self.group <= 0 or self.in_features % self.group:
                raise ValueError("Kandinsky ImageSR: int8_convrot needs an int8 weight whose input width is a whole "
                                 "number of convrot groups")
            self.qweight = frozen(weight.contiguous())
            self.weight_scale = frozen(scale.reshape(-1, 1).float())
        else:
            if weight.dtype != torch.float8_e4m3fn:
                raise ValueError("Kandinsky ImageSR: fp8_scaled needs a float8_e4m3fn weight")
            self.qweight = frozen(weight.contiguous())
            self.weight_scale = frozen(scale.reshape(()).float())
        self.register_parameter("bias", None if bias is None else frozen(bias.clone()))

    def dequant(self, dtype) -> torch.Tensor:
        """the weight in `dtype`, [out, in], as the stored file means it (the rotation undone for int8)"""
        if (self.fmt == "int8_convrot" and dtype == torch.float16 and self.qweight.device.type == "cuda"
                and torch.cuda.get_device_capability(self.qweight.device) >= (7, 0)):
            # (q * s) @ R.T == (q @ R.T) * s, the scale being per output row. Rotating the raw codes keeps
            # the GEMM in fp16 and cuts the eager traffic from 27 to 11 bytes per parameter.
            R = convrot_matrix(self.group, self.qweight.device, torch.float16)
            w = self.qweight.to(torch.float16).reshape(self.out_features, -1, self.group) @ R.T
            return w.reshape(self.out_features, self.in_features) * self.weight_scale.to(torch.float16)
        w = self.qweight.float() * self.weight_scale
        if self.fmt == "int8_convrot":
            R = convrot_matrix(self.group, w.device)
            w = (w.reshape(self.out_features, -1, self.group) @ R.T).reshape(self.out_features, self.in_features)
        return w.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape, cdt = x.shape, x.dtype
        x2 = x.reshape(-1, shape[-1])
        out = None
        if self.fmt == "fp8_scaled" and _has_scaled_mm(x2.device) and x2.shape[0] % 16 == 0 \
                and cdt in (torch.bfloat16, torch.float16):
            out = self._fp8(x2, cdt)
        if out is None:                       # the weight dequantized, the activations as they are
            PATHS["int8" if self.fmt == "int8_convrot" else "fp8"][1] += 1
            out = F.linear(x2, self.dequant(cdt), None if self.bias is None else self.bias.to(cdt))
        return out.reshape(*shape[:-1], self.out_features)

    def _fp8(self, x2, cdt):
        """W8A8 fp8: one dynamic scale for the activations, the product on the fp8 tensor cores with both scales and the
        bias applied inside it"""
        # a power-of-two scale: exact in every float format (the division loses nothing, the scale handed to the product
        # is the one used) and, fp8 being floating point, no worse than the exact max / 448
        amax = torch.linalg.vector_norm(x2, ord=float("inf")).float().clamp_(min=1e-30)
        sx = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
        x8 = torch.div(x2, sx.to(x2.dtype)).to(torch.float8_e4m3fn)      # |x / sx| <= 448: no clamp needed
        try:
            out = torch._scaled_mm(x8, self.qweight.t(), scale_a=sx, scale_b=self.weight_scale,
                                   bias=None if self.bias is None else self.bias.to(cdt), out_dtype=cdt)
        except RuntimeError:
            return None
        PATHS["fp8"][0] += 1
        return out


# ── ComfyUI's own quantized layers ────────────────────────────────────────────────────────────────────────────────────

def comfy_ops(compute_dtype):
    """(ComfyUI's mixed-precision operations class for this compute dtype, the comfy_quant formats it reads), or
    (None, set()) outside ComfyUI, in a ComfyUI without them, or with KSR_QUANT_IMPL=node"""
    if _IMPL == "node":
        return None, set()
    try:
        import comfy.ops
        from comfy.quant_ops import QUANT_ALGOS
    except Exception:                     # noqa: BLE001  (not inside ComfyUI, or a ComfyUI without quantized ops)
        return None, set()
    if not hasattr(comfy.ops, "mixed_precision_ops"):
        return None, set()
    try:
        return comfy.ops.mixed_precision_ops({}, compute_dtype=compute_dtype), set(QUANT_ALGOS)
    except Exception:                     # noqa: BLE001
        return None, set()


def comfy_linear(ops, weight, scale, desc: dict, bias=None):
    """ComfyUI's quantized Linear holding one stored layer (on the CPU, as ComfyUI loads its own models)"""
    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    m = ops.Linear(in_f, out_f, bias=bias is not None)
    sd = {"weight": weight, "weight_scale": scale, "comfy_quant": encode_quant(desc)}
    if bias is not None:
        sd["bias"] = bias
    res = m.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys or getattr(m, "weight", None) is None:
        raise ValueError(f"ComfyUI's Linear did not take the layer (missing {res.missing_keys}, "
                         f"unexpected {res.unexpected_keys})")
    return m


def agrees(module, ref: QuantLinear, device, dtype, tolerance: float = 0.08):
    """(ok, relative error): `module`'s product on a fixed random input against the product with `ref`'s dequantized
    weight, on `device`. The rounding of int8 / fp8 activations costs a few percent; a misread rotation or scale costs
    tens of percent or more. The module is moved back to the CPU afterwards."""
    gen = torch.Generator().manual_seed(20261130)
    x = torch.randn(256, ref.in_features, generator=gen).to(device=device, dtype=dtype)
    try:
        module.to(device)
        with torch.inference_mode():
            y = module(x).float()
            r = F.linear(x.float(), ref.dequant(torch.float32).to(device),
                         None if ref.bias is None else ref.bias.float().to(device))
        err = float((y - r).norm() / r.norm().clamp_min(1e-12))
    finally:
        module.to("cpu")
    return (err == err and err < tolerance), err


def reset_paths() -> None:
    for v in PATHS.values():
        v[0] = v[1] = 0


def path_report() -> str:
    parts = []
    for k, (fast, slow) in PATHS.items():
        if fast or slow:
            parts.append(f"{k}: {fast:,} on the fp8 tensor cores, {slow:,} with the weight dequantized")
    return "; ".join(parts) or "no QuantLinear product ran"


# ── conversion (the release's converter uses these; the node only loads) ─────────────────────────────────────────────

def quantize_int8_convrot(w: torch.Tensor, group: int = 256):
    """a float weight [out, in] -> (int8 [out, in] of W @ R, float32 scale [out, 1]). In float64, where each rotated value
    (a sum of `group` bfloat16 weights times +-1/sqrt(group), a power of two) comes out exact whatever order the BLAS adds
    in: the same bytes on every machine (in float32 the Mac's and an x86 pod's files differed in the last bits)"""
    w = w.double()
    o, i = w.shape
    R = convrot_matrix(group, w.device, torch.float64)
    wr = (w.reshape(o, i // group, group) @ R).reshape(o, i)
    scale = (wr.abs().amax(dim=1, keepdim=True) / 127.0).clamp_(min=1e-12).float()       # stored float32
    return (wr / scale.double()).round_().clamp_(-127, 127).to(torch.int8), scale


def quantize_fp8_scaled(w: torch.Tensor):
    """a float weight -> (float8_e4m3fn weight, float32 scalar scale)"""
    w = w.float()
    scale = (w.abs().amax() / FP8_MAX).clamp_(min=1e-12)
    return (w / scale).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale.reshape(())
