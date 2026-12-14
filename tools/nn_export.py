#!/usr/bin/env python3
"""Export float decision models to the nyav2 model format, and check the C++ runtime.

    python3 tools/nn_export.py export DESC.json WEIGHTS.npz CALIBRATION.npz OUT_PREFIX
    python3 tools/nn_export.py avm-intra-mlp [--avm-enc DIR] [--clip Y4M] [--write]
    python3 tools/nn_export.py avm-models [--avm-enc DIR] [--recorded FILE.svnt] [--write]
    python3 tools/nn_export.py vectors [OUT.svnt]
    python3 tools/nn_export.py partition-nets

`export` reads a float model (a JSON layer list and NumPy arrays, no framework), runs it on
calibration inputs to choose activation scales, and writes two model files from the one
description: OUT_PREFIX.int.nynn, the quantised model the reproducible integer runtime runs,
and OUT_PREFIX.float.nynn, the same layers in float. `avm-intra-mlp` ports AVM's intra mode
MLP (avm-enc/av2/encoder/intra_mode_mlp_weights.h), reports how often the two models agree
with AVM's float inference, and with --write updates the library's embedded model and the test
vectors. `avm-models` ports the other AVM models the encoder can feed (the transform type
networks and the partition MLPs, see Source/Lib/Nn/avm_models.hpp), calibrated on the inputs
`nyav2-model-score --features-out` recorded from real encodes. `vectors` writes random models
of every layer kind with inputs and the expected outputs of the integer and float references
below; test/Nn/nn_runtime_test.cpp must match the integer outputs bit for bit.
`partition-nets` writes the digest of the joint partition nets under Source/Lib/Nn/models
(Source/Lib/Codec/partition_net.hpp) and the vectors of their test: inputs, and the logits the
float reference below gives them.

The byte layout is specified in Source/Lib/Nn/nn_model.hpp. `run_integer` here is the
reference the C++ integer runtime matches exactly; keep the two in step.

Needs NumPy. The exporter may use floating point; only the library's integer path may not.

Description JSON:

    {
      "feature_set": "name the decision point's feature struct also uses",
      "features": [{"kind": "value" | "pixel", "scale": s, "offset": o}, ...],
      "patch": {"channels": C, "height": H, "width": W,
                "normalisation": [{"kind": "pixel", "scale": s, "offset": o}, ...]},
      "outputs": N,
      "layers": [
        {"type": "dense", "units": N, "weights": "w", "bias": "b", "activation": "relu"},
        {"type": "conv2d", "filters": N, "kernel": [kh, kw], "stride": [sy, sx],
         "padding": [top, left, bottom, right], "weights": "w", "bias": "b",
         "activation": "clipped_relu", "clip": 6.0},
        {"type": "depthwise_conv2d", ...same as conv2d without filters...},
        {"type": "max_pool" | "avg_pool", "kernel": [kh, kw], "stride": [sy, sx]},
        {"type": "concat"}
      ]
    }

A feature's real value is scale * x' + offset, where x' is the integer feature, or for a
"pixel" feature the sample brought to 12 bits (x << (12 - bit_depth)). Weights in the .npz
are [out][in] for dense, [out][in][kh][kw] for conv2d and [channel][kh][kw] for depthwise.
Calibration .npz: "features" [N, F] integers, "patch" [N, C, H, W] samples, "bit_depth" [N].
"""
import argparse
import json
import os
import pathlib
import re
import struct
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
# The avm-enc checkout: beside this repository, or where AVM_ENC_DIR says (a git worktree lives
# elsewhere).
AVM_ENC = os.environ.get("AVM_ENC_DIR", str(ROOT.parent / "av2-ref/avm-enc"))

MODEL_MAGIC = b"SVNN"
MODEL_VERSION = 1
TENSOR_MAGIC = b"SVNT"
TENSOR_VERSION = 1
NAME_SIZE = 32

NUMERIC = {"integer": 0, "float": 1, "external": 2}
LAYER = {"dense": 1, "conv2d": 2, "depthwise_conv2d": 3, "max_pool": 4, "avg_pool": 5, "concat": 6}
LAYER_NAME = {v: k for k, v in LAYER.items()}
ACTIVATION = {"none": 0, "relu": 1, "clipped_relu": 2}
INPUT_KIND = {"value": 0, "pixel": 1}
LINEAR = ("dense", "conv2d", "depthwise_conv2d")

ACT_MAX = 32767  # Every integer tensor is int16; inputs and hidden layers use the full range.
INT32_MAX = 2**31 - 1

DTYPE = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.float32, 6: np.uint16}
DTYPE_CODE = {np.dtype(v): k for k, v in DTYPE.items()}


def fnv1a(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def fixed_name(text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) >= NAME_SIZE:
        raise ValueError(f"name '{text}' longer than {NAME_SIZE - 1} bytes")
    return raw + b"\0" * (NAME_SIZE - len(raw))


def round_shift(v, shift):
    """(v + 2^(shift-1)) >> shift with an arithmetic shift: round half toward +infinity."""
    v = np.asarray(v, dtype=np.int64)
    shift = np.asarray(shift, dtype=np.int64)
    half = np.where(shift > 0, np.left_shift(np.int64(1), np.maximum(shift - 1, 0)), 0)
    return np.right_shift(v + half, shift)


# ---------------------------------------------------------------------------------------------
# Float description: shapes and the float64 forward pass used for calibration.


def layer_geometry(layer: dict) -> tuple[int, int, int, int, tuple[int, int, int, int]]:
    kh, kw = layer.get("kernel", [0, 0])
    sy, sx = layer.get("stride", [1, 1] if layer["type"] != "dense" else [0, 0])
    pad = tuple(layer.get("padding", [0, 0, 0, 0]))
    if layer["type"] in ("dense", "concat"):
        return 0, 0, 0, 0, (0, 0, 0, 0)
    return kh, kw, sy, sx, pad


def input_shape(desc: dict) -> tuple[int, int, int]:
    patch = desc.get("patch")
    if patch:
        return patch["channels"], patch["height"], patch["width"]
    return len(desc["features"]), 1, 1


def to_12_bits(x, kind, bit_depth):
    """x' of the description: the integer feature, or a sample brought to 12 bits."""
    x = np.asarray(x, dtype=np.int64)
    if kind == "pixel":
        return x << (12 - np.asarray(bit_depth, dtype=np.int64)).reshape(-1, *([1] * (x.ndim - 1)))
    return x


def normalise(desc: dict, features, patch, bit_depth, dtype):
    """Real-valued inputs: (features [N, F], patch [N, C, H, W] or None)."""
    f_real = None
    if desc["features"]:
        cols = []
        for i, f in enumerate(desc["features"]):
            x = to_12_bits(features[:, i], f["kind"], bit_depth).astype(dtype)
            cols.append(x * dtype(np.float32(f["scale"])) + dtype(np.float32(f["offset"])))
        f_real = np.stack(cols, axis=1)
    p_real = None
    if desc.get("patch"):
        chans = []
        for c, f in enumerate(desc["patch"]["normalisation"]):
            x = to_12_bits(patch[:, c], f["kind"], bit_depth).astype(dtype)
            chans.append(x * dtype(np.float32(f["scale"])) + dtype(np.float32(f["offset"])))
        p_real = np.stack(chans, axis=1)
    return f_real, p_real


def pool_windows(x, kh, kw, sy, sx):
    """[N, C, Ho, Wo, kh*kw] windows of an unpadded [N, C, H, W] tensor."""
    _, _, h, w = x.shape
    ho, wo = (h - kh) // sy + 1, (w - kw) // sx + 1
    parts = [
        x[:, :, ky : ky + sy * (ho - 1) + 1 : sy, kx : kx + sx * (wo - 1) + 1 : sx]
        for ky in range(kh)
        for kx in range(kw)
    ]
    return np.stack(parts, axis=-1)


def conv_sum(x, weights, bias, kh, kw, sy, sx, pad, depthwise, acc_dtype):
    """Bias plus the taps of a conv2d ([O][C][kh][kw]) or depthwise ([C][kh][kw]) layer."""
    top, left, bottom, right = pad
    x = np.pad(x, ((0, 0), (0, 0), (top, bottom), (left, right)))
    _, _, h, w = x.shape
    ho, wo = (h - kh) // sy + 1, (w - kw) // sx + 1
    n = x.shape[0]
    out_c = weights.shape[0]
    acc = np.broadcast_to(bias.astype(acc_dtype)[None, :, None, None], (n, out_c, ho, wo)).copy()
    for ky in range(kh):
        for kx in range(kw):
            tap = x[:, :, ky : ky + sy * (ho - 1) + 1 : sy, kx : kx + sx * (wo - 1) + 1 : sx]
            tap = tap.astype(acc_dtype)
            if depthwise:
                acc += tap * weights[:, ky, kx].astype(acc_dtype)[None, :, None, None]
            else:
                acc += np.einsum("nchw,oc->nohw", tap, weights[:, :, ky, kx].astype(acc_dtype))
    return acc


def activate(v, layer):
    act = layer.get("activation", "none")
    if act == "relu":
        return np.maximum(v, 0)
    if act == "clipped_relu":
        return np.clip(v, 0, layer["clip"])
    return v


def float_forward(desc: dict, weights: dict, features, patch, bit_depth):
    """float64 forward pass; returns the list of tensors: input, then each layer's output."""
    f_real, p_real = normalise(desc, features, patch, bit_depth, np.float64)
    x = p_real if p_real is not None else f_real.reshape(f_real.shape[0], -1, 1, 1)
    tensors = [x]
    for layer in desc["layers"]:
        kind = layer["type"]
        kh, kw, sy, sx, pad = layer_geometry(layer)
        if kind == "dense":
            w = weights[layer["weights"]].astype(np.float64)
            b = weights[layer["bias"]].astype(np.float64)
            x = activate(x.reshape(x.shape[0], -1) @ w.T + b, layer)[:, :, None, None]
        elif kind in ("conv2d", "depthwise_conv2d"):
            w = weights[layer["weights"]].astype(np.float64)
            b = weights[layer["bias"]].astype(np.float64)
            x = conv_sum(x, w, b, kh, kw, sy, sx, pad, kind == "depthwise_conv2d", np.float64)
            x = activate(x, layer)
        elif kind == "max_pool":
            x = pool_windows(x, kh, kw, sy, sx).max(axis=-1)
        elif kind == "avg_pool":
            x = pool_windows(x, kh, kw, sy, sx).mean(axis=-1)
        elif kind == "concat":
            x = np.concatenate([x.reshape(x.shape[0], -1), f_real], axis=1)[:, :, None, None]
        tensors.append(x)
    return tensors


# ---------------------------------------------------------------------------------------------
# Writing model files.


def model_header(numeric: str, body: bytes) -> bytes:
    size = 16 + len(body)
    return MODEL_MAGIC + struct.pack("<HBBII", MODEL_VERSION, NUMERIC[numeric], 0, size, fnv1a(body)) + body


def signature_bytes(desc: dict) -> bytes:
    patch = desc.get("patch") or {"channels": 0, "height": 0, "width": 0, "normalisation": []}
    out = fixed_name(desc["feature_set"])
    out += struct.pack(
        "<HHHHHH",
        len(desc["features"]),
        patch["channels"],
        patch["height"],
        patch["width"],
        desc["outputs"],
        len(desc["layers"]),
    )
    for f in desc["features"] + patch["normalisation"]:
        out += struct.pack("<B3xff", INPUT_KIND[f["kind"]], f["scale"], f["offset"])
    return out


def layer_header(layer: dict, out_channels: int) -> bytes:
    kh, kw, sy, sx, pad = layer_geometry(layer)
    return struct.pack(
        "<BBHBBBBBBBB",
        LAYER[layer["type"]],
        ACTIVATION[layer.get("activation", "none")],
        out_channels,
        kh,
        kw,
        sy,
        sx,
        *pad,
    )


def out_channels_of(layer: dict, weights: dict) -> int:
    if layer["type"] in LINEAR:
        return weights[layer["bias"]].shape[0]
    return 0


def float_model_bytes(desc: dict, weights: dict) -> bytes:
    body = signature_bytes(desc)
    for layer in desc["layers"]:
        body += layer_header(layer, out_channels_of(layer, weights))
        if layer["type"] in LINEAR:
            clip = layer.get("clip", 0.0) if layer.get("activation") == "clipped_relu" else 0.0
            body += struct.pack("<f", clip)
            body += weights[layer["weights"]].astype("<f4").tobytes()
            body += weights[layer["bias"]].astype("<f4").tobytes()
    return model_header("float", body)


def external_model_bytes(desc: dict, runner: str, payload: bytes) -> bytes:
    body = signature_bytes({**desc, "layers": []})
    body += fixed_name(runner) + struct.pack("<I", len(payload)) + payload
    return model_header("external", body)


def fixed_point(real: float, limit: int, max_shift: int) -> tuple[int, int]:
    """(mul, shift) with mul ~= real * 2^shift, |mul| <= limit and the largest such shift."""
    for shift in range(max_shift, -1, -1):
        mul = round(real * 2.0**shift)
        if abs(mul) <= limit:
            return mul, shift
    raise ValueError(f"{real} does not fit a fixed-point multiplier below {limit}")


def input_quant(norm: dict, scale_out: float) -> tuple[int, int, int]:
    """(mul, add, shift) so that round_shift(x' * mul + add, shift) ~= real / scale_out."""
    mul_real = float(np.float32(norm["scale"])) / scale_out
    add_real = float(np.float32(norm["offset"])) / scale_out
    for shift in range(61, -1, -1):
        mul = round(mul_real * 2.0**shift)
        add = round(add_real * 2.0**shift)
        if abs(mul) <= 2**30 and abs(add) <= 2**61:
            return mul, add, shift
    raise ValueError("input normalisation out of range")


def max_abs(t) -> float:
    m = float(np.max(np.abs(t))) if t.size else 0.0
    return m if m > 0 else 1.0


def choose_scales(desc: dict, tensors: list, f_real, frac_bits: int) -> tuple[list, float]:
    """Scale of every tensor (input, then each layer's output) and of the feature vector."""
    layers = desc["layers"]
    scales = [max_abs(tensors[0]) / ACT_MAX]
    for i, layer in enumerate(layers):
        if layer["type"] in LINEAR:
            if layer.get("activation") == "clipped_relu":
                scales.append(layer["clip"] / ACT_MAX)
            else:
                scales.append(max_abs(tensors[i + 1]) / ACT_MAX)
        else:
            scales.append(scales[i])
    feature_scale = scales[0]
    concat = [i for i, layer in enumerate(layers) if layer["type"] == "concat"]
    if concat and desc.get("patch"):
        c = concat[0]
        producers = [i for i in range(c) if layers[i]["type"] in LINEAR]
        if producers:
            # The branch's last linear layer and the features share the concatenated scale.
            shared = max(max_abs(tensors[c]), max_abs(f_real)) / ACT_MAX
            for t in range(producers[-1] + 1, c + 2):
                scales[t] = shared
        feature_scale = scales[c]
        for t in range(c + 1, len(scales)):
            if layers[t - 1]["type"] not in LINEAR:
                scales[t] = scales[t - 1]
            else:
                break
    last_linear = max(i for i, layer in enumerate(layers) if layer["type"] in LINEAR)
    scales[last_linear + 1] = 2.0**-frac_bits
    for t in range(last_linear + 2, len(scales)):
        scales[t] = scales[t - 1]
    return scales, feature_scale


def output_frac_bits(tensors: list, desc: dict) -> int:
    largest = max_abs(tensors[-1])
    frac = int(np.floor(np.log2(ACT_MAX / largest)))
    return max(-15, min(30, frac))


def quantise_weights(w, b, s_in: float, amax: int, bits: int):
    """Symmetric per-output-channel quantisation: (int weights, int bias, scale per channel).

    Each channel takes the finest scale that keeps |weights| within `bits` and the worst case
    |bias| + sum |weight| * amax within int32, so no partial sum can overflow in any order."""
    limit = 2 ** (bits - 1) - 1
    flat = w.reshape(w.shape[0], -1).astype(np.float64)
    b = b.astype(np.float64)
    peak = np.max(np.abs(flat), axis=1)
    # Rounding can add 1/2 to each weight and to the bias; keep that much in reserve.
    budget = INT32_MAX - (flat.shape[1] * 0.5 * amax + 1)
    by_bound = (np.abs(b) / s_in + np.abs(flat).sum(axis=1) * amax) / budget
    scale = np.maximum(peak / limit, by_bound)
    scale = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.round(flat / scale[:, None]), -limit, limit).astype(np.int64)
    bq = np.round(b / (s_in * scale)).astype(np.int64)
    worst = np.abs(bq) + np.abs(q).sum(axis=1) * amax
    if np.any(worst > INT32_MAX):
        raise AssertionError("weight scale left no room for the int32 bound")
    return q.reshape(w.shape), bq, scale


def integer_model_bytes(desc: dict, weights: dict, calibration: dict, weight_bits: int = 16) -> bytes:
    features = calibration["features"]
    patch = calibration.get("patch")
    bit_depth = calibration["bit_depth"]
    tensors = float_forward(desc, weights, features, patch, bit_depth)
    f_real, _ = normalise(desc, features, patch, bit_depth, np.float64)
    frac = output_frac_bits(tensors, desc)
    scales, feature_scale = choose_scales(desc, tensors, f_real, frac)
    patch_scale = scales[0] if desc.get("patch") else None
    if not desc.get("patch"):
        feature_scale = scales[0]

    body = signature_bytes(desc)
    body += struct.pack("<hhb3x", -ACT_MAX, ACT_MAX, frac)
    patch_norm = desc["patch"]["normalisation"] if desc.get("patch") else []
    for norm in desc["features"]:
        mul, add, shift = input_quant(norm, feature_scale)
        body += struct.pack("<iB3xq", mul, shift, add)
    for norm in patch_norm:
        mul, add, shift = input_quant(norm, patch_scale)
        body += struct.pack("<iB3xq", mul, shift, add)

    amax = ACT_MAX
    for i, layer in enumerate(desc["layers"]):
        body += layer_header(layer, out_channels_of(layer, weights))
        if layer["type"] not in LINEAR:
            continue
        s_in, s_out = scales[i], scales[i + 1]
        wq, bq, s_w = quantise_weights(
            weights[layer["weights"]], weights[layer["bias"]], s_in, amax, weight_bits
        )
        act = layer.get("activation", "none")
        lo = 0 if act in ("relu", "clipped_relu") else -ACT_MAX
        hi = ACT_MAX
        if act == "clipped_relu":
            hi = min(ACT_MAX, round(layer["clip"] / s_out))
        body += struct.pack("<hh", lo, hi)
        body += wq.astype("<i2").tobytes()
        body += bq.astype("<i4").tobytes()
        for c in range(wq.shape[0]):
            mul, shift = fixed_point(s_in * s_w[c] / s_out, INT32_MAX, 62)
            body += struct.pack("<iB3x", mul, shift)
    return model_header("integer", body)


# ---------------------------------------------------------------------------------------------
# Reading model files and the reference inference.


class Cursor:
    def __init__(self, data: bytes, pos: int = 0):
        self.data = data
        self.pos = pos

    def take(self, fmt: str):
        values = struct.unpack_from("<" + fmt, self.data, self.pos)
        self.pos += struct.calcsize("<" + fmt)
        return values

    def array(self, dtype: str, count: int):
        a = np.frombuffer(self.data, dtype=dtype, count=count, offset=self.pos)
        self.pos += a.nbytes
        return a

    def name(self) -> str:
        raw = self.data[self.pos : self.pos + NAME_SIZE]
        self.pos += NAME_SIZE
        return raw.split(b"\0", 1)[0].decode("ascii")


def parse_model(data: bytes) -> dict:
    """The model as a dict, with shapes derived. Light checks; the C++ loader is strict."""
    if data[:4] != MODEL_MAGIC:
        raise ValueError("not a model file")
    version, numeric, _, size, checksum = struct.unpack_from("<HBBII", data, 4)
    if version != MODEL_VERSION or size != len(data) or fnv1a(data[16:]) != checksum:
        raise ValueError("bad model header")
    numeric = {v: k for k, v in NUMERIC.items()}[numeric]
    cur = Cursor(data, 16)
    m = {"numeric": numeric, "feature_set": cur.name()}
    f, pc, ph, pw, outputs, layer_count = cur.take("HHHHHH")
    m.update(features=f, patch=(pc, ph, pw), outputs=outputs)
    m["normalisation"] = [cur.take("B3xff") for _ in range(f + pc)]
    if numeric == "integer":
        m["input_min"], m["input_max"], m["frac_bits"] = cur.take("hhb3x")
        m["input_quant"] = [cur.take("iB3xq") for _ in range(f + pc)]
    if numeric == "external":
        m["runner"] = cur.name()
        (n,) = cur.take("I")
        m["payload"] = data[cur.pos : cur.pos + n]
        return m
    shape = (pc, ph, pw) if pc else (f, 1, 1)
    m["layers"] = []
    for _ in range(layer_count):
        kind, act, out_c, kh, kw, sy, sx, pt, pl, pb, pr = cur.take("BBHBBBBBBBB")
        layer = {"type": LAYER_NAME[kind], "activation": act, "kernel": (kh, kw)}
        layer.update(stride=(sy, sx), padding=(pt, pl, pb, pr), input=shape)
        c, h, w = shape
        if layer["type"] == "dense":
            n_w, shape = out_c * c * h * w, (out_c, 1, 1)
        elif layer["type"] in ("conv2d", "depthwise_conv2d"):
            per = c if layer["type"] == "conv2d" else 1
            n_w = out_c * per * kh * kw
            shape = (out_c, (h + pt + pb - kh) // sy + 1, (w + pl + pr - kw) // sx + 1)
        elif layer["type"] in ("max_pool", "avg_pool"):
            shape = (c, (h - kh) // sy + 1, (w - kw) // sx + 1)
        else:
            shape = (c * h * w + f, 1, 1)
        layer["output"] = shape
        if layer["type"] in LINEAR:
            if numeric == "integer":
                layer["min"], layer["max"] = cur.take("hh")
                layer["weights"] = cur.array("<i2", n_w).astype(np.int64)
                layer["bias"] = cur.array("<i4", out_c).astype(np.int64)
                rq = [cur.take("iB3x") for _ in range(out_c)]
                layer["mul"] = np.array([r[0] for r in rq], dtype=np.int64)
                layer["shift"] = np.array([r[1] for r in rq], dtype=np.int64)
            else:
                (layer["clip"],) = cur.take("f")
                layer["weights"] = cur.array("<f4", n_w)
                layer["bias"] = cur.array("<f4", out_c)
        m["layers"].append(layer)
    if cur.pos != len(data):
        raise ValueError("trailing bytes")
    return m


def model_inputs(m: dict, features, patch, bit_depth):
    kinds = [{0: "value", 1: "pixel"}[n[0]] for n in m["normalisation"]]
    f = m["features"]
    feats = None
    if f:
        feats = np.stack([to_12_bits(features[:, i], kinds[i], bit_depth) for i in range(f)], axis=1)
    pat = None
    if m["patch"][0]:
        pat = np.stack(
            [to_12_bits(patch[:, c], kinds[f + c], bit_depth) for c in range(m["patch"][0])], axis=1
        )
    return feats, pat


def quantise_inputs(m: dict, x, first: int):
    """Integer input quantisation of x' [N, k, ...] with maps first .. first + k - 1."""
    out = np.empty(x.shape, dtype=np.int64)
    for i in range(x.shape[1]):
        mul, shift, add = m["input_quant"][first + i]
        out[:, i] = round_shift(x[:, i] * mul + add, shift)
    return np.clip(out, m["input_min"], m["input_max"])


def requantise(acc, layer, channel_axis: int):
    shape = [1] * acc.ndim
    shape[channel_axis] = -1
    mul = layer["mul"].reshape(shape)
    shift = layer["shift"].reshape(shape)
    if np.any(np.abs(acc) > INT32_MAX):
        raise AssertionError("accumulator left int32")
    return np.clip(round_shift(acc * mul, shift), layer["min"], layer["max"])


def run_integer(m: dict, features, patch, bit_depth):
    """Reference integer inference: int16 scores [N, outputs]. The C++ runtime equals it."""
    feats, pat = model_inputs(m, features, patch, bit_depth)
    f = m["features"]
    q_feats = quantise_inputs(m, feats, 0) if f else None
    x = quantise_inputs(m, pat, f) if pat is not None else q_feats.reshape(q_feats.shape[0], -1, 1, 1)
    for layer in m["layers"]:
        kind = layer["type"]
        kh, kw = layer["kernel"]
        sy, sx = layer["stride"]
        c_out = layer["output"][0]
        if kind == "dense":
            flat = x.reshape(x.shape[0], -1)
            w = layer["weights"].reshape(c_out, -1)
            x = requantise(flat @ w.T + layer["bias"], layer, 1)[:, :, None, None]
        elif kind in ("conv2d", "depthwise_conv2d"):
            c_in = layer["input"][0]
            w = layer["weights"].reshape(c_out, c_in, kh, kw) if kind == "conv2d" else layer[
                "weights"
            ].reshape(c_out, kh, kw)
            acc = conv_sum(
                x, w, layer["bias"], kh, kw, sy, sx, layer["padding"], kind != "conv2d", np.int64
            )
            x = requantise(acc, layer, 1)
        elif kind == "max_pool":
            x = pool_windows(x, kh, kw, sy, sx).max(axis=-1)
        elif kind == "avg_pool":
            n = kh * kw
            x = (2 * pool_windows(x, kh, kw, sy, sx).sum(axis=-1) + n) // (2 * n)
        elif kind == "concat":
            x = np.concatenate([x.reshape(x.shape[0], -1), q_feats], axis=1)[:, :, None, None]
    return x.reshape(x.shape[0], -1).astype(np.int16)


def run_float(m: dict, features, patch, bit_depth):
    """float32 inference of a float model file. The C++ float runtime agrees within rounding."""
    feats, pat = model_inputs(m, features, patch, bit_depth)
    f = m["features"]
    norm = m["normalisation"]

    def real(x, first):
        out = np.empty(x.shape, dtype=np.float32)
        for i in range(x.shape[1]):
            _, scale, offset = norm[first + i]
            out[:, i] = x[:, i].astype(np.float32) * np.float32(scale) + np.float32(offset)
        return out

    r_feats = real(feats, 0) if f else None
    x = real(pat, f) if pat is not None else r_feats.reshape(r_feats.shape[0], -1, 1, 1)
    for layer in m["layers"]:
        kind = layer["type"]
        kh, kw = layer["kernel"]
        sy, sx = layer["stride"]
        c_out = layer["output"][0]
        act = {0: "none", 1: "relu", 2: "clipped_relu"}[layer["activation"]]
        spec = {"activation": act, "clip": layer.get("clip", 0.0)}
        if kind == "dense":
            w = layer["weights"].reshape(c_out, -1)
            x = activate(x.reshape(x.shape[0], -1) @ w.T + layer["bias"], spec)[:, :, None, None]
        elif kind in ("conv2d", "depthwise_conv2d"):
            c_in = layer["input"][0]
            shape = (c_out, c_in, kh, kw) if kind == "conv2d" else (c_out, kh, kw)
            acc = conv_sum(
                x,
                layer["weights"].reshape(shape),
                layer["bias"],
                kh,
                kw,
                sy,
                sx,
                layer["padding"],
                kind != "conv2d",
                np.float32,
            )
            x = activate(acc, spec)
        elif kind == "max_pool":
            x = pool_windows(x, kh, kw, sy, sx).max(axis=-1)
        elif kind == "avg_pool":
            x = pool_windows(x, kh, kw, sy, sx).sum(axis=-1) / np.float32(kh * kw)
        elif kind == "concat":
            x = np.concatenate([x.reshape(x.shape[0], -1), r_feats], axis=1)[:, :, None, None]
        x = x.astype(np.float32)
    return x.reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------------------------
# Tensor files: picture records of named tensors (layout in Source/Lib/Nn/tensor_file.hpp).


def tensor_file_header(producer: str) -> bytes:
    return TENSOR_MAGIC + struct.pack("<HH", TENSOR_VERSION, 0) + fixed_name(producer)


def tensor_record(picture: int, tensors: dict) -> bytes:
    body = struct.pack("<QI", picture, len(tensors))
    for name, array in tensors.items():
        array = np.ascontiguousarray(array)
        if array.ndim > 4:
            raise ValueError("a tensor has at most four dimensions")
        dims = list(array.shape) + [0] * (4 - array.ndim)
        code = DTYPE_CODE[array.dtype]
        body += fixed_name(name) + struct.pack("<BB2x4I", code, array.ndim, *dims)
        body += array.astype(array.dtype.newbyteorder("<")).tobytes()
    return struct.pack("<I", len(body) + 4) + body + struct.pack("<I", fnv1a(body))


def write_tensor_file(path: pathlib.Path, producer: str, records: list) -> None:
    with open(path, "wb") as f:
        f.write(tensor_file_header(producer))
        for picture, tensors in records:
            f.write(tensor_record(picture, tensors))


def read_tensor_file(path: pathlib.Path) -> tuple[str, list]:
    data = path.read_bytes()
    if data[:4] != TENSOR_MAGIC:
        raise ValueError("not a tensor file")
    producer = Cursor(data, 8).name()
    pos = 8 + NAME_SIZE
    records = []
    while pos < len(data):
        (size,) = struct.unpack_from("<I", data, pos)
        body = data[pos + 4 : pos + size]
        (checksum,) = struct.unpack_from("<I", data, pos + size)
        if fnv1a(body) != checksum:
            raise ValueError("record checksum")
        cur = Cursor(body)
        picture, count = cur.take("QI")
        tensors = {}
        for _ in range(count):
            name = cur.name()
            code, rank, *dims = cur.take("BB2x4I")
            shape = tuple(dims[:rank])
            tensors[name] = cur.array(np.dtype(DTYPE[code]).newbyteorder("<"), int(np.prod(shape))).reshape(
                shape
            )
        records.append((picture, tensors))
        pos += 4 + size
    return producer, records


# ---------------------------------------------------------------------------------------------
# AVM's intra mode MLP (avm-enc/av2/encoder/intra_mode_mlp*.{c,h}).

AVM_INTRA_FEATURE_SET = "avm_intra_mode_mlp_v1"
HOG_ONE = 1 << 16  # HOG bins reach the model as Q16 fractions of the total gradient.


def read_avm_arrays(path: pathlib.Path) -> tuple[dict, dict]:
    text = path.read_text(encoding="utf-8")
    defines = {k: float(v.rstrip("f")) for k, v in re.findall(r"#define (\w+) ([\d.]+f?)\n", text)}
    arrays = {}
    for name, count, values in re.findall(r"static const float (\w+)\[(\d+)\] = \{(.*?)\};", text, re.S):
        a = np.array([float(v.rstrip("f")) for v in re.findall(r"-?[\d.]+(?:e-?\d+)?f?", values)], dtype=np.float32)
        if a.size != int(count):
            raise ValueError(f"{name}: {a.size} values, {count} declared")
        arrays[name] = a
    return defines, arrays


def avm_intra_description(defines: dict, arrays: dict) -> tuple[dict, dict]:
    dims = [int(defines[k]) for k in ("MLP_INPUT_DIM", "MLP_H1_DIM", "MLP_H2_DIM", "MLP_H3_DIM", "MLP_OUTPUT_DIM")]
    weights = {}
    layers = []
    for i in range(4):
        w = arrays[f"mlp_w{i + 1}"].reshape(dims[i], dims[i + 1]).T  # AVM stores [in][out].
        weights[f"w{i + 1}"] = np.ascontiguousarray(w)
        weights[f"b{i + 1}"] = arrays[f"mlp_b{i + 1}"]
        layers.append(
            {
                "type": "dense",
                "units": dims[i + 1],
                "weights": f"w{i + 1}",
                "bias": f"b{i + 1}",
                "activation": "relu" if i < 3 else "none",
            }
        )
    # The 8x8 downsampled block is given as samples: x << (12 - bd) / 4092 is AVM's
    # x / ((1 << bd) - 1) exactly at 10 bits and within 0.3% at 8 bits.
    features = [{"kind": "pixel", "scale": 1.0 / 4092.0, "offset": 0.0} for _ in range(64)]
    mode = {"kind": "value", "scale": 1.0 / defines["MLP_NORM_NEIGHBOR_MODE"], "offset": 0.0}
    delta = {
        "kind": "value",
        "scale": 1.0 / defines["MLP_NORM_DELTA_RANGE"],
        "offset": defines["MLP_NORM_DELTA_OFFSET"] / defines["MLP_NORM_DELTA_RANGE"],
    }
    features += [mode, delta, mode, delta]
    features += [
        {"kind": "value", "scale": 1.0 / defines["MLP_NORM_BW"], "offset": 0.0},
        {"kind": "value", "scale": 1.0 / defines["MLP_NORM_BH"], "offset": 0.0},
        {"kind": "value", "scale": 1.0 / defines["MLP_NORM_QP"], "offset": 0.0},
        {"kind": "value", "scale": 1.0, "offset": 0.0},
    ]
    features += [{"kind": "value", "scale": 1.0 / HOG_ONE, "offset": 0.0} for _ in range(32)]
    desc = {"feature_set": AVM_INTRA_FEATURE_SET, "features": features, "outputs": dims[4], "layers": layers}
    return desc, weights


def avm_float_logits(features_real, arrays: dict, dims: list) -> np.ndarray:
    """AVM's av2_intra_mlp_layer_c in float32: sum = bias, then += in[j] * w[j][i] for each j
    in order, with no fused multiply-add. Bit-exact with AVM built with -ffp-contract=off."""
    x = features_real.astype(np.float32)
    for i in range(4):
        w = arrays[f"mlp_w{i + 1}"].reshape(dims[i], dims[i + 1])
        s = np.broadcast_to(arrays[f"mlp_b{i + 1}"], (x.shape[0], dims[i + 1])).copy()
        for j in range(dims[i]):
            s += x[:, j : j + 1] * w[j][None, :]
        x = np.maximum(s, np.float32(0)) if i < 3 else s
    return x


def avm_intra_features(block, bd: int, qp: int, above, left, is_inter: int):
    """AVM's intra_mode_mlp_prepare_features on one block, returning (integer features in the
    model's units, AVM's float features)."""
    bh, bw = block.shape
    rows = (np.arange(8) * bh) >> 3
    cols = (np.arange(8) * bw) >> 3
    down = block[np.ix_(rows, cols)].astype(np.int64).reshape(64)
    a_mode, a_delta = (13, 0) if above[0] < 0 else above
    l_mode, l_delta = (13, 0) if left[0] < 0 else left
    s = block.astype(np.int64)
    c = s[1:-1, 1:-1]
    dx = s[:-2, 2:] + 2 * s[1:-1, 2:] + s[2:, 2:] - s[:-2, :-2] - 2 * s[1:-1, :-2] - s[2:, :-2]
    dy = s[2:, :-2] + 2 * s[2:, 1:-1] + s[2:, 2:] - s[:-2, :-2] - 2 * s[:-2, 1:-1] - s[:-2, 2:]
    del c
    mag = np.abs(dx) + np.abs(dy)
    hog = np.zeros(32, dtype=np.float64)
    total = 0.1 + float(mag.sum())
    vertical = (dx == 0) & (dy != 0)
    hog[0] += float((mag[vertical] // 2).sum())
    hog[31] += float((mag[vertical] // 2).sum())
    other = dx != 0
    angle = np.arctan2(dy[other].astype(np.float32), dx[other].astype(np.float32)).astype(np.float32)
    angle = np.where(angle < 0, angle + np.float32(3.14159265), angle)
    bins = np.clip((angle * np.float32(32.0) / np.float32(3.14159265)).astype(np.int64), 0, 31)
    np.add.at(hog, bins, mag[other].astype(np.float64))
    hog_frac = hog / total
    ints = np.concatenate(
        [down, [a_mode, a_delta, l_mode, l_delta, bw, bh, qp, is_inter], np.round(hog_frac * HOG_ONE)]
    ).astype(np.int64)
    real = np.concatenate(
        [
            down / float((1 << bd) - 1),
            [a_mode / 13.0, (a_delta + 3.0) / 6.0, l_mode / 13.0, (l_delta + 3.0) / 6.0],
            [bw / 128.0, bh / 128.0, qp / 255.0, float(is_inter)],
            hog_frac,
        ]
    ).astype(np.float32)
    return ints, real


def read_y4m_luma(path: pathlib.Path, frames: int):
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").split()
        width = int(next(t[1:] for t in header if t.startswith("W")))
        height = int(next(t[1:] for t in header if t.startswith("H")))
        frame_bytes = width * height * 2 * 3 // 2
        for _ in range(frames):
            f.readline()
            data = f.read(frame_bytes)
            yield np.frombuffer(data[: width * height * 2], dtype="<u2").reshape(height, width)


def avm_intra_inputs(rng, clips: list, count: int):
    """Integer and AVM float features: blocks of real clips when given, else synthetic."""
    sizes = [4, 8, 16, 32, 64]
    ints, reals, depths = [], [], []
    sources = []
    for clip in clips:
        sources += list(read_y4m_luma(clip, 2))
    while len(ints) < count:
        bw, bh = int(rng.choice(sizes)), int(rng.choice(sizes))
        if sources:
            plane = sources[int(rng.integers(len(sources)))]
            y = int(rng.integers(0, plane.shape[0] - bh))
            x = int(rng.integers(0, plane.shape[1] - bw))
            block, bd = plane[y : y + bh, x : x + bw], 10
        else:
            bd = int(rng.choice([8, 10]))
            yy, xx = np.mgrid[0:bh, 0:bw]
            angle = rng.uniform(0, np.pi)
            ramp = (np.cos(angle) * xx + np.sin(angle) * yy) * rng.uniform(0, 8)
            block = ramp + rng.normal(0, rng.uniform(0, 20), (bh, bw)) + rng.uniform(0, 1 << bd)
            block = np.clip(np.round(block), 0, (1 << bd) - 1).astype(np.int64)
        above = (int(rng.integers(-1, 13)), int(rng.integers(-3, 4)))
        left = (int(rng.integers(-1, 13)), int(rng.integers(-3, 4)))
        i, r = avm_intra_features(block, bd, int(rng.integers(0, 256)), above, left, int(rng.integers(2)))
        ints.append(i)
        reals.append(r)
        depths.append(bd)
    return np.array(ints), np.array(reals), np.array(depths)


def topk(scores, k: int):
    """Indices of the k largest scores, ties to the lower index (as the C++ top_k)."""
    order = np.argsort(-scores.astype(np.float64), axis=1, kind="stable")
    return order[:, :k]


def agreement(a, b, k: int = 5) -> dict:
    ta, tb = topk(a, k), topk(b, k)
    return {
        "top1": float(np.mean(ta[:, 0] == tb[:, 0])),
        "top1_in_topk": float(np.mean([ta[n, 0] in tb[n] for n in range(len(a))])),
        "topk_same_set": float(np.mean([set(ta[n]) == set(tb[n]) for n in range(len(a))])),
    }


def command_avm_intra_mlp(args) -> int:
    weights_h = pathlib.Path(args.avm_enc) / "av2/encoder/intra_mode_mlp_weights.h"
    defines, arrays = read_avm_arrays(weights_h)
    desc, weights = avm_intra_description(defines, arrays)
    dims = [int(defines[k]) for k in ("MLP_INPUT_DIM", "MLP_H1_DIM", "MLP_H2_DIM", "MLP_H3_DIM", "MLP_OUTPUT_DIM")]
    rng = np.random.default_rng(20261209)
    clips = [pathlib.Path(c) for c in args.clip]
    cal_i, _, cal_bd = avm_intra_inputs(rng, clips, 2000)
    calibration = {"features": cal_i, "patch": None, "bit_depth": cal_bd}
    results = {}
    for bits in (8, 10, 12, 16):
        results[bits] = integer_model_bytes(desc, weights, calibration, bits)
    float_bytes = float_model_bytes(desc, weights)
    float_model = parse_model(float_bytes)

    report = {}
    sets = {"synthetic 8- and 10-bit blocks": []}
    if clips:
        sets["10-bit clip blocks"] = clips
    for label, sources in sets.items():
        ints, reals, bd = avm_intra_inputs(rng, sources, args.count)
        avm = avm_float_logits(reals, arrays, dims)
        flt = run_float(float_model, ints, None, bd)
        report[label] = {"float vs AVM": agreement(flt, avm)}
        for bits, data in results.items():
            q = run_integer(parse_model(data), ints, None, bd)
            report[label][f"int{bits} vs AVM"] = agreement(q, avm)
            report[label][f"int{bits} vs float"] = agreement(q, flt)
    print(json.dumps(report, indent=2))

    int_bytes = results[args.weight_bits]
    if args.write:
        (ROOT / "Source/Lib/Nn/avm_intra_mode_mlp.nynn").write_bytes(int_bytes)
        ints, _, bd = avm_intra_inputs(rng, clips, 96)
        # Extremes: every sample at 0 and at the 10-bit maximum, every other feature at 0 and
        # at its largest legal value.
        low = np.zeros((1, 104), dtype=np.int64)
        high = np.concatenate([[1023] * 64, [13, 3, 13, 3, 128, 128, 255, 1], [HOG_ONE] * 32])[None, :]
        ints = np.concatenate([ints, low, high])
        bd = np.concatenate([bd, [10, 10]])
        record = {
            "float_model": np.frombuffer(float_bytes, dtype=np.uint8),
            "features": ints.astype(np.int32),
            "bit_depth": bd.astype(np.uint8),
            "int_scores": run_integer(parse_model(int_bytes), ints, None, bd),
            "float_scores": run_float(float_model, ints, None, bd),
            # 1 for a block of the clip, 0 for the two extremes, which only test exactness.
            "realistic": np.concatenate([np.ones(len(ints) - 2), np.zeros(2)]).astype(np.uint8),
        }
        path = ROOT / "test/Nn/vectors/avm_intra_mode_mlp.svnt"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_tensor_file(path, "nn_export.py avm-intra-mlp", [(0, record)])
        print(f"wrote Source/Lib/Nn/avm_intra_mode_mlp.nynn ({len(int_bytes)} bytes) and {path.relative_to(ROOT)}")
    return 0


# ---------------------------------------------------------------------------------------------
# The other AVM models the encoder can feed: the transform type networks
# (av2/encoder/tx_prune_model_weights.h, prune_tx_2D of tx_search.c) and the partition MLPs
# (partition_mlp_{kf,inter}_weights.h, partition_mlp.c). The order is that of `AvmModel` in
# Source/Lib/Nn/avm_models.hpp, after the intra mode MLP.

LEARNED_ONE = 1 << 16  # Codec/learned_features.hpp: a fraction of 1, and the scale of a logarithm.
AVM_TX_SIZES = ("4x4", "8x8", "16x16", "4x8", "8x4", "8x16", "16x8", "4x16", "16x4")


def dense_stack(tensors: list, activation_last: str = "none") -> tuple[list, dict]:
    """Layers and weights of a stack of dense layers given as [(w [out][in], b), ...]."""
    layers, weights = [], {}
    for i, (w, b) in enumerate(tensors):
        weights[f"w{i}"] = np.ascontiguousarray(w, dtype=np.float32)
        weights[f"b{i}"] = np.asarray(b, dtype=np.float32)
        last = i == len(tensors) - 1
        layers.append(
            {
                "type": "dense",
                "units": int(w.shape[0]),
                "weights": f"w{i}",
                "bias": f"b{i}",
                "activation": activation_last if last else "relu",
            }
        )
    return layers, weights


def avm_model_list(avm_enc: pathlib.Path) -> list:
    """Every model `avm-models` exports: name, description, weights, AVM's output rounding and
    the largest legal value of each feature."""
    encoder = avm_enc / "av2/encoder"
    models = []

    _, arrays = read_avm_arrays(encoder / "tx_prune_model_weights.h")
    fraction = {"kind": "value", "scale": 1.0 / LEARNED_ONE, "offset": 0.0}
    for size in AVM_TX_SIZES:
        # 16x16 has one network for both directions.
        for direction in ("",) if size == "16x16" else ("_hor", "_ver"):
            stem = f"{size}{direction}"
            tensors = []
            for layer in (0, 1):
                b = arrays[f"av2_tx_type_nn_bias_{stem}_layer{layer}"]
                w = arrays[f"av2_tx_type_nn_weights_{stem}_layer{layer}"].reshape(b.size, -1)
                tensors.append((w, b))
            inputs = tensors[0][0].shape[1]
            layers, weights = dense_stack(tensors)
            models.append(
                {
                    "name": f"avm_tx_type_{stem}",
                    "desc": {
                        "feature_set": f"avm_tx_type_{inputs}_v1",
                        "features": [fraction] * inputs,
                        "outputs": 4,
                        "layers": layers,
                    },
                    "weights": weights,
                    # av2_nn_predict(..., reduce_prec = 1) rounds its outputs to 1/512.
                    "round_512": True,
                    "largest": [LEARNED_ONE] * inputs,
                }
            )

    log = 1.0 / LEARNED_ONE
    partition_features = [fraction] * 32 + [
        {"kind": "value", "scale": log / 12.0, "offset": 0.0},  # ln(1 + variance) / 12
        {"kind": "value", "scale": 1.0 / 18.0, "offset": 0.0},  # BLOCK_SIZE / 18
        {"kind": "value", "scale": 1.0 / 255.0, "offset": 0.0},  # qindex / 255
        {"kind": "value", "scale": log / 30.0, "offset": 0.0},  # ln(1 + cost of NONE) / 30
        {"kind": "value", "scale": 0.1, "offset": 0.0},  # (above partition + 1) / 10
        {"kind": "value", "scale": 0.1, "offset": 0.0},  # (left partition + 1) / 10
    ]
    for prefix, name in (("kf", "key"), ("inter", "inter")):
        _, arrays = read_avm_arrays(encoder / f"partition_mlp_{prefix}_weights.h")
        tensors = []
        for layer in (0, 1, 2):
            b = arrays[f"{prefix}_b{layer}"]
            tensors.append((arrays[f"{prefix}_w{layer}"].reshape(b.size, -1), b))
        layers, weights = dense_stack(tensors)
        models.append(
            {
                "name": f"avm_partition_mlp_{name}",
                "desc": {
                    "feature_set": "avm_partition_mlp_v1",
                    "features": partition_features,
                    "outputs": 4,
                    "layers": layers,
                },
                "weights": weights,
                "round_512": False,
                "largest": [LEARNED_ONE] * 32 + [20 * LEARNED_ONE, 18, 255, 44 * LEARNED_ONE, 1, 1],
            }
        )
    return models


def avm_nn_predict(model: dict, features) -> np.ndarray:
    """AVM's av2_nn_predict_c (and partition_mlp.c's forward pass) in float32 on integer
    features: val = bias, then += weight * input for each input in order, ReLU on the hidden
    layers, and for an NN_CONFIG model the outputs rounded to 1/512 as
    av2_nn_output_prec_reduce does (the cast truncates toward zero)."""
    desc = model["desc"]
    scale = np.array([f["scale"] for f in desc["features"]], dtype=np.float64)
    x = (np.asarray(features, dtype=np.float64) * scale).astype(np.float32)
    for layer in desc["layers"]:
        w = model["weights"][layer["weights"]]
        s = np.broadcast_to(model["weights"][layer["bias"]], (x.shape[0], w.shape[0])).copy()
        for j in range(w.shape[1]):
            s += w[:, j][None, :] * x[:, j : j + 1]
        x = np.maximum(s, np.float32(0)) if layer["activation"] == "relu" else s
    if model["round_512"]:
        x = np.trunc(x * np.float32(512) + np.float32(0.5)).astype(np.float32) * np.float32(1.0 / 512)
    return x


def synthetic_inputs(rng, model: dict, count: int) -> np.ndarray:
    """Inputs for a model nothing was recorded for: fractions that sum to 1 where the model
    takes shares, uniform values elsewhere. Good enough to build with, not to calibrate on."""
    largest = np.array(model["largest"], dtype=np.float64)
    x = rng.uniform(0.0, 1.0, (count, largest.size)) * largest
    shares = largest == LEARNED_ONE
    if shares.any():
        raw = rng.dirichlet(np.ones(int(shares.sum())) * 0.5, count) * LEARNED_ONE
        x[:, shares] = raw
    return np.round(x).astype(np.int64)


FNV64_OFFSET = 0xCBF29CE484222325
FNV64_PRIME = 0x100000001B3


def fnv1a64(data: bytes, digest: int) -> int:
    for byte in data:
        digest = ((digest ^ byte) * FNV64_PRIME) & 0xFFFFFFFFFFFFFFFF
    return digest


# Whoever embeds the models or their test vectors asserts these against the embedded bytes. A
# compiler cache that does not follow #embed sees the header change, so it cannot hand back an
# object with older bytes.
DIGEST_HEADER = """#pragma once

#include <cstdint>

// Written by `tools/nn_export.py avm-models --write`: FNV-1a (`embedded_digest`,
// Nn/avm_models.hpp) over the model files in the order of `AvmModel`, and over
// test/Nn/vectors/avm_models.svnt.

namespace nyav2 {{

inline constexpr uint64_t avm_models_digest = 0x{models:016X};
inline constexpr uint64_t avm_model_vectors_digest = 0x{vectors:016X};

}} // namespace nyav2
"""


def command_avm_models(args) -> int:
    models = avm_model_list(pathlib.Path(args.avm_enc))
    recorded = {}
    if args.recorded:
        for path in args.recorded:
            _, records = read_tensor_file(pathlib.Path(path))
            for _, tensors in records:
                for name, value in tensors.items():
                    recorded.setdefault(name, []).append(value.astype(np.int64))
    rng = np.random.default_rng(20261211)
    report = {}
    vector_records = []
    digest = FNV64_OFFSET
    for index, model in enumerate(models):
        name, desc = model["name"], model["desc"]
        if name in recorded:
            inputs = np.concatenate(recorded[name])
            inputs = inputs[rng.permutation(len(inputs))]
            source = "recorded"
        else:
            inputs = synthetic_inputs(rng, model, 4000)
            source = "synthetic"
        # Half calibrates the activation ranges, the other half measures and tests.
        half = max(1, len(inputs) // 2)
        calibrate, held_out = inputs[:half], inputs[half:] if len(inputs) > 1 else inputs
        depth = np.full(len(calibrate), 10)
        int_bytes = integer_model_bytes(
            desc, model["weights"], {"features": calibrate, "patch": None, "bit_depth": depth}, args.weight_bits
        )
        int_model = parse_model(int_bytes)
        held_out = held_out[: args.count]
        depth = np.full(len(held_out), 10)
        avm = avm_nn_predict(model, held_out)
        q = run_integer(int_model, held_out, None, depth)
        real = q.astype(np.float64) / 2.0 ** int_model["frac_bits"]
        report[name] = {
            "inputs": source,
            "calibrated on": int(len(calibrate)),
            "measured on": int(len(held_out)),
            "bytes": len(int_bytes),
            "output_frac_bits": int(int_model["frac_bits"]),
            "largest |AVM logit|": round(float(np.max(np.abs(avm))), 3),
            "mean |error|": round(float(np.mean(np.abs(real - avm))), 5),
            "largest |error|": round(float(np.max(np.abs(real - avm))), 5),
            "saturated outputs": int(np.sum(np.abs(q) >= ACT_MAX)),
            "top-1 agrees": round(float(np.mean(topk(q, 1)[:, 0] == topk(avm, 1)[:, 0])), 4),
        }
        if args.write:
            (ROOT / f"Source/Lib/Nn/models/{name}.nynn").parent.mkdir(parents=True, exist_ok=True)
            (ROOT / f"Source/Lib/Nn/models/{name}.nynn").write_bytes(int_bytes)
            digest = fnv1a64(int_bytes, digest)
            rows = held_out[:62]
            low = np.zeros((1, rows.shape[1]), dtype=np.int64)
            high = np.array(model["largest"], dtype=np.int64)[None, :]
            rows = np.concatenate([rows, low, high])
            depth = np.full(len(rows), 10)
            vector_records.append(
                (
                    index,
                    {
                        "name": np.frombuffer(name.encode("ascii"), dtype=np.uint8),
                        "features": rows.astype(np.int32),
                        "int_scores": run_integer(int_model, rows, None, depth),
                        "avm_scores": avm_nn_predict(model, rows),
                        # 1 for a recorded input, 0 for a synthetic one or an extreme, which
                        # only test exactness.
                        "realistic": np.concatenate(
                            [np.full(len(rows) - 2, 1 if source == "recorded" else 0), np.zeros(2)]
                        ).astype(np.uint8),
                    },
                )
            )
    print(json.dumps(report, indent=2))
    if args.write:
        path = ROOT / "test/Nn/vectors/avm_models.svnt"
        write_tensor_file(path, "nn_export.py avm-models", vector_records)
        (ROOT / "Source/Lib/Nn/models/avm_models_digest.hpp").write_text(
            DIGEST_HEADER.format(models=digest, vectors=fnv1a64(path.read_bytes(), FNV64_OFFSET))
        )
        print(f"wrote {len(models)} models to Source/Lib/Nn/models and {path.relative_to(ROOT)}")
    return 0


# ---------------------------------------------------------------------------------------------
# The joint partition nets (Source/Lib/Codec/partition_net.hpp): float models as they were
# fitted, embedded in the library.

PARTITION_NETS = ("partition_joint_intra", "partition_joint_inter")
PARTITION_NET_ROWS = 48

PARTITION_NETS_HEADER = """#pragma once

#include <cstdint>

// Written by `tools/nn_export.py partition-nets`: FNV-1a (`embedded_digest`, Nn/avm_models.hpp)
// over partition_joint_intra.nynn and then partition_joint_inter.nynn, and over
// test/Codec/vectors/partition_nets.svnt.

namespace nyav2 {{

inline constexpr uint64_t partition_nets_digest = 0x{models:016X};
inline constexpr uint64_t partition_net_vectors_digest = 0x{vectors:016X};

}} // namespace nyav2
"""


def command_partition_nets(_args) -> int:
    rng = np.random.default_rng(20261214)
    digest, records = FNV64_OFFSET, []
    for index, name in enumerate(PARTITION_NETS):
        data = (ROOT / f"Source/Lib/Nn/models/{name}.nynn").read_bytes()
        digest = fnv1a64(data, digest)
        model = parse_model(data)
        # A file normalises an input as x * scale + offset. The rows hold values up to three
        # deviations around each input's mean, and zeros for an input the net does not read.
        scale = np.array([n[1] for n in model["normalisation"]], dtype=np.float64)
        offset = np.array([n[2] for n in model["normalisation"]], dtype=np.float64)
        real = rng.uniform(-3.0, 3.0, (PARTITION_NET_ROWS, len(scale)))
        read = scale != 0
        features = np.zeros(real.shape, dtype=np.int32)
        features[:, read] = np.round((real[:, read] - offset[read]) / scale[read])
        depth = np.full(len(features), 10)
        tensors = {"features": features, "logits": run_float(model, features, None, depth)}
        records.append((index, tensors))
        print(f"{name}: {model['features']} inputs, {int(read.sum())} read, {model['outputs']} outputs")
    path = ROOT / "test/Codec/vectors/partition_nets.svnt"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_tensor_file(path, "nn_export.py partition-nets", records)
    (ROOT / "Source/Lib/Nn/models/partition_nets_digest.hpp").write_text(
        PARTITION_NETS_HEADER.format(models=digest, vectors=fnv1a64(path.read_bytes(), FNV64_OFFSET))
    )
    print(f"wrote {path.relative_to(ROOT)} and the digests")
    return 0


# ---------------------------------------------------------------------------------------------
# Random models of every layer kind, for the C++ tests.


def random_case(rng, index: int) -> tuple[dict, dict, dict]:
    """(description, weights, inputs) of one random model; `index` picks the architecture."""
    def linear(name, shape, out_c):
        return {name + "w": rng.normal(0, 1.0 / np.sqrt(np.prod(shape[1:])), shape).astype(np.float32),
                name + "b": rng.normal(0, 0.3, out_c).astype(np.float32)}

    def feature_list(n):
        out = []
        for _ in range(n):
            if rng.random() < 0.3:
                out.append({"kind": "pixel", "scale": float(rng.uniform(1e-4, 1e-3)), "offset": -0.5})
            else:
                out.append({"kind": "value", "scale": float(rng.uniform(0.001, 0.05)),
                            "offset": float(rng.uniform(-1, 1))})
        return out

    weights = {}
    arch = index % 6
    if arch == 0:  # MLP with every activation.
        f = int(rng.integers(3, 40))
        layers = []
        sizes = [f, int(rng.integers(4, 48)), int(rng.integers(4, 32)), int(rng.integers(2, 16))]
        acts = ["relu", "clipped_relu", "none"]
        for i in range(3):
            weights.update(linear(f"d{i}", (sizes[i + 1], sizes[i]), sizes[i + 1]))
            layers.append({"type": "dense", "units": sizes[i + 1], "weights": f"d{i}w", "bias": f"d{i}b",
                           "activation": acts[i], "clip": float(rng.uniform(0.5, 4))})
        desc = {"features": feature_list(f), "layers": layers, "outputs": sizes[3]}
    else:
        c = int(rng.integers(1, 4))
        h, w = int(rng.integers(5, 17)), int(rng.integers(5, 17))
        patch = {"channels": c, "height": h, "width": w,
                 "normalisation": [{"kind": "pixel", "scale": float(rng.uniform(1e-4, 1e-3)),
                                    "offset": float(rng.uniform(-1, 0))} for _ in range(c)]}
        f = int(rng.integers(0, 8)) if arch != 5 else 0
        layers = []
        shape = (c, h, w)

        def add_conv(kind, out_c, k, s, pad, act):
            nonlocal shape
            ci, hh, ww = shape
            name = f"c{len(layers)}"
            if kind == "conv2d":
                weights.update(linear(name, (out_c, ci, k[0], k[1]), out_c))
            else:
                out_c = ci
                weights.update(linear(name, (ci, k[0], k[1]), ci))
            layers.append({"type": kind, "filters": out_c, "kernel": list(k), "stride": list(s),
                           "padding": list(pad), "weights": name + "w", "bias": name + "b",
                           "activation": act, "clip": float(rng.uniform(0.5, 4))})
            shape = (out_c, (hh + pad[0] + pad[2] - k[0]) // s[0] + 1, (ww + pad[1] + pad[3] - k[1]) // s[1] + 1)

        def add_pool(kind, k, s):
            nonlocal shape
            ci, hh, ww = shape
            k = (min(k[0], hh), min(k[1], ww))
            layers.append({"type": kind, "kernel": list(k), "stride": list(s)})
            shape = (ci, (hh - k[0]) // s[0] + 1, (ww - k[1]) // s[1] + 1)

        if arch == 1:
            add_conv("conv2d", int(rng.integers(2, 6)), (3, 3), (1, 1), (1, 1, 1, 1), "relu")
            add_pool("max_pool", (2, 2), (2, 2))
        elif arch == 2:
            add_conv("conv2d", int(rng.integers(2, 6)), (3, 3), (2, 2), (0, 0, 1, 1), "clipped_relu")
            add_conv("depthwise_conv2d", 0, (3, 3), (1, 1), (1, 1, 1, 1), "relu")
            add_pool("avg_pool", (2, 2), (2, 2))
        elif arch == 3:
            add_conv("depthwise_conv2d", 0, (3, 2), (2, 1), (0, 0, 0, 0), "none")
            add_pool("avg_pool", (3, 3), (1, 1))
        elif arch == 4:
            add_conv("conv2d", int(rng.integers(2, 5)), (5, 5), (2, 3), (2, 1, 2, 0), "none")
            add_pool("max_pool", (2, 3), (1, 2))
            add_conv("conv2d", int(rng.integers(2, 5)), (1, 1), (1, 1), (0, 0, 0, 0), "relu")
        else:
            add_conv("conv2d", 3, (2, 2), (1, 1), (1, 0, 0, 1), "relu")
            add_pool("avg_pool", (2, 2), (1, 1))
        if f:
            layers.append({"type": "concat"})
            shape = (shape[0] * shape[1] * shape[2] + f, 1, 1)
        flat = shape[0] * shape[1] * shape[2]
        hidden = int(rng.integers(4, 24))
        outputs = int(rng.integers(2, 12))
        weights.update(linear("h", (hidden, flat), hidden))
        weights.update(linear("o", (outputs, hidden), outputs))
        layers.append({"type": "dense", "units": hidden, "weights": "hw", "bias": "hb", "activation": "relu"})
        layers.append({"type": "dense", "units": outputs, "weights": "ow", "bias": "ob", "activation": "none"})
        desc = {"features": feature_list(f), "patch": patch, "layers": layers, "outputs": outputs}
    desc["feature_set"] = f"random_{index}"
    return desc, weights


def random_inputs(rng, desc: dict, count: int) -> dict:
    f = len(desc["features"])
    patch = desc.get("patch")
    bd = rng.choice([8, 10, 12], count)
    feats = rng.integers(-3000, 3000, (count, f)).astype(np.int64)
    if count > 2 and f:
        feats[0] = 2**31 - 1  # The extremes of the feature type clamp at the input range.
        feats[1] = -(2**31)
    # A pixel feature is a sample: in [0, max] at its bit depth, extremes included.
    sample_max = (1 << bd) - 1
    for i, norm in enumerate(desc["features"]):
        if norm["kind"] == "pixel":
            feats[:, i] = (rng.random(count) * (sample_max + 1)).astype(np.int64)
            if count > 2:
                feats[0, i] = sample_max[0]
                feats[1, i] = 0
    out = {"features": feats, "bit_depth": bd, "patch": None}
    if patch:
        shape = (count, patch["channels"], patch["height"], patch["width"])
        maxes = ((1 << bd) - 1).reshape(-1, 1, 1, 1)
        p = (rng.random(shape) * (maxes + 1)).astype(np.int64)
        p[0] = maxes[0]
        p[1] = 0
        out["patch"] = p
    return out


def command_vectors(args) -> int:
    rng = np.random.default_rng(54)
    records = []
    for index in range(args.count):
        desc, weights = random_case(rng, index)
        calibration = random_inputs(rng, desc, 64)
        int_bytes = integer_model_bytes(desc, weights, calibration, int(rng.choice([8, 12, 16])))
        float_bytes = float_model_bytes(desc, weights)
        inputs = random_inputs(rng, desc, 24)
        int_model, float_model = parse_model(int_bytes), parse_model(float_bytes)
        record = {
            "int_model": np.frombuffer(int_bytes, dtype=np.uint8),
            "float_model": np.frombuffer(float_bytes, dtype=np.uint8),
            "bit_depth": inputs["bit_depth"].astype(np.uint8),
            "int_scores": run_integer(int_model, inputs["features"], inputs["patch"], inputs["bit_depth"]),
            "float_scores": run_float(float_model, inputs["features"], inputs["patch"], inputs["bit_depth"]),
        }
        if inputs["features"].shape[1] > 0:
            record["features"] = inputs["features"].astype(np.int32)
        if inputs["patch"] is not None:
            record["patch"] = inputs["patch"].astype(np.uint16)
        records.append((index, record))
    external = external_model_bytes(
        {"feature_set": "external_example", "features": [{"kind": "value", "scale": 1.0, "offset": 0.0}],
         "patch": {"channels": 1, "height": 64, "width": 64,
                   "normalisation": [{"kind": "pixel", "scale": 1.0 / 4095.0, "offset": 0.0}]},
         "outputs": 256, "layers": []},
        "onnx",
        b"opaque bytes for an external runner",
    )
    records.append((args.count, {"external_model": np.frombuffer(external, dtype=np.uint8)}))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_tensor_file(out, "nn_export.py vectors", records)
    print(f"wrote {len(records)} records to {out}")
    return 0


def command_export(args) -> int:
    desc = json.loads(pathlib.Path(args.desc).read_text(encoding="utf-8"))
    weights = dict(np.load(args.weights))
    cal = dict(np.load(args.calibration))
    calibration = {"features": cal.get("features"), "patch": cal.get("patch"), "bit_depth": cal["bit_depth"]}
    if calibration["features"] is None:
        calibration["features"] = np.zeros((len(cal["bit_depth"]), 0), dtype=np.int64)
    pathlib.Path(args.out + ".int.nynn").write_bytes(
        integer_model_bytes(desc, weights, calibration, args.weight_bits)
    )
    pathlib.Path(args.out + ".float.nynn").write_bytes(float_model_bytes(desc, weights))
    print(f"wrote {args.out}.int.nynn and {args.out}.float.nynn")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export", help="float description to integer and float model files")
    p.add_argument("desc")
    p.add_argument("weights")
    p.add_argument("calibration")
    p.add_argument("out")
    p.add_argument("--weight-bits", type=int, default=16)
    p = sub.add_parser("avm-intra-mlp", help="port AVM's intra mode MLP and report agreement")
    p.add_argument("--avm-enc", default=AVM_ENC)
    p.add_argument("--clip", action="append", default=[], help="10-bit y4m to take blocks from")
    p.add_argument("--count", type=int, default=4000)
    p.add_argument("--weight-bits", type=int, default=16)
    p.add_argument("--write", action="store_true", help="update the embedded model and test vectors")
    p = sub.add_parser("avm-models", help="port AVM's transform type networks and partition MLPs")
    p.add_argument("--avm-enc", default=AVM_ENC)
    p.add_argument("--recorded", action="append", help="inputs recorded by nyav2-model-score --features-out")
    p.add_argument("--count", type=int, default=20000, help="held-out inputs to measure on")
    p.add_argument("--weight-bits", type=int, default=16)
    p.add_argument("--write", action="store_true", help="update the embedded models and the test vectors")
    p = sub.add_parser("vectors", help="random models of every layer kind for the C++ test")
    p.add_argument("out", nargs="?", default=str(ROOT / "test/Nn/vectors/random_models.svnt"))
    p.add_argument("--count", type=int, default=24)
    sub.add_parser("partition-nets", help="digest and test vectors of the joint partition nets")
    args = parser.parse_args()
    start = time.time()
    status = {
        "export": command_export,
        "avm-intra-mlp": command_avm_intra_mlp,
        "avm-models": command_avm_models,
        "vectors": command_vectors,
        "partition-nets": command_partition_nets,
    }[args.command](args)
    print(f"done in {time.time() - start:.1f} s", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
