"""Operator workloads for the tuned-TVM head-to-head (fp32, batch 1).

Each task is a single tensor contraction expressed in TE and lowered with
te.create_prim_func, so MetaSchedule and the in-house analytic scheduler receive
the identical PrimFunc. The `spec` dictionary describes the same contraction for
the analytic cost model: spatial axes, reduction axes and, for every tensor, the
affine index map (dimension -> {axis: coefficient}).

Shapes:
  BERT-base encoder layer, sequence 128 (Devlin et al. 2019): Q/K/V/out projection
  128x768x768, FFN up 128x3072x768, FFN down 128x768x3072, attention scores
  QK^T (12 heads, 128x128, d=64, K stored [head, token, d]) and probs x V.
  Linear weights are compile-time constants, so the transposed weight is folded and
  the dense layer is the NN matmul C[i,j] = sum_k A[i,k] B[k,j].
  ResNet-50 v1 (He et al. 2016), NHWC, weights HWIO: the stem 7x7/2, the four 3x3
  stages and two 1x1 convolutions.
  A square 1024^3 GEMM (the shape used elsewhere in this repository).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Task:
    name: str
    kind: str  # gemm | bmm_nn | bmm_nt | conv
    shape: dict
    group: str
    spec: dict = field(default_factory=dict)

    @property
    def flops(self) -> int:
        s = self.spec
        v = 1
        for e in s["spatial"].values():
            v *= e
        for e in s["reduce"].values():
            v *= e
        return 2 * v


def _gemm(name, M, N, K, group):
    spec = {
        "spatial": {"i": M, "j": N},
        "reduce": {"k": K},
        "vector_axis": "j",
        "inputs": {"A": [{"i": 1}, {"k": 1}], "B": [{"k": 1}, {"j": 1}]},
        "output": [{"i": 1}, {"j": 1}],
    }
    return Task(name, "gemm", {"M": M, "N": N, "K": K}, group, spec)


def _bmm(name, Bt, M, N, K, nt, group):
    bspec = [{"b": 1}, {"j": 1}, {"k": 1}] if nt else [{"b": 1}, {"k": 1}, {"j": 1}]
    spec = {
        "spatial": {"b": Bt, "i": M, "j": N},
        "reduce": {"k": K},
        "vector_axis": "j",
        "inputs": {"A": [{"b": 1}, {"i": 1}, {"k": 1}], "B": bspec},
        "output": [{"b": 1}, {"i": 1}, {"j": 1}],
    }
    return Task(name, "bmm_nt" if nt else "bmm_nn", {"B": Bt, "M": M, "N": N, "K": K}, group, spec)


def _conv(name, H, W, Ci, Co, R, stride, pad, group):
    Ho = (H + 2 * pad - R) // stride + 1
    Wo = (W + 2 * pad - R) // stride + 1
    spec = {
        "spatial": {"oh": Ho, "ow": Wo, "co": Co},
        "reduce": {"kh": R, "kw": R, "ci": Ci},
        "vector_axis": "co",
        "inputs": {"I": [{"oh": stride, "kh": 1}, {"ow": stride, "kw": 1}, {"ci": 1}],
                   "W": [{"kh": 1}, {"kw": 1}, {"ci": 1}, {"co": 1}]},
        "output": [{"oh": 1}, {"ow": 1}, {"co": 1}],
    }
    return Task(name, "conv", {"H": H, "W": W, "Ci": Ci, "Co": Co, "R": R, "stride": stride, "pad": pad,
                               "Ho": Ho, "Wo": Wo}, group, spec)


TASKS = [
    _gemm("bert_qkvo_128x768x768", 128, 768, 768, "bert"),
    _gemm("bert_ffn1_128x3072x768", 128, 3072, 768, "bert"),
    _gemm("bert_ffn2_128x768x3072", 128, 768, 3072, "bert"),
    _bmm("bert_qk_12x128x128x64", 12, 128, 128, 64, True, "bert"),
    _bmm("bert_pv_12x128x64x128", 12, 128, 64, 128, False, "bert"),
    _conv("r50_stem_7x7s2", 224, 224, 3, 64, 7, 2, 3, "resnet50"),
    _conv("r50_c2_3x3_56x64", 56, 56, 64, 64, 3, 1, 1, "resnet50"),
    _conv("r50_c3_3x3_28x128", 28, 28, 128, 128, 3, 1, 1, "resnet50"),
    _conv("r50_c4_3x3_14x256", 14, 14, 256, 256, 3, 1, 1, "resnet50"),
    _conv("r50_c5_3x3_7x512", 7, 7, 512, 512, 3, 1, 1, "resnet50"),
    _conv("r50_1x1_56x64to256", 56, 56, 64, 256, 1, 1, 0, "resnet50"),
    _conv("r50_1x1_14x1024to256", 14, 14, 1024, 256, 1, 1, 0, "resnet50"),
    _gemm("gemm_1024", 1024, 1024, 1024, "gemm"),
]
# Second held-out set, defined after the first full batch (2026-12-02) to evaluate the v2
# template on shapes no method was developed on: ResNet-50 stride-2 3x3 and further 1x1
# convolutions, BERT-large (hidden 1024, sequence 128) projections and FFN.
TASKS_V2 = [
    _conv("r50_s2_3x3_56x128", 56, 56, 128, 128, 3, 2, 1, "resnet50"),
    _conv("r50_s2_3x3_28x256", 28, 28, 256, 256, 3, 2, 1, "resnet50"),
    _conv("r50_s2_3x3_14x512", 14, 14, 512, 512, 3, 2, 1, "resnet50"),
    _conv("r50_1x1_28x128to512", 28, 28, 128, 512, 1, 1, 0, "resnet50"),
    _conv("r50_1x1_7x2048to512", 7, 7, 2048, 512, 1, 1, 0, "resnet50"),
    _conv("r50_1x1_56x256to64", 56, 56, 256, 64, 1, 1, 0, "resnet50"),
    _gemm("bertL_proj_128x1024x1024", 128, 1024, 1024, "bert_large"),
    _gemm("bertL_ffn1_128x4096x1024", 128, 4096, 1024, "bert_large"),
    _gemm("bertL_ffn2_128x1024x4096", 128, 1024, 4096, "bert_large"),
]
# Third held-out set, defined 2026-12-02 before any v3 code was measured: ViT-B/16 encoder at
# 224x224 (197 tokens, hidden 768, 12 heads; 197 is prime, so perfect tiles cannot split the
# token axis) and ResNet-18 stride-2 convolutions including the 1x1 stride-2 downsample.
TASKS_V3 = [
    _gemm("vit_qkvo_197x768x768", 197, 768, 768, "vit_b16"),
    _gemm("vit_ffn1_197x3072x768", 197, 3072, 768, "vit_b16"),
    _gemm("vit_ffn2_197x768x3072", 197, 768, 3072, "vit_b16"),
    _bmm("vit_qk_12x197x197x64", 12, 197, 197, 64, True, "vit_b16"),
    _bmm("vit_pv_12x197x64x197", 12, 197, 64, 197, False, "vit_b16"),
    _conv("r18_s2_3x3_56x64to128", 56, 56, 64, 128, 3, 2, 1, "resnet18"),
    _conv("r18_s2_3x3_28x128to256", 28, 28, 128, 256, 3, 2, 1, "resnet18"),
    _conv("r18_s2_3x3_14x256to512", 14, 14, 256, 512, 3, 2, 1, "resnet18"),
    _conv("r18_ds_1x1s2_56x64to128", 56, 56, 64, 128, 1, 2, 0, "resnet18"),
]
BY_NAME = {t.name: t for t in TASKS + TASKS_V2 + TASKS_V3}


def build_te(task: Task):
    """Return (prim_func, arg_shapes, out_name, pad_name or None). Imports TVM lazily."""
    from tvm import te, tirx

    k = task.kind
    s = task.shape
    if k == "gemm":
        A = te.placeholder((s["M"], s["K"]), name="A")
        B = te.placeholder((s["K"], s["N"]), name="B")
        r = te.reduce_axis((0, s["K"]), name="k")
        C = te.compute((s["M"], s["N"]), lambda i, j: te.sum(A[i, r] * B[r, j], axis=r), name="C")
        args, pad = [A, B, C], None
    elif k in ("bmm_nn", "bmm_nt"):
        A = te.placeholder((s["B"], s["M"], s["K"]), name="A")
        if k == "bmm_nt":
            B = te.placeholder((s["B"], s["N"], s["K"]), name="B")
            r = te.reduce_axis((0, s["K"]), name="k")
            C = te.compute((s["B"], s["M"], s["N"]),
                           lambda b, i, j: te.sum(A[b, i, r] * B[b, j, r], axis=r), name="C")
        else:
            B = te.placeholder((s["B"], s["K"], s["N"]), name="B")
            r = te.reduce_axis((0, s["K"]), name="k")
            C = te.compute((s["B"], s["M"], s["N"]),
                           lambda b, i, j: te.sum(A[b, i, r] * B[b, r, j], axis=r), name="C")
        args, pad = [A, B, C], None
    elif k == "conv":
        H, W, Ci, Co, R, st, p = s["H"], s["W"], s["Ci"], s["Co"], s["R"], s["stride"], s["pad"]
        I = te.placeholder((H, W, Ci), name="I")
        Wt = te.placeholder((R, R, Ci, Co), name="W")
        if p:
            P = te.compute((H + 2 * p, W + 2 * p, Ci),
                           lambda h, w, c: tirx.if_then_else(
                               tirx.all(h >= p, h < H + p, w >= p, w < W + p), I[h - p, w - p, c], 0.0),
                           name="pad")
            pad = "pad"
        else:
            P, pad = I, None
        rh = te.reduce_axis((0, R), name="kh")
        rw = te.reduce_axis((0, R), name="kw")
        rc = te.reduce_axis((0, Ci), name="ci")
        C = te.compute((s["Ho"], s["Wo"], Co),
                       lambda oh, ow, co: te.sum(P[oh * st + rh, ow * st + rw, rc] * Wt[rh, rw, rc, co],
                                                 axis=[rh, rw, rc]), name="C")
        args = [I, Wt, C]
    else:
        raise ValueError(k)
    f = te.create_prim_func(args).with_attr("global_symbol", "main")
    shapes = [tuple(int(x) for x in a.shape) for a in args]
    return f, shapes, "C", pad


def reference(task: Task, arrays):
    """NumPy reference output for correctness gating."""
    import numpy as np

    k, s = task.kind, task.shape
    if k == "gemm":
        return arrays[0] @ arrays[1]
    if k == "bmm_nn":
        return np.matmul(arrays[0], arrays[1])
    if k == "bmm_nt":
        return np.matmul(arrays[0], arrays[1].transpose(0, 2, 1))
    I, Wt = arrays[0], arrays[1]
    p, st, R = s["pad"], s["stride"], s["R"]
    P = np.pad(I, ((p, p), (p, p), (0, 0)))
    out = np.zeros((s["Ho"], s["Wo"], s["Co"]), dtype=np.float64)
    for kh in range(R):
        for kw in range(R):
            patch = P[kh:kh + st * s["Ho"]:st, kw:kw + st * s["Wo"]:st, :]
            out += patch.astype(np.float64) @ Wt[kh, kw].astype(np.float64)
    return out.astype(np.float32)
