"""TURBOQUANT=1 (patches/kv_v4.py) harness: runs on the CPU through the Triton interpreter, no GPU needed.

  TRITON_INTERPRET=1 python3 tests/kernels/test_kv_v4.py   (see tests/kernels/run_cpu.sh)

1. v4_store/v4_load against a torch reference of the same math: codes, fp16 scale and zero bit-exact, and the
   dequantized error within half a quantization step.
2. rel_attention (patches/attention_sm90.py) on a 4-bit-V paged cache against torch attention over the
   dequantized cache (full and sliding window, several splits).
3. The default E4M3 path (V4 off, 256-byte rows) of the patched rel_attention is bit-identical to the pinned
   9f246b3 kernel (mounted at /orig) on the same cache.
4. The 4-bit V vs E4M3 attention output distance on unit-RMS values (reported only)."""
import importlib
import math
import os
import sys
import types

import torch
import triton
import triton.language as tl

assert os.environ.get("TRITON_INTERPRET") == "1", "run with TRITON_INTERPRET=1"


def _package(name, path):
    pkg = types.ModuleType(name)
    pkg.__path__ = [path]
    sys.modules[name] = pkg
    return pkg


# Without a GPU vllm.triton_utils hands out placeholder decorators; the interpreter needs the real Triton.
_tu = types.ModuleType("vllm.triton_utils")
_tu.triton, _tu.tl = triton, tl
sys.modules["vllm.triton_utils"] = _tu

_package("ink", "/p")
kv_v4 = importlib.import_module("ink.kv_v4")
att = importlib.import_module("ink.attention_sm90")
att0 = None
if os.path.isdir("/orig"):
    _package("ink0", "/orig")
    att0 = importlib.import_module("ink0.attention_sm90")

D = kv_v4.V4_HEAD
ROW = kv_v4.V4_ROW
fails = 0


def check(name, ok, detail=""):
    global fails
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}")
    fails += not ok


@triton.jit
def _store(X, Rows, n, stride_row, D: tl.constexpr, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    m = t < n
    y = tl.load(X + t[:, None] * D + tl.arange(0, D)[None, :], mask=m[:, None], other=0.0)
    kv_v4.v4_store(Rows + t * stride_row, y, m, D)


@triton.jit
def _load(Rows, Y, n, stride_row, D: tl.constexpr, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    m = t < n
    v = kv_v4.v4_load(Rows, t * stride_row, m, tl.float32, D)
    tl.store(Y + t[:, None] * D + tl.arange(0, D)[None, :], v, mask=m[:, None])


def v4_encode(x, rows):
    """x (n, D) fp32 -> the V part of `rows` (n, ROW - D) uint8 view with row stride rows.stride(0)."""
    _store[(triton.cdiv(x.shape[0], 8),)](x.contiguous(), rows, x.shape[0], rows.stride(0), D=D, BT=8)


def v4_decode(rows, n):
    y = torch.empty(n, D)
    _load[(triton.cdiv(n, 8),)](rows, y, n, rows.stride(0), D=D, BT=8)
    return y


def ref_quant(x):
    zero = x.min(1).values.half()
    scale = ((x.max(1).values - zero.float()) / 15.0).half()
    s = scale.float()
    inv = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
    codes = ((x - zero.float()[:, None]) * inv[:, None]).clamp(0, 15).add(0.5).to(torch.int32)
    return codes, scale, zero


def unpack(rows):
    b = rows[:, : D // 2].to(torch.int32)
    codes = torch.stack([b & 15, b >> 4], -1).reshape(-1, D)
    meta = rows[:, D // 2 : D // 2 + 4].contiguous().view(torch.float16)
    return codes, meta[:, 0], meta[:, 1]


# 1. round trip --------------------------------------------------------------------------------------------
torch.manual_seed(0)
n = 64
x = torch.randn(n, D)
x[:4] *= torch.tensor([0.0, 1e-3, 30.0, 1.0])[:, None]  # zero row, tiny row, outlier rows
x[3, 7] = 11.0
x = x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + 1e-6)  # unit RMS, as Inkling2 stores V
x[0] = 0.0
buf = torch.zeros(n, ROW, dtype=torch.uint8)
rows = buf[:, D:]
v4_encode(x, rows)
codes, scale, zero = unpack(rows)
rc, rs, rz = ref_quant(x)
check("v4 codes bit-exact", torch.equal(codes, rc))
check("v4 scale/zero bit-exact", torch.equal(scale, rs) and torch.equal(zero, rz))
check("v4 leaves the K bytes alone", int(buf[:, :D].count_nonzero()) == 0)
y = v4_decode(rows, n)
err = (y - x).abs()
bound = rs.float()[:, None] / 2 + 2e-3 * (1 + x.abs())
check("v4 dequant within half a step", bool((err <= bound).all()), f"max err {err.max():.4f}")
check("v4 zero row decodes to 0", bool(y[0].abs().max() == 0))


# 2-4. rel_attention over a paged cache -----------------------------------------------------------------------
def paged(seqlens, page, H, row):
    blocks = sum(math.ceil(s / page) for s in seqlens) + 1
    cache = torch.zeros(blocks, page, H, row, dtype=torch.uint8)
    perm = torch.randperm(blocks - 1) + 1
    bt = torch.zeros(len(seqlens), max(math.ceil(s / page) for s in seqlens), dtype=torch.int32)
    i = 0
    for r, s in enumerate(seqlens):
        for j in range(math.ceil(s / page)):
            bt[r, j] = perm[i]
            i += 1
    return cache, bt


def fill(cache, bt, seqlens, ks, vs, v4):
    page = cache.shape[1]
    for r, s in enumerate(seqlens):
        for t in range(s):
            blk, slot = bt[r, t // page], t % page
            cache[blk, slot, :, :D] = ks[r][t].to(torch.float8_e4m3fn).view(torch.uint8)
            if not v4:
                cache[blk, slot, :, D : 2 * D] = vs[r][t].to(torch.float8_e4m3fn).view(torch.uint8)
        if v4:
            idx = torch.tensor([int(bt[r, t // page]) * page + t % page for t in range(s)])
            flat = cache.view(-1, cache.shape[2], cache.shape[3])
            for h in range(cache.shape[2]):
                tmp = torch.zeros(s, ROW - D, dtype=torch.uint8)
                v4_encode(vs[r][:, h], tmp)
                flat[idx, h, D:] = tmp


def run(mod, cache, bt, seqlens, q, window, splits, v4):
    key_cache = cache[..., :D]
    value_cache = cache[..., D:] if v4 else cache[..., D : 2 * D]
    H = q.shape[1]
    T = q.shape[0]
    if splits == 1:
        out = torch.zeros(T, H, D)
        lse = torch.zeros(H, T)
        mode = mod.MODE_OUT_LSE
    else:
        out = torch.zeros(splits, T, H, D)
        lse = torch.zeros(splits, T, H)
        mode = mod.MODE_PARTIAL
    mod.rel_attention(
        q, key_cache, value_cache, out, lse, None,
        block_table=bt, cache_seqlens=torch.tensor(seqlens, dtype=torch.int32),
        cu_seqlens_q=torch.arange(len(seqlens) + 1, dtype=torch.int32), max_query_len=1,
        softmax_scale=D**-0.5, window=window, num_splits=splits, mode=mode,
    )
    if splits == 1:
        return out
    m = lse.max(0).values
    w = torch.exp2(lse - m)
    return (out * w[..., None]).sum(0) / w.sum(0)[..., None]


def ref_attention(q, ks, vs, seqlens, window, hkv):
    outs = []
    for r, s in enumerate(seqlens):
        k, v = ks[r], vs[r]  # (s, Hkv, D)
        lo = max(0, s - window) if window else 0
        g = q.shape[1] // hkv
        kk = k[lo:s].repeat_interleave(g, 1)
        vv = v[lo:s].repeat_interleave(g, 1)
        sc = torch.einsum("hd,shd->hs", q[r], kk) * D**-0.5
        outs.append(torch.einsum("hs,shd->hd", sc.softmax(-1), vv))
    return torch.stack(outs)


HKV, HQ, PAGE = 2, 6, 64
seqlens = [150, 37]
ks = [torch.randn(s, HKV, D) * 0.5 for s in seqlens]
vs = [torch.randn(s, HKV, D) for s in seqlens]
vs = [v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True)) for v in vs]
# fp16 q: the interpreter has no bf16 tl.dot (numpy). The kernel math is dtype-generic; bf16 runs on the GPU leg.
q = (torch.randn(len(seqlens), HQ, D)).to(torch.float16)

cache4, bt = paged(seqlens, PAGE, HKV, ROW)
fill(cache4, bt, seqlens, ks, vs, True)
k_deq = [k.to(torch.float8_e4m3fn).float() for k in ks]
v_deq = []
for r, s in enumerate(seqlens):
    per_head = []
    for h in range(HKV):
        tmp = torch.zeros(s, ROW - D, dtype=torch.uint8)
        v4_encode(vs[r][:, h], tmp)
        per_head.append(v4_decode(tmp, s))
    v_deq.append(torch.stack(per_head, 1))

for window, splits in ((0, 1), (0, 3), (64, 1), (64, 2)):
    got = run(att, cache4, bt, seqlens, q, window, splits, True).float()
    ref = ref_attention(q.float(), k_deq, v_deq, seqlens, window, HKV)
    e = (got - ref).abs().max().item()
    check(f"rel_attention 4-bit V window={window} splits={splits}", e < 2e-2, f"max |diff| vs dequant ref {e:.2e}")

cache8, bt8 = paged(seqlens, PAGE * 2, HKV, 2 * D)
fill(cache8, bt8, seqlens, ks, vs, False)
fp8 = run(att, cache8, bt8, seqlens, q, 0, 1, False).float()
if att0 is not None:
    for window, splits in ((0, 1), (0, 3), (64, 2)):
        a = run(att, cache8, bt8, seqlens, q, window, splits, False)
        b = run(att0, cache8, bt8, seqlens, q, window, splits, False)
        check(f"E4M3 path unchanged vs 9f246b3 window={window} splits={splits}", torch.equal(a, b))
else:
    print("E4M3 path unchanged vs 9f246b3: SKIP (no /orig mount)")
ref8 = ref_attention(q.float(), k_deq, [v.to(torch.float8_e4m3fn).float() for v in vs], seqlens, 0, HKV)
e = (fp8 - ref8).abs().max().item()
check("rel_attention E4M3 vs torch (harness sanity)", e < 2e-2, f"max |diff| {e:.2e}")
v4o = run(att, cache4, bt, seqlens, q, 0, 1, True).float()
rel = ((v4o - fp8).norm() / fp8.norm()).item()
# Informational: 4-bit V on random unit-RMS values costs ~range/15/sqrt(12) ~ 0.13 RMS per element. Whether
# that is acceptable is decided by the model-level KLD / task gates (docs/turboquant.md), not here.
print(f"INFO 4-bit V vs E4M3 V attention output: relative L2 {rel:.4f}")

print("ALL OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
