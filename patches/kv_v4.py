# SPDX-License-Identifier: Apache-2.0
"""Opt-in 4-bit V for the sm_86 FP8 KV cache (`TURBOQUANT=1` in launch/serve.sh; experimental, default off).

The value half of TurboQuant's `turboquant_k8v4` preset (vLLM #38479) applied inside Inkling2's own backend:
keys stay unit-scale E4M3 (patches/e4m3.py), values are stored as 4-bit uniform codes with one fp16 scale and
one fp16 zero per token and KV head. Inkling2 RMS-normalizes V before the cache write, so each row has unit
RMS and |v| <= sqrt(D); the fp16 zero point cannot overflow (the failure mode of vllm#53334).

Slot-head row (`V4_ROW` bytes, shared strides with K):
  [0, D)          K, E4M3
  [D, D + D/2)    V codes, element 2i in the low nibble and 2i+1 in the high nibble of byte i
  [D + D/2, +2)   V scale (fp16)
  [D + D/2 + 2, +2) V zero (fp16)
  remaining       padding to an 8-byte row
Value i decodes to code_i * scale + zero."""
import triton
import triton.language as tl

V4_HEAD = 128
# K bytes + V codes + scale + zero = 196, padded to 200 so every row stays 8-byte aligned.
V4_ROW = 200


@triton.jit
def v4_store(row_ptr, y, mask, D: tl.constexpr):
    """Quantize `y` (BT, D) fp32 and write the codes, scale and zero at `row_ptr` (BT,) uint8 pointers to the
    V part of each slot-head row. Rows with `mask` false are skipped."""
    mn = tl.min(y, axis=1)
    mx = tl.max(y, axis=1)
    zero = mn.to(tl.float16)
    scale = ((mx - zero.to(tl.float32)) / 15.0).to(tl.float16)
    s = scale.to(tl.float32)
    inv = tl.where(s > 0, 1.0 / s, 0.0)
    q = (y - zero.to(tl.float32)[:, None]) * inv[:, None]
    q = tl.minimum(tl.maximum(q, 0.0), 15.0)
    codes = (q + 0.5).to(tl.int32).to(tl.uint8)
    BT: tl.constexpr = y.shape[0]
    lo, hi = tl.split(tl.reshape(codes, (BT, D // 2, 2)))
    packed = lo | (hi << 4)
    half = tl.arange(0, D // 2)
    tl.store(row_ptr[:, None] + half[None, :], packed, mask=mask[:, None])
    meta = (row_ptr + D // 2).to(tl.pointer_type(tl.float16))
    tl.store(meta, scale, mask=mask)
    tl.store(meta + 1, zero, mask=mask)


@triton.jit
def v4_load(ptr, offsets, mask, dtype: tl.constexpr, D: tl.constexpr):
    """Load and dequantize the V rows at `ptr + offsets` (BLOCK_N,) -> (BLOCK_N, D) of `dtype`."""
    half = tl.arange(0, D // 2)
    b = tl.load(ptr + offsets[:, None] + half[None, :], mask=mask[:, None], other=0)
    meta = (ptr + offsets + D // 2).to(tl.pointer_type(tl.float16))
    scale = tl.load(meta, mask=mask, other=0.0).to(tl.float32)
    zero = tl.load(meta + 1, mask=mask, other=0.0).to(tl.float32)
    lo = (b & 0xF).to(tl.float32)
    hi = (b >> 4).to(tl.float32)
    v = tl.interleave(lo, hi) * scale[:, None] + zero[:, None]
    return v.to(dtype)
