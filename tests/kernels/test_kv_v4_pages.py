"""TURBOQUANT=1 page plan on the CPU: Inkling2-shaped specs through the image's own unify_kv_cache_spec_page_size.

  python3 tests/kernels/test_kv_v4_pages.py   (see tests/kernels/run_cpu.sh)

The V4 attention page (192 tokens x 8 heads x 200 B) must become the uniform page, the short-conv (bf16, 4-token)
and the DSpark draft (E4M3, 64-token) pages get padded rather than rescaled, and the block sizes' LCM is 3 scheduler
blocks, which is what sconv_swa_attn.py's hit_alignment_tokens assumes."""
import math
import sys

import torch
from vllm.v1.core.kv_cache_planning import unify_kv_cache_spec_page_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec

BLOCK, H, D, ROW = 64, 8, 128, 200
v4 = AttentionSpec(block_size=BLOCK * -(-4 * D // ROW), num_kv_heads=H, head_size=D, head_size_v=ROW - D,
                   dtype=torch.uint8)
fp8 = AttentionSpec(block_size=BLOCK, num_kv_heads=H, head_size=D, dtype=torch.uint8)
conv = AttentionSpec(block_size=4, num_kv_heads=H, head_size=4096, head_size_v=0, dtype=torch.bfloat16)
layers = {
    "full": FullAttentionManager.layer_config(v4),
    "local": SlidingWindowManager.layer_config(v4, sliding_window=1024),
    "local_skip": SlidingWindowManager.layer_config(fp8, sliding_window=1024),
    "conv": SlidingWindowManager.layer_config(conv, sliding_window=4),
    "draft": FullAttentionManager.layer_config(fp8),
}
out = unify_kv_cache_spec_page_size(layers)
fails = 0
for name, cfg in out.items():
    s = cfg.spec
    print(f"{name:10s} block {s.block_size:4d} page {s.page_size_bytes} (unpadded {s.unpadded_page_size_bytes})")
pages = {c.spec.page_size_bytes for c in out.values()}
fails += pages != {192 * H * ROW}
lcm = math.lcm(*(c.spec.block_size for c in out.values()))
print("uniform page", pages, "block LCM", lcm, "= scheduler blocks", lcm // BLOCK)
fails += lcm != 3 * BLOCK
fails += out["full"].spec.block_size != 192 or out["draft"].spec.block_size != BLOCK
# fp8 reference plan (what TURBOQUANT=0 gets): 128-token attention pages, the conv page is the largest
ref = unify_kv_cache_spec_page_size({"full": FullAttentionManager.layer_config(fp8),
                                     "conv": SlidingWindowManager.layer_config(conv, sliding_window=4)})
print("fp8 plan: attention block", ref["full"].spec.block_size, "page", ref["full"].spec.page_size_bytes)
fails += ref["full"].spec.block_size != 128
tok_per_byte = (192 / (192 * H * ROW)) / (128 / ref["full"].spec.page_size_bytes)
print(f"V4 tokens per attention byte vs fp8: {tok_per_byte:.3f}x")
fails += abs(tok_per_byte - 256 / 200) > 1e-9
print("ALL OK" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
