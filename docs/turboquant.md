# TURBOQUANT=1: 4-bit V inside Inkling2's sm_86 KV cache (experimental, default off)

`TURBOQUANT=1 KV_DTYPE=fp8 launch/1gpu.sh` stores each slot-head as **E4M3 keys + 4-bit values**. Each value row
carries one fp16 scale and one fp16 zero. That is the V half of vLLM's `turboquant_k8v4` preset
([vllm#38479](https://github.com/vllm-project/vllm/pull/38479)), implemented inside Inkling2's own backend.
A slot-head row is 200 B instead of 256 B, so the full-attention pool holds **1.28× the tokens** of plain FP8 KV.
The flag defaults to 0, and with it off every kernel takes the unchanged E4M3 path, bit-identical to 9f246b3
(`tests/kernels/test_kv_v4.py`).

**Status: unqualified.** It has only been exercised on the CPU (Triton interpreter). The GPU gates below must pass
before any profile turns it on.

## Why not `--kv-cache-dtype turboquant_k8v4`

Measured on the pinned image (vLLM 0.1.dev25855+g7cb5dae22):

- `Inkling2Attention` rejects every cache dtype except `auto`, `bfloat16` and `fp8*`. Inkling2 never reaches vLLM's
  attention backends: its relative-bias kernels (`patches/attention_sm90.py`, `patches/sconv_ops.py`) write and
  read the cache themselves.
- `EngineArgs` sends any `turboquant_*` dtype through `TurboQuantConfig.get_boundary_skip_layers`. That function
  raises `NotImplementedError` for configs without standard `layer_types`, which includes the hybrid Inkling2
  config (see also vllm#53334).
- On sm_86 the upstream kernels use Triton `fp8e4b15` keys, a different format from this recipe's software E4M3.
  The k8v4 decode loses up to 31% at 55K context there (vllm#55610).

## Layout and plan

| | FP8 (`TURBOQUANT=0`) | `TURBOQUANT=1` |
|---|---|---|
| row per slot-head | K 128 B + V 128 B | K 128 B E4M3 + V 64 B codes + 2 B scale + 2 B zero + 4 B pad |
| attention page | 128 tokens, 262144 B | 192 tokens, 307200 B (`head_size=128`, `head_size_v=72`) |
| short-conv / draft pages | conv page is the largest | padded to 307200 B (bounded layers) |
| prefix-hit alignment | 128 tokens | 192 tokens (`PREFIX_RET` default 192) |

`tests/kernels/test_kv_v4_pages.py` runs these specs through the image's own `unify_kv_cache_spec_page_size`.

Inkling2 RMS-normalizes V before the cache write, so |v| ≤ √128 and the fp16 zero point cannot overflow.
The 4-bit step is range/15. On random unit-RMS values the attention output moves about 0.10 relative L2 against
E4M3 V (reported by the test, not gated). Only model-level gates decide whether that cost is acceptable.

`TURBOQUANT_SKIP_LOCAL=1` keeps the sliding-window layers on plain E4M3, like vLLM's
`--kv-cache-dtype-skip-layers`. Their 64-token pages are then padded to the 307200 B page, which costs bounded
memory per sequence. Use it only if the all-layer run fails quality.

## CPU checks (no GPU)

`tests/kernels/run_cpu.sh` covers:

- codes, scale and zero bit-exact against a torch reference;
- dequantization within half a step;
- `rel_attention` with 4-bit V against torch attention over the dequantized cache (full and sliding window,
  1 to 3 splits);
- the E4M3 path bit-identical to 9f246b3;
- the page plan.

## Qualification (GPU, preregistered before any run)

Every arm compares against `TURBOQUANT=0` on the same image, weights, flags, sampling and prompts. The control
must reproduce first, otherwise no regression or pass is claimed.

| Gate | Pass threshold |
|---|---|
| health | 0 OOM, restarts, HTTP errors or extra preemptions; all streams demonstrably overlap |
| KV pool | ≥ 1.25× FP8's physical pool at the same `--gpu-memory-utilization`; ≥ 10% KV reserve at the target load |
| speed | c=1 decode ≥ 90% of FP8; c=2/3 aggregate ≥ 90% of FP8 at matched context; p95 TTFT ≤ 1.25× FP8; DSpark acceptance length ≥ 90% of FP8 |
| logits | mean KLD ≤ 0.02 nats/token and top-1 agreement ≥ 0.97, teacher-forced on fixed long prompts |
| recipe tests | `tests/api_smoke.py` passes; `tests/mmlu_letters.py --workers 1` within ±3 correct; exact needles at 5% and 90% depth; temp-0 repeat determinism within each arm |
| task replay | 4/4 frozen A/B tasks pass their original deterministic oracles at 2–3 concurrent slots |
| long-prompt concurrency (required; owner 2026-12-03) | 1, 2 and 3 simultaneous ~100k and ~128k-token prompts, SPEC_SCHED on, one needle per stream, at max-model-len 128k with 3 sequences on both arms. Pass: 3×~128k all running together with 0 preemptions; aggregate decode, counted only while every stream decodes, ≥ 1.3× the single-stream value; no needle lost that FP8 found |

The long-prompt leg exists because the earlier concurrency figures used 132- and 5.4k-token prompts only. The FP8
pool is about 272k tokens, so only 2×128k fit today. This k8v4-class layout is expected to hold about 330–348k, which is
short of 3×128k, so the leg is expected to fail until 4-bit keys land. Recording that failure is the point.

If the logit or task gates fail with every layer quantized, rerun once with `TURBOQUANT_SKIP_LOCAL=1`. If that also
fails, stop. 4-bit keys (Lloyd-Max with a Hadamard-rotated q, about 1.9×) are a separate, larger change.
