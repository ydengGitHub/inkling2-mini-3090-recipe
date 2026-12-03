#!/usr/bin/env bash
# CPU-only harnesses (Triton interpreter, no --gpus): safe while the GPU is busy.
# test_kv_v4.py:       TURBOQUANT=1 4-bit-V store/load and rel_attention vs torch, and the E4M3 path vs 9f246b3
# test_kv_v4_pages.py: TURBOQUANT=1 page plan through the image's own page unifier
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd); . "$R/launch/image.env"
O=$(mktemp -d "$R/.orig.XXXX"); trap 'rm -rf "$O"' EXIT
for f in attention_sm90.py e4m3.py; do git -C "$R" show "9f246b3a10da0d5d037c1efbaf39a45203c791b5:patches/$f" > "$O/$f"; done
docker run --rm --network none -e TRITON_INTERPRET=1 -v "$R/patches:/p:ro" -v "$O:/orig:ro" -v "$R/tests/kernels:/k:ro" \
  --entrypoint python3 "$IMAGE" /k/test_kv_v4.py
docker run --rm --network none --entrypoint python3 -v "$R/tests/kernels:/k:ro" "$IMAGE" /k/test_kv_v4_pages.py
