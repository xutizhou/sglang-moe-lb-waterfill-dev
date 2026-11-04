#!/bin/bash
# One-time setup on an 8xH20 node for the MegaMoE + Waterfill demo.
#  1. clones the pinned DeepGEMM / EvenMoE demo branches next to this SGLang checkout
#  2. pulls the docker image
#  3. builds the Python overlay (torch 2.14.1 / torchvision 0.29.1 / sglang-kernel 0.4.10) with `pip --target`
#     unless OVERLAY already has it
#  4. checks the model path
# Usage: bash setup.sh            (env: ROOT, OVERLAY, MODEL, IMAGE)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ROOT:-$(cd "$HERE/../../.." && pwd)}          # directory that holds the sglang checkout
IMAGE=${IMAGE:-lmsysorg/sglang:v0.5.21}
MODEL=${MODEL:-/raid/xutingz/models/DeepSeek-V3}
if [ -z "${OVERLAY:-}" ]; then
  OVERLAY=$ROOT/overlay
  [ -d /raid/xutingz/decode_lb_20261022_19955594/site_torch_2141 ] && OVERLAY=/raid/xutingz/decode_lb_20261022_19955594
fi

clone_pin() {  # repo branch commit dir
  [ -d "$4/.git" ] || git clone -q -b "$2" "https://github.com/xutizhou/$1.git" "$4"
  git -C "$4" fetch -q origin "$2" && git -C "$4" checkout -q "$3"
  echo "  $1 @ $(git -C "$4" log --oneline -1 | cut -c1-80)"
}
echo "[1/4] demo branches"
clone_pin DeepGEMM demo/sm90-megamoe-waterfill 5a9f6f0789 "$ROOT/DeepGEMM"
clone_pin evenmoe demo/megamoe-tile-waterfill-base c56ada7f3d "$ROOT/evenmoe"
echo "  sglang   @ $(git -C "$HERE" log --oneline -1 | cut -c1-80)"

echo "[2/4] image $IMAGE"
docker image inspect "$IMAGE" > /dev/null 2>&1 || docker pull "$IMAGE"

echo "[3/4] overlay $OVERLAY"
if [ -d "$OVERLAY/site_torch_2141/torch" ] && [ -d "$OVERLAY/site_vision_0291/torchvision" ] && [ -d "$OVERLAY/site_sglang_kernel_0410/sgl_kernel" ]; then
  echo "  present"
else
  mkdir -p "$OVERLAY"
  docker run --rm --network host -v "$OVERLAY:/ov" --entrypoint bash "$IMAGE" -lc "
    set -e
    pip install -q --target /ov/site_torch_2141 torch==2.14.1
    pip install -q --target /ov/site_vision_0291 --no-deps torchvision==0.29.1
    pip install -q --target /ov/site_sglang_kernel_0410 --no-deps sglang-kernel==0.4.10"
  echo "  built ($(du -sh "$OVERLAY" | cut -f1))"
fi

echo "[4/4] model $MODEL"
if [ -f "$MODEL/config.json" ]; then echo "  present"; else echo "  MISSING: put DeepSeek-V3 (FP8, HF deepseek-ai/DeepSeek-V3) at $MODEL or set MODEL=..."; fi

echo
echo "Run:  cd $HERE && OVERLAY=$OVERLAY MODEL=$MODEL bash run_demo.sh"
