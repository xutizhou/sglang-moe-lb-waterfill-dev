#!/bin/bash
# MegaMoE (DeepGEMM SM90 FP8) + Waterfill demo: DeepSeek-V3 FP8 decode, one H20 node, attn-DP8 + EP8.
#
#   bash setup.sh && bash run_demo.sh                 # default arm matrix, 1 round (~50 min)
#   ARMS="static_fix twf_fix" ROUNDS=2 bash run_demo.sh
#
# Arm name = [eplb_]<lb>_<kernel>
#   eplb_ prefix : EPLB placement (data/placement_eplb_gsm8k_ep8.json), otherwise identity placement (= no EPLB)
#   lb           : static (no Waterfill, shared expert on the side stream) | wf (row Waterfill) | twf (tile-aware Waterfill)
#   kernel       : orig (image DeepGEMM) | fix (DeepGEMM demo branch: 1024B-aligned symm buffer + wave patch)
#   e.g. static_fix, twf_fix, eplb_static_orig, eplb_static_fix, eplb_twf_fix, wf_fix, eplb_wf_fix
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SGL=${SGL:-$(cd "$HERE/../.." && pwd)}                        # this SGLang checkout (branch demo/megamoe-tile-waterfill)
ROOT=$(cd "$SGL/.." && pwd)                                     # setup.sh clones DeepGEMM / evenmoe here
EVENMOE=${EVENMOE:-$ROOT/evenmoe}                               # branch demo/megamoe-tile-waterfill-base
DG=${DG:-$ROOT/DeepGEMM}                                        # branch demo/sm90-megamoe-waterfill
if [ -z "${OVERLAY:-}" ]; then                                  # torch 2.14.1 / torchvision 0.29.1 / sglang-kernel 0.4.10 (setup.sh)
  OVERLAY=$ROOT/overlay
  [ -d /raid/xutingz/decode_lb_20261022_19955594/site_torch_2141 ] && OVERLAY=/raid/xutingz/decode_lb_20261022_19955594
fi
for d in "$EVENMOE/src/evenmoe" "$DG/sgl_deep_gemm" "$OVERLAY/site_torch_2141/torch"; do [ -d "$d" ] || { echo "missing $d (run setup.sh)"; exit 1; }; done
MODEL=${MODEL:-/raid/xutingz/models/DeepSeek-V3}
IMAGE=${IMAGE:-lmsysorg/sglang:v0.5.21}
PORT=${PORT:-29280}
OUT=${OUT:-$HERE/runs}
ARMS=${ARMS:-"eplb_static_orig eplb_static_fix eplb_twf_fix static_fix twf_fix"}
ROUNDS=${ROUNDS:-1}
BATCHES=${BATCHES:-64,128,256,512,1024}                          # total concurrent requests = 8/16/32/64/128 per rank
mkdir -p "$OUT"; chmod 777 "$OUT"
SITE=/opt/sglang/lib/python3.12/site-packages/deep_gemm
O=/research/overlay3521

gpu_idle() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000{b=1} END{exit b}'; }

serve() {  # ARM RUN
  local ARM=$1 RUN=$2 PL=identity LB=static FIX=0
  [[ $ARM == eplb_* ]] && PL=eplb_gsm8k
  [[ $ARM == *twf_* ]] && LB=twf || { [[ $ARM == *wf_* ]] && LB=wf; }
  [[ $ARM == *_fix ]] && FIX=1
  local ARGS=(--model-path $MODEL --trust-remote-code --random-seed 20261022 --host 0.0.0.0 --port $PORT
    --tp-size 8 --attn-dp-size 8 --ep-size 8 --moe-a2a-backend megamoe --attention-backend fa3
    --mem-fraction-static 0.85 --context-length 4096 --max-running-requests 8192 --max-total-tokens 131072
    --watchdog-timeout 600 --max-prefill-tokens 256 --chunked-prefill-size 2048 --disable-radix-cache --skip-server-warmup
    --cuda-graph-backend-prefill disabled --cuda-graph-bs-decode 1 2 4 8 16 32 64 128
    --init-expert-location /data/placement_${PL}_ep8.json)
  local ENVX=()
  if [ $LB = static ]; then
    ARGS+=(--disable-shared-experts-fusion)
  else  # Waterfill: the shared expert becomes a 9th routed column (per-rank shared slot) computed inside MegaMoE
    ARGS+=(--moe-load-balancer-algorithm waterfill)
    ENVX=(-e EVM_WF_FUSED=1 -e EVM_WF_BUILD=/out/build_$LB)
    [ $LB = twf ] && ENVX+=(-e EVM_WF_TWF=1)
  fi
  local MNT=()
  [ $FIX = 1 ] && MNT=(-v $DG/sgl_deep_gemm/__init__.py:$SITE/__init__.py:ro
                       -v $DG/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh:$SITE/include/deep_gemm/scheduler/mega_moe.cuh:ro)
  # The DeepEP overlay (overlay3521) is not used by MegaMoE; it is mounted only when present, to match the measured environment.
  local PYP=/sgl/python:/evenmoe/src:/research/site_torch_2141:/research/site_vision_0291:/research/site_sglang_kernel_0410
  local LDP=/research/site_torch_2141/torch/lib:/usr/local/cuda/lib64 EXTRA=() DEV=()
  if [ -d $OVERLAY/overlay3521/site_deepep_pr483_nvshmem3521_rcfix_v1 ]; then
    PYP=$PYP:$O/site_deepep_pr483_nvshmem3521_rcfix_v1; LDP=$O/site_nvshmem_3_5_21/nvidia/nvshmem/lib:$LDP
    EXTRA=(-e LD_PRELOAD=$O/site_nvshmem_3_5_21/nvidia/nvshmem/lib/libnvshmem_host.so.3)
  fi
  for d in /dev/infiniband /dev/gdrdrv; do [ -e $d ] && DEV+=(--device=$d); done
  mkdir -p "$OUT/$RUN"; chmod 777 "$OUT/$RUN"
  docker run -d --name demo_$RUN --gpus all --network host --shm-size 16g --ulimit memlock=-1 "${DEV[@]}" \
    -v $OVERLAY:/research -v $SGL:/sgl -v $EVENMOE:/evenmoe -v $HERE/data:/data:ro -v $OUT:/out -v $MODEL:$MODEL:ro "${MNT[@]}" \
    -e PYTHONPATH=$PYP -e LD_LIBRARY_PATH=$LDP "${EXTRA[@]}" \
    -e NCCL_SOCKET_IFNAME=bond0 -e NCCL_DEBUG=WARN -e OMP_NUM_THREADS=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HOME=/out/cache/hf -e TRITON_CACHE_DIR=/out/cache/triton -e TORCH_EXTENSIONS_DIR=/out/cache/torch_ext \
    -e SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1 -e SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 -e SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=2048 \
    "${ENVX[@]}" $IMAGE bash -lc "exec python -m sglang.launch_server ${ARGS[*]} > /out/$RUN/server.log 2>&1" > /dev/null
  for i in $(seq 1 120); do
    sleep 10
    curl -sf -m 5 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && grep -q "fired up" "$OUT/$RUN/server.log" && return 0
    docker ps --format '{{.Names}}' | grep -qx demo_$RUN || { echo "  server died, see $OUT/$RUN/server.log"; return 1; }
  done
  echo "  server not ready after 20 min"; return 1
}

for R in $(seq 1 $ROUNDS); do
  LIST=$ARMS; [ $((R % 2)) = 0 ] && LIST=$(echo $ARMS | tr ' ' '\n' | tac | tr '\n' ' ')   # reverse order in even rounds
  for ARM in $LIST; do
    RUN=${ARM}_r$R
    until gpu_idle; do echo "$(date -u +%T) GPUs busy, waiting"; sleep 60; done
    echo "$(date -u +%T) start $RUN"
    if serve $ARM $RUN; then
      docker exec demo_$RUN python /sgl/examples/megamoe_waterfill_demo/bench_decode.py --url http://127.0.0.1:$PORT --model $MODEL \
        --prompts /data/gsm8k_prompts.json --ds gsm8k --all-prompts --max-prompt-len 512 --batches $BATCHES --repeats 2 \
        --output-length 256 --out /out/$RUN --tag $RUN > "$OUT/$RUN/bench.log" 2>&1
      echo "$(date -u +%T) done  $RUN | exchange timeouts: $(grep -c 'exchange timeout' "$OUT/$RUN/server.log")"
    fi
    docker stop -t 30 demo_$RUN > /dev/null 2>&1; docker rm demo_$RUN > /dev/null 2>&1
  done
done
python3 "$HERE/summarize.py" "$OUT" $ARMS
