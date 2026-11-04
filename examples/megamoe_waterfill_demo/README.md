# MegaMoE + Waterfill 示例：DeepSeek-V3 FP8 decode，H20 单机 EP8

**English summary.** On one 8×H20 node, DeepSeek-V3 FP8 decode with SGLang's DeepGEMM SM90 FP8 MegaMoE backend gains from Waterfill once two things are in place:

1. a DeepGEMM fix that aligns the symmetric-buffer data area. The 33-slot layout was only 16-byte aligned, which cost 22–28 µs per MoE layer.
2. a tile-aware Waterfill (TWF), which packs the shared-expert rows into whole 64-row tiles.

Results, measured as ms per decode step at 8–128 requests per rank, best of 2 repeats, mean of 2 interleaved rounds:
- **Without EPLB**, TWF is 0.5–1.8 ms/step faster than no Waterfill.
- **With EPLB**, EPLB+TWF is up to 1.6 ms/step faster than EPLB (−0.8 to −1.6 at 8–32 requests per rank), with one regression of +0.6 ms at 64 requests per rank.

Compared with the original EPLB baseline (no DeepGEMM fix), EPLB+TWF is up to 2.1 ms/step faster.

---

## 1. 结论

测量方法：每格是 decode 稳态的 ms/步；每 rank 的并发请求数为 8/16/32/64/128，总并发 = ×8。每个 batch 取 2 次测量里较好的一次，再对 2 轮交错取平均。所有 arm 都用 DeepGEMM 的 MegaMoE（`--moe-a2a-backend megamoe`）。

### 不做 EPLB（identity 放置）

| arm | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| static，原版 DeepGEMM | 36.09 | 41.94 | 49.16 | 58.28 | 86.25 |
| static + DeepGEMM fix | 35.82 | 41.38 | 48.48 | 57.69 | 86.32 |
| 原 Waterfill（按行），原版 DeepGEMM | 36.79 | 42.96 | 51.05 | 59.44 | 85.01 |
| 原 Waterfill + fix | 35.43 | 40.65 | 48.23 | 57.58 | 84.38 |
| **TWF + fix** | **35.02** | **40.01** | **47.23** | **57.23** | **84.53** |
| **TWF + fix − (static + fix)** | **−0.80** | **−1.37** | **−1.25** | **−0.46** | **−1.79** |

### EPLB（gsm8k 录的 r0 放置，同数据集）

| arm | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| EPLB，原版 DeepGEMM | 35.89 | 41.67 | 47.94 | 56.27 | 80.05 |
| EPLB + fix | 35.57 | 41.18 | 47.35 | 55.70 | 79.86 |
| EPLB + 原 Waterfill + fix | 35.29 | 40.51 | 47.45 | 56.58 | 79.93 |
| **EPLB + TWF + fix** | **34.71** | **39.55** | **46.55** | 56.31 | **79.60** |
| **EPLB + TWF + fix − (EPLB + fix)** | **−0.86** | **−1.63** | **−0.80** | +0.62 | **−0.26** |
| EPLB + TWF + fix − EPLB 原版 | −1.18 | −2.13 | −1.39 | +0.05 | −0.45 |

跨数据集：放置用 sharegpt 录，请求用 gsm8k，只跑 1 轮。EPLB + TWF + fix 比 EPLB + fix 快 0.79 / 1.26 / 1.29 / 0.17 / 1.82 ms/步。

**正确性**：teacher-forced NLL（gsm8k 256 条）全部在 0.1084–0.1087 之间，static 基线约 0.1086。TWF 的计数交换 0 次超时。

### 收益从哪里来

服务内 trace，不做 EPLB、带 fix。单位是每层 MoE 段的墙钟 µs，三列依次为每 rank 8 / 32 / 128 请求：

| arm | 8 | 32 | 128 |
|---|---|---|---|
| static | 443.9 | 620.8 | 1032.1 |
| TWF | 426.6 | 580.0 | 1000.0 |

- **收益**：共享专家进入 MegaMoE 后，不再在旁路 stream 上与 router GEMM 抢 SM。router GEMM 从 25–50 µs 回落到 4–9 µs。
- **代价**：MegaMoE 内多出共享块的计算。这部分代价靠 TWF（整块进谷底）加上 DeepGEMM fix（去掉多一个专家槽带来的对齐惩罚）压到很小。

## 2. 版本

| 项 | 版本 |
|---|---|
| GPU / 驱动 | 8× NVIDIA H20-3e（单机，NVLink），driver 580.95.05 |
| 镜像 | `lmsysorg/sglang:v0.5.21`（image id `sha256:e78bf907debd…`，2026-10-01）：deep_gemm 0.2.0、flashinfer 0.6.18、transformers 5.12.1 |
| 研究 overlay（通过 PYTHONPATH 覆盖镜像） | torch 2.14.1+cu130、triton 3.8.0、torchvision 0.29.1+cu130、sglang-kernel 0.4.10；DeepEP（PR483）+ nvshmem 3.5.21（MegaMoE 不用，只为与实测环境一致）。H20-17/24/25/28 的 `/raid/xutingz/decode_lb_20261022_19955594`（`site_torch_2141`、`site_vision_0291`、`site_sglang_kernel_0410`、`overlay3521/`） |
| 模型 | DeepSeek-V3 FP8（block 128×128，256 个 routed 专家）`/raid/xutingz/models/DeepSeek-V3` |
| SGLang | `xutizhou/sglang-moe-lb-waterfill-dev`，分支 `demo/megamoe-tile-waterfill`（基于 `2240dc7afe`） |
| DeepGEMM | `xutizhou/DeepGEMM`，分支 `demo/sm90-megamoe-waterfill`（基于 `sgl-project/DeepGEMM@4305ab71`。镜像里的 deep_gemm 0.2.0 就是这个 commit 的 `sgl_deep_gemm/` 包，3 个相关文件逐字节一致） |
| EvenMoE | `xutizhou/evenmoe`，分支 `demo/megamoe-tile-waterfill-base`（`c56ada7`，无改动，只是固定版本） |

## 3. 相对现有基础的改动

### DeepGEMM（2 个 commit）

1. **`sgl_deep_gemm/__init__.py`，`SM90SymmBuffer`（关键 fix）**
   - 原因：symm buffer 的数据区紧跟在 workspace 之后，而 workspace 大小随专家数变化。8 卡 × 33 个专家槽（Waterfill 每卡多一个共享槽）时，数据区只有 16B 对齐，TMA 和 uint4 访问跨 32B sector，每次 MegaMoE 调用多 22–28 µs（空槽也一样）。
   - 修法：多分配 `align` 字节，把本地视图和所有远端指针一起平移，使数据区 1024B 对齐（`DG_SM90_MEGA_MOE_DATA_ALIGN`，设 0 恢复原布局）。
   - 效果：输出逐位不变。256 专家的基线也只有 32B 对齐，修复后同样快 0.3–0.7 ms/步。
2. **`deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh`（小优化）**
   - 原因：小 batch 时 host 启发式让 33 槽每波 7 个专家（32 槽每波 8 个），多出一波。
   - 修法：kernel 内按 routed 专家数排波，共享槽并入最后一波。
   - 效果：fix 1 之后只剩约 1 µs/层，可选。

DeepGEMM 的 JIT kernel 在运行时从 `include/` 编译，所以 demo 不需要重编 deep_gemm。只要把这两个文件只读挂载到镜像的 `site-packages/deep_gemm/` 即可，见 `run_demo.sh`。

### SGLang（4 个 commit + 本目录）

1. **`python/sglang/srt/arg_groups/overrides.py`**：EvenMoE Waterfill pipeline 声明了 `requires_deepep`，原代码会把 `--moe-a2a-backend megamoe` 静默改成 deepep。这是 sgl-project/sglang#27350 在 EvenMoE 路径上的回退。改为保留 megamoe。
2. **`python/sglang/srt/eplb/moe_load_balancer_glue.py`、`evenmoe_wf_fused.py`、`wf_fused.cu`**：`EVM_WF_FUSED=1` 时，每层只用一个融合 kernel 完成 static 路由、负载计数、Waterfill 选择，并输出 top-9（第 9 列是共享专家行，发往某张卡的共享槽）。它代替多 kernel 的 EvenMoE pipeline，路由开销约 1.4 → 0.03–0.2 ms/步。
3. **`python/sglang/srt/eplb/evenmoe_tilewf.py`、`tilewf.cu`（TWF，`EVM_WF_TWF=1`）**：
   - 把全部 R·b 个共享行打包成 ceil(R·b/64) 个满 64 行块，逐块交给当前成本（块数 + 1.5 × 行数/64）最低的卡。限制接收后块数和行数都不超过 routed 的最大值。
   - 效果：共享块总数达到下限，0 个半块，最忙卡不多开块。
   - 实现：每层一个 CTA，在 CUDA graph 内，经 NVLink P2P 交换计数，各卡算出同一个计划。开销 5.3–6.7 µs/层。
4. **`python/sglang/srt/layers/moe/mega_moe.py`**：DP attention 下某个 EP rank 在某层可能没有 token，这时它跳过 TopK，TWF 的逐层计数交换就会卡死。修法：空闲 rank 也跑一次空 TopK（`EVM_WF_TWF=1` 时生效）。

### 启动参数（Waterfill arm 与 static arm 的区别）

- 去掉 `--disable-shared-experts-fusion`
- 加 `--moe-load-balancer-algorithm waterfill`
- 环境变量：`EVM_WF_FUSED=1 EVM_WF_TWF=1`

两类 arm 共用：
- `--moe-a2a-backend megamoe`
- `SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=2048`
- EPLB 时加 `--init-expert-location data/placement_eplb_gsm8k_ep8.json`；不做 EPLB 时用 `data/placement_identity_ep8.json`

## 4. 复现

```bash
# 在一台空闲的 8×H20 节点上（需要镜像、研究 overlay、模型，见第 2 节）
mkdir -p /raid/$USER/mm_wf_demo && cd /raid/$USER/mm_wf_demo
git clone -b demo/megamoe-tile-waterfill --filter=blob:none https://github.com/xutizhou/sglang-moe-lb-waterfill-dev.git sglang
git clone -b demo/sm90-megamoe-waterfill https://github.com/xutizhou/DeepGEMM.git DeepGEMM
git clone -b demo/megamoe-tile-waterfill-base https://github.com/xutizhou/evenmoe.git evenmoe
cd sglang/examples/megamoe_waterfill_demo
EVENMOE=$PWD/../../../evenmoe DG=$PWD/../../../DeepGEMM bash run_demo.sh          # 默认 5 个 arm × 1 轮，约 50 分钟
# ARMS="static_fix twf_fix eplb_static_fix eplb_twf_fix" ROUNDS=2 ... bash run_demo.sh  # 自选 arm、2 轮交错
```

- **arm 命名**：`[eplb_]<static|wf|twf>_<orig|fix>`。
  - `eplb_` 前缀表示 EPLB 放置；
  - `wf` 是原（按行）Waterfill，`twf` 是块感知 Waterfill；
  - `orig` 用镜像自带 DeepGEMM，`fix` 挂载本 demo 的 DeepGEMM 分支。
- **输出**：每个 arm 的 `server.log` / `bench.log` 在 `runs/<arm>_r<k>/`，最后 `summarize.py` 打印 ms/步表和两条差值。
- **其他环境变量**：`MODEL`、`OVERLAY`、`IMAGE`、`PORT`（默认 29280）、`BATCHES`。
- **本目录文件**：`run_demo.sh`（启动、压测、汇总）、`bench_decode.py`（固定请求的 decode 稳态 ms/步）、`summarize.py`、`data/`（gsm8k prompts、EPLB 与 identity 放置）。

## 5. 限制

- 只在 H20 单机 EP8、DSv3 FP8 上验证过。SM90 MegaMoE 依赖 NVLink 对称内存，不能跨节点。
- 依赖研究 overlay（torch 2.14.1 等），无法只用干净镜像跑。尚未移植到上游 sgl-project/sglang main；上游 nightly 已有原生 Waterfill 和 per-rank 共享槽，可作为移植目标。
- 每 rank 64 请求时，EPLB + TWF 比 EPLB 慢约 0.6 ms/步。此时 EPLB 后 routed 已较均衡，共享块的计算加上 H20 功耗墙导致的降频，超过了旁路 stream 省下的时间。
- 每 rank 256/512 请求的大 batch 未包含在本 demo 中。
