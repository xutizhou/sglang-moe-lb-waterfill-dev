# 复现：DeepGEMM MegaMoE 上 Waterfill（TWF）相对 EPLB 的 decode 性能收益

目标：在一台 8×H20 上，从 GitHub 拉代码，复现两条结论（DeepSeek-V3 FP8 decode，attn-DP8 + EP8）：

1. **不做 EPLB**：按块 Waterfill（TWF）比无 Waterfill 快 0.5–1.8 ms/步。
2. **做 EPLB**：EPLB + TWF 比 EPLB 快，每 rank 8–32 请求时快 0.8–1.6 ms/步，128 请求时快 0.3 ms/步；64 请求时慢约 0.6 ms/步。比原始 EPLB（不带 DeepGEMM fix）快至多 2.1 ms/步。

## 0. 前提

| 项 | 要求 |
|---|---|
| GPU | 单机 8×H20（SM90，NVLink 全互联）。SM90 MegaMoE 依赖 NVLink 对称内存，不能跨节点。其他 SM90 8 卡机（H100/H200）理论上能跑，没验证过 |
| 驱动 | ≥ 580（CUDA 13）；实测 580.95.05 |
| 软件 | docker + NVIDIA container toolkit；能访问 GitHub 和 PyPI（只在 setup 时） |
| 模型 | DeepSeek-V3 FP8（HF `deepseek-ai/DeepSeek-V3`），约 690 GB，默认路径 `/raid/xutingz/models/DeepSeek-V3`，可用 `MODEL=` 改 |
| 磁盘 | overlay 约 6 GB；每个 arm 的日志约几十 MB |
| 端口 | 29280（可用 `PORT=` 改） |

**为什么需要 overlay**：这份 SGLang（`2240dc7afe` 基线）需要 torch 2.14.1，而镜像 `lmsysorg/sglang:v0.5.21` 自带的 torch 版本更旧。所以用 `pip --target` 装一套 torch 2.14.1 / torchvision 0.29.1 / sglang-kernel 0.4.10，通过 `PYTHONPATH` 覆盖镜像，不改镜像本身。H20-17/24/25/28 上已有现成的 overlay（`/raid/xutingz/decode_lb_20261022_19955594`），脚本会自动使用。

## 1. 拉代码

```bash
mkdir -p /raid/$USER/mm_wf_demo && cd /raid/$USER/mm_wf_demo
git clone -b demo/megamoe-tile-waterfill --filter=blob:none https://github.com/xutizhou/sglang-moe-lb-waterfill-dev.git sglang
cd sglang/examples/megamoe_waterfill_demo
bash setup.sh
```

`setup.sh` 做四件事：
1. 把下面两个仓库按固定 commit 克隆到 `sglang` 旁边：
   - `xutizhou/DeepGEMM@demo/sm90-megamoe-waterfill`（`5a9f6f0789`）
   - `xutizhou/evenmoe@demo/megamoe-tile-waterfill-base`（`c56ada7f3d`）
2. 拉镜像 `lmsysorg/sglang:v0.5.21`。
3. 没有 overlay 时，在镜像里用 pip 现装到 `../../../overlay`。
4. 检查模型路径。

## 2. 运行

```bash
bash run_demo.sh                                   # 默认 5 个 arm × 1 轮，约 50 分钟
ROUNDS=2 bash run_demo.sh                          # 2 轮，第 2 轮倒序交错，更稳
ARMS="eplb_static_fix eplb_twf_fix" bash run_demo.sh   # 只跑 EPLB 对比
```

- 每个 arm 依次执行：起服务（首次有 JIT 编译，3–5 分钟）→ 压测 → 停服务。
- 压测设置：总并发为 64/128/256/512/1024，即每 rank 8–128 请求；gsm8k prompt；输出 256 token；每个 batch 先 1 次 warmup，再 2 次测量。
- 启动前和每个 arm 之间都会检查 GPU 是否空闲（每卡 < 1000 MiB），有人占用就等，不抢。

### arm 命名

格式为 `[eplb_]<static|wf|twf>_<orig|fix>`：

| 部分 | 取值 | 含义 |
|---|---|---|
| 前缀 | `eplb_` | 用 `data/placement_eplb_gsm8k_ep8.json`（gsm8k 录的 EPLB r0 放置） |
| | 无前缀 | 用 identity 放置，即不做 EPLB |
| 负载均衡 | `static` | 无 Waterfill，共享专家在旁路 stream 上算（`--disable-shared-experts-fusion`） |
| | `wf` | 原（按行）Waterfill：`--moe-load-balancer-algorithm waterfill`，`EVM_WF_FUSED=1` |
| | `twf` | 按块 Waterfill：在 `wf` 基础上加 `EVM_WF_TWF=1` |
| DeepGEMM | `orig` | 镜像自带的 DeepGEMM |
| | `fix` | 把 DeepGEMM demo 分支的两个文件只读挂载覆盖到镜像（对齐 fix + 排波补丁），不需要重编 |

所有 arm 都用 `--moe-a2a-backend megamoe`，并设 `SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=2048`。

## 3. 预期输出

`run_demo.sh` 结束时，`summarize.py` 会打印类似下表的结果（ms/步）。数字取自我们的实测，2 轮均值，H20-25：

```
| arm | 8 | 16 | 32 | 64 | 128 |
| eplb_static_orig | 35.89 | 41.67 | 47.94 | 56.27 | 80.05 |
| eplb_static_fix  | 35.57 | 41.18 | 47.35 | 55.70 | 79.86 |
| eplb_twf_fix     | 34.71 | 39.55 | 46.55 | 56.31 | 79.60 |
| static_fix       | 35.82 | 41.38 | 48.48 | 57.69 | 86.32 |
| twf_fix          | 35.02 | 40.01 | 47.23 | 57.23 | 84.53 |
| twf_fix - static_fix             | -0.80 | -1.37 | -1.25 | -0.46 | -1.79 |
| eplb_twf_fix - eplb_static_fix   | -0.86 | -1.63 | -0.80 | +0.62 | -0.26 |
| eplb_twf_fix - eplb_static_orig  | -1.18 | -2.13 | -1.39 | +0.05 | -0.45 |
```

单轮的波动约 ±0.3 ms/步（每 rank 128 请求时约 ±0.5）。只看差值的符号和量级就够：
- 每 rank 8–32 请求时 TWF 稳定领先；
- 64 请求时，EPLB + TWF 落后约 0.5 ms 属于已知现象。

## 4. 检查与排错

| 现象 | 处理 |
|---|---|
| `server died` | 看 `runs/<arm>_r<k>/server.log`。常见原因：模型路径不对、overlay 缺失（先跑 `setup.sh`）、端口被占（改 `PORT`） |
| TWF arm 卡住或很慢 | `grep -c 'exchange timeout' runs/*twf*/server.log` 应为 0。不为 0 说明某些 EP rank 没参与每层的计数交换。本分支已让空闲 rank 也跑一次空 TopK（`layers/moe/mega_moe.py`）。每 rank 256/512 的大 batch 下还观察到少量超时，正在查，本 demo 不含大 batch |
| `orig` 和 `fix` 一样快 | 确认容器里挂载生效：`docker inspect demo_<run> \| grep deep_gemm` 应能看到两个挂载 |
| 正确性 | 实测 teacher-forced NLL（gsm8k 256 条）各 arm 都在 0.1084–0.1087；本 demo 不带 NLL 脚本 |
| GPU 被占用 | 脚本会一直等。确认 `nvidia-smi` 空闲后再跑，不要终止别人的进程 |

## 5. 改了什么

改动分在 3 个仓库，详见 [`README.md`](README.md) 第 3 节：

| 仓库 | 改动 |
|---|---|
| DeepGEMM | `sgl_deep_gemm/__init__.py`：symm buffer 数据区 1024B 对齐（关键）；`scheduler/mega_moe.cuh`：排波补丁 |
| SGLang | ① `arg_groups/overrides.py`：Waterfill 时保留 megamoe<br>② `eplb/moe_load_balancer_glue.py`、`evenmoe_wf_fused.py`、`wf_fused.cu`：融合 Waterfill 路由<br>③ `eplb/evenmoe_tilewf.py`、`tilewf.cu`：TWF<br>④ `layers/moe/mega_moe.py`：空闲 rank 锁步 |
| EvenMoE | 无改动，固定在 `c56ada7` |
