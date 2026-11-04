# MegaMoE + Waterfill demo (branch `demo/megamoe-tile-waterfill`)

This branch reproduces the decode speed-up of the tile-aware Waterfill (TWF) on DeepGEMM's SM90 FP8 MegaMoE
(DeepSeek-V3 FP8, one 8xH20 node), with and without EPLB.

- Results, versions and the list of changes: [`examples/megamoe_waterfill_demo/README.md`](examples/megamoe_waterfill_demo/README.md)
- Step-by-step reproduction: [`examples/megamoe_waterfill_demo/REPRODUCE.md`](examples/megamoe_waterfill_demo/REPRODUCE.md)

```bash
git clone -b demo/megamoe-tile-waterfill --filter=blob:none https://github.com/xutizhou/sglang-moe-lb-waterfill-dev.git sglang
cd sglang/examples/megamoe_waterfill_demo && bash setup.sh && bash run_demo.sh
```
