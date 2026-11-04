"""Fused Waterfill fast path for SGLang's EvenMoE glue (EVM_WF_FUSED=1).

One CUDA kernel per MoE layer replaces static routing + rank-load count + Waterfill select + materialization
(bit-exact with EvenMoE static+waterfill). Output is top-(K+1): column K is the token's shared-expert row, sent to
the per-rank shared slot (rank * (E/R + 1) + E/R) chosen by Waterfill.

EVM_WF_TWF=1 switches to the tile-aware Waterfill (evenmoe_tilewf.py / tilewf.cu): the shared rows of all ranks are
packed into whole 64-row tiles and each tile goes to the least-loaded rank, never opening partial tiles on many ranks
or adding a tile to the busiest rank (needs a per-layer P2P count exchange).
"""
import os
import torch

_MOD = None
_DM = {}


def enabled():
    return os.environ.get("EVM_WF_FUSED", "0") == "1"


def _mod():
    global _MOD
    if _MOD is None:
        from torch.utils.cpp_extension import load
        name = "wf_fused"
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".cu")
        bdir = os.environ.get("EVM_WF_BUILD", "/tmp/evm_wf_build"); os.makedirs(bdir, exist_ok=True)
        _MOD = load(name, [src], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90,code=sm_90"], build_directory=bdir, verbose=False)
    return _MOD


def route(*, live_metadata, layer_id, ep_size, ep_rank, topk_ids, topk_weights, num_token_non_padded, routed_scaling_factor):
    """returns (expanded_ids [n,K+1] int64, expanded_weights [n,K+1] fp32, physical_ids [n,K] int64)"""
    if os.environ.get("EVM_WF_TWF", "0") == "1":  # tile-aware Waterfill: whole 64-row shared tiles, any receiver
        from sglang.srt.eplb import evenmoe_tilewf
        return evenmoe_tilewf.route(live_metadata=live_metadata, layer_id=layer_id, ep_size=ep_size, ep_rank=ep_rank, topk_ids=topk_ids,
                                    topk_weights=topk_weights, num_token_non_padded=num_token_non_padded, routed_scaling_factor=routed_scaling_factor)
    dm = _DM.get(layer_id)
    if dm is None or dm.device != topk_ids.device:
        rd = getattr(live_metadata, "logical_to_rank_dispatch_physical_map", None)
        src_map = rd[layer_id] if rd is not None else live_metadata.logical_to_all_physical_map[layer_id][:, 0]
        dm = src_map.to(device=topk_ids.device, dtype=torch.int64).contiguous()
        _DM[layer_id] = dm
    n, k = topk_ids.shape
    ids = torch.empty((n, k + 1), dtype=torch.int64, device=topk_ids.device)
    w = torch.empty((n, k + 1), dtype=torch.float32, device=topk_ids.device)
    phys = torch.empty((n, k), dtype=torch.int64, device=topk_ids.device)
    tk = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
    tw = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.float().contiguous()
    nv = num_token_non_padded.to(torch.int32).reshape(-1)[:1] if isinstance(num_token_non_padded, torch.Tensor) else torch.empty(0, dtype=torch.int32, device=tk.device)
    old_per = int(live_metadata.num_physical_experts) // ep_size
    rsf = routed_scaling_factor if routed_scaling_factor else 1.0
    e = torch.empty(0, dtype=torch.int64, device=tk.device)
    _mod().wf_fused(tk, tw, nv, dm, ep_rank, ep_size, old_per, 1.0 / rsf, 11, 10, ids, w, phys, e)
    return ids, w, phys
