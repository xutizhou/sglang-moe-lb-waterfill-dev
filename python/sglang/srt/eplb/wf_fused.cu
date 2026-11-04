// Fused Waterfill (EvenMoE "static+waterfill", local rank-load mode) in ONE kernel per MoE layer:
//   logical -> physical (framework static map) + this rank's routed load per destination rank + Waterfill shared-expert
//   destination (bit-exact port of evenmoe.kernels.ops.waterfill._waterfill_select_kernel, ALLOW_ALL_RANKS=True)
//   + materialization into SGLang's DeepEP interleaved layout (evenmoe.kernels.ops.shared_expert).
// Replaces ~7 small kernels (static gather, clamp/where, zero + rank count, waterfill select, materialize).
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

constexpr int ROWS = 64;   // rows per CTA; every CTA recounts the (tiny) whole batch so no grid-wide sync is needed
constexpr int NT = 256;

template <int R, int K>
__global__ void __launch_bounds__(NT) wf_fused_kernel(
    const int* __restrict__ topk, const float* __restrict__ w_in, int n, const int* __restrict__ nvalid_ptr,
    const int64_t* __restrict__ defmap, int num_logical, int src, int old_per, int new_per, float shared_w, int numer, int denom,
    int64_t* __restrict__ ids_out, float* __restrict__ w_out, int64_t* __restrict__ phys_out, int64_t* __restrict__ rank_out) {
  __shared__ int cnt[R];
  __shared__ long long sp[ROWS * K];
  const int tid = threadIdx.x, row0 = blockIdx.x * ROWS, nrow = min(ROWS, n - row0);
  const int nvalid = nvalid_ptr ? min(n, *nvalid_ptr) : n;
  if (tid < R) cnt[tid] = 0;
  __syncthreads();
  for (int e = tid; e < nvalid * K; e += NT) {  // whole-batch routed load of this source rank
    const int l = topk[e];
    const long long p = (l >= 0 && l < num_logical) ? defmap[l] : l;
    if (p >= 0) atomicAdd(&cnt[p / old_per], 1);
    const int row = e / K - row0;
    if (row >= 0 && row < nrow) sp[row * K + e % K] = p;
  }
  for (int e = tid; e < nrow * K; e += NT) if (row0 + e / K >= nvalid) sp[e] = -1;  // padded rows
  __syncthreads();
  long long tot = 0;
#pragma unroll
  for (int r = 0; r < R; ++r) tot += cnt[r];
  const long long target = (tot + tot / K + R - 1) / R;  // local mode: rank_load == routed_load
  int wgt[R]; int total_w = 0;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    int w = (int)(target > cnt[r] ? target - cnt[r] : 0);
    if (r != src) w = (w * denom) / numer;
    wgt[r] = w; total_w += w;
  }
  long long best_count = cnt[src]; int best_rank = src;
#pragma unroll
  for (int r = 0; r < R; ++r) if ((long long)cnt[r] * numer < best_count * denom) { best_count = cnt[r]; best_rank = r; }
  for (int e = tid; e < nrow * K; e += NT) {  // routed part of the DeepEP layout
    const int i = row0 + e / K, s = e % K; const long long p = sp[e];
    if (phys_out) phys_out[(long long)i * K + s] = p;
    ids_out[(long long)i * (K + 1) + s] = p >= 0 ? p + p / old_per : p;
    w_out[(long long)i * (K + 1) + s] = p >= 0 ? w_in[(long long)i * K + s] : 0.f;
  }
  for (int r = tid; r < nrow; r += NT) {  // shared-expert destination (bit-exact Waterfill) + its slot
    const int i = row0 + r;
    bool has_valid = false;
#pragma unroll
    for (int s = 0; s < K; ++s) has_valid |= sp[r * K + s] >= 0;
    int chosen = src;
    if (total_w > 0) {
      unsigned seed = (unsigned)i ^ ((unsigned)src * 0x9E3779B9u);
      seed = seed * 1664525u + 1013904223u;
      const int sample = (int)(seed % (unsigned)total_w);
      int cum = 0;
#pragma unroll
      for (int q = 0; q < R; ++q) { if (sample >= cum && sample < cum + wgt[q]) chosen = q; cum += wgt[q]; }
    }
    long long final_rank = total_w > 0 ? chosen : best_rank;
    if (!has_valid) final_rank = -1;
    if (rank_out) rank_out[i] = final_rank;
    ids_out[(long long)i * (K + 1) + K] = (has_valid && final_rank >= 0) ? final_rank * new_per + old_per : -1;
    w_out[(long long)i * (K + 1) + K] = has_valid ? shared_w : 0.f;
  }
}

void wf_fused(torch::Tensor topk, torch::Tensor w_in, torch::Tensor nvalid, torch::Tensor defmap, int64_t src, int64_t R, int64_t old_per,
              double shared_w, int64_t numer, int64_t denom, torch::Tensor ids_out, torch::Tensor w_out, torch::Tensor phys_out, torch::Tensor rank_out) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int n = topk.size(0), K = topk.size(1);
  if (n == 0) return;
  const int* nv = nvalid.numel() ? nvalid.data_ptr<int>() : nullptr;
  int64_t* po = phys_out.numel() ? phys_out.data_ptr<int64_t>() : nullptr;
  int64_t* ro = rank_out.numel() ? rank_out.data_ptr<int64_t>() : nullptr;
#define L(RR, KK) wf_fused_kernel<RR, KK><<<(n + ROWS - 1) / ROWS, NT, 0, stream>>>(topk.data_ptr<int>(), w_in.data_ptr<float>(), n, nv, defmap.data_ptr<int64_t>(), \
      (int)defmap.size(0), (int)src, (int)old_per, (int)old_per + 1, (float)shared_w, (int)numer, (int)denom, ids_out.data_ptr<int64_t>(), \
      w_out.data_ptr<float>(), po, ro)
  if (K == 8 && R == 8) L(8, 8); else if (K == 8 && R == 16) L(16, 8); else if (K == 8 && R == 4) L(4, 8); else if (K == 6 && R == 8) L(8, 6);
  else TORCH_CHECK(false, "unsupported R/K");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("wf_fused", &wf_fused); }
