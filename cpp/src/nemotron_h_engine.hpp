#pragma once

#include "mamba_kernel.hpp"
#include "nemo_attention.hpp"
#include "ops.hpp"
#include "s3fifo_pool.hpp"
#include "veystrix_render_c.h"

#include <mlx/mlx.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mx = mlx::core;

namespace veystrix_render {

// 52-layer hybrid pattern for Nemotron-Labs-Image-30B-A3B:
// M = Mamba-2 SSM, E = Sparse MoE (128 routed top-6 relu2 + 1 shared), * = GQA Attention.
inline constexpr const char* kNemotronHPattern =
    "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

struct NemotronHModelSpec {
  int hidden_size = 2688;
  int num_layers = 52;
  int mamba_num_heads = 64;
  int mamba_head_dim = 64;
  int ssm_state_size = 128;
  int conv_kernel = 4;
  int n_groups = 8;
  int num_attention_heads = 32;
  int num_kv_heads = 2;
  int head_dim = 128;
  float rope_theta = 10000.0f;
  int num_routed_experts = 128;
  int top_k = 6;
  int moe_intermediate_size = 1856;
  int shared_intermediate_size = 3712;
  int routed_bits = 4;
  int routed_group_size = 64;
  int shared_bits = 8;
  int vocab_size = 327680;
  float rms_norm_eps = 1e-5f;
};

struct MoeLayerWeights {
  Linear gate;  // router [num_routed_experts, hidden_size]
  QPacked routed_up;
  QPacked routed_down;
  Linear shared_up;
  Linear shared_down;
};

struct HybridLayer {
  char kind = 'M';  // 'M' | 'E' | '*'
  mx::array input_norm = mx::zeros({1}, mx::bfloat16);
  std::optional<MambaWeights> mamba;
  std::optional<NemoAttentionWeights> attn;
  std::optional<MoeLayerWeights> moe;
};

class NemotronHEngine {
 public:
  explicit NemotronHEngine(const vr_engine_config_t& cfg);
  ~NemotronHEngine();

  NemotronHEngine(const NemotronHEngine&) = delete;
  NemotronHEngine& operator=(const NemotronHEngine&) = delete;

  int generate(const int32_t* prompt_tokens,
               int32_t num_prompt_tokens,
               const vr_gen_params_t& params,
               vr_token_cb on_token,
               void* user_data);

  void trim_pool();
  vr_pool_stats_t pool_stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace veystrix_render
