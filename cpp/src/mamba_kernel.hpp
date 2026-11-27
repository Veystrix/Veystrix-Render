#pragma once

#include "ops.hpp"

#include <mlx/mlx.h>

namespace mx = mlx::core;

namespace veystrix_render {

struct MambaConfig {
  int hidden_size = 2688;
  int num_heads = 64;
  int head_dim = 64;
  int n_groups = 8;
  int ssm_state_size = 128;
  int conv_kernel = 4;
  int intermediate_size = 4096;  // num_heads * head_dim
  int conv_dim = 6144;           // intermediate_size + 2 * n_groups * ssm_state_size
  float eps = 1e-5f;
  float time_step_min = 0.001f;
  float time_step_max = 0.1f;
};

struct MambaWeights {
  Linear in_proj;
  mx::array conv1d_weight;  // [conv_dim, K, 1]
  mx::array conv1d_bias;    // [conv_dim] (empty if none)
  mx::array A_log;          // [H] f32
  mx::array dt_bias;        // [H] f32
  mx::array D;              // [H] f32
  mx::array norm_weight;    // [I]
  Linear out_proj;

  MambaWeights(Linear in, mx::array cw, mx::array cb, mx::array alog,
               mx::array dtb, mx::array d, mx::array nw, Linear out)
      : in_proj(std::move(in)),
        conv1d_weight(std::move(cw)),
        conv1d_bias(std::move(cb)),
        A_log(std::move(alog)),
        dt_bias(std::move(dtb)),
        D(std::move(d)),
        norm_weight(std::move(nw)),
        out_proj(std::move(out)) {}
};

struct MambaCacheState {
  mx::array conv_state;  // [B, K-1, conv_dim]
  mx::array ssm_state;   // [B, H, Dh, Ds] f32

  MambaCacheState(mx::array c, mx::array s)
      : conv_state(std::move(c)), ssm_state(std::move(s)) {}
};

struct MambaLayerOutput {
  mx::array output;
  mx::array conv_state;
  mx::array ssm_state;
};

struct SSMStepOutput {
  mx::array y;
  mx::array state;
};

SSMStepOutput mamba_ssm_step_kernel(
    const mx::array& hidden_states,
    const mx::array& A_log,
    const mx::array& B,
    const mx::array& C,
    const mx::array& D,
    const mx::array& dt_raw,
    const mx::array& dt_bias,
    const mx::array& state,
    float time_step_min,
    float time_step_max);

MambaLayerOutput mamba_layer_forward(const mx::array& x,
                                     const MambaWeights& w,
                                     const MambaCacheState& cache,
                                     const MambaConfig& cfg);

}  // namespace veystrix_render
