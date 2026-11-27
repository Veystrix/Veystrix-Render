#pragma once

#include "ops.hpp"

#include <mlx/mlx.h>

#include <optional>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace veystrix_render {

struct NemoAttentionConfig {
  int hidden_size = 2688;
  int num_heads = 32;
  int num_key_value_heads = 2;
  int head_dim = 128;
  float scale = 0.08838834764831845f;  // 128^-0.5
  float rope_theta = 10000.0f;
  bool use_rope = true;
};

struct NemoAttentionWeights {
  Linear q_proj;
  Linear k_proj;
  Linear v_proj;
  Linear o_proj;
};

struct NemoInt8Block {
  mx::array packed_k, scales_k, biases_k;
  mx::array packed_v, scales_v, biases_v;
  int offset = 0;

  NemoInt8Block(mx::array pk, mx::array sk, mx::array bk,
                mx::array pv, mx::array sv, mx::array bv, int off)
      : packed_k(std::move(pk)),
        scales_k(std::move(sk)),
        biases_k(std::move(bk)),
        packed_v(std::move(pv)),
        scales_v(std::move(sv)),
        biases_v(std::move(bv)),
        offset(off) {}
};

struct NemoInt8Cache {
  std::vector<NemoInt8Block> blocks;
  int offset = 0;
  int block_tokens = 4096;
};

mx::array nemo_attention_int8_forward(const mx::array& x,
                                      const NemoAttentionWeights& w,
                                      const NemoAttentionConfig& cfg,
                                      NemoInt8Cache& cache);

}  // namespace veystrix_render
