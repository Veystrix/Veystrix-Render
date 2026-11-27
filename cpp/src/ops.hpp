#pragma once

#include <mlx/mlx.h>

#include <optional>
#include <utility>

namespace mx = mlx::core;

namespace veystrix_render {

struct QPacked {
  mx::array w;
  mx::array scales;
  mx::array biases;
  int group_size = 64;
  int bits = 4;

  QPacked() = delete;
  QPacked(mx::array w_, mx::array s_, mx::array b_, int gs, int b)
      : w(std::move(w_)),
        scales(std::move(s_)),
        biases(std::move(b_)),
        group_size(gs),
        bits(b) {}
};

struct Linear {
  std::optional<mx::array> dense;
  std::optional<QPacked> q;
  std::optional<mx::array> bias;

  Linear() = default;
  Linear(mx::array d) : dense(std::move(d)) {}

  static Linear quantized(mx::array w, mx::array s, mx::array b,
                          int gs, int bits,
                          std::optional<mx::array> bias = std::nullopt) {
    Linear l;
    l.q.emplace(std::move(w), std::move(s), std::move(b), gs, bits);
    l.bias = std::move(bias);
    return l;
  }
};

struct RouterOutput {
  mx::array indices;  // int32 [T, top_k]
  mx::array scores;   // float [T, top_k]
};

mx::array linear(const mx::array& x, const Linear& l);
mx::array rms_norm(const mx::array& x, const mx::array& weight, float eps);
mx::array hc_silu(const mx::array& x);
mx::array swiglu(const mx::array& gate, const mx::array& up);
mx::array relu2(const mx::array& x);

RouterOutput router(const mx::array& logits, int top_k);

mx::array q4_projection(const mx::array& x,
                        const QPacked& proj,
                        const mx::array& route,
                        bool sorted_indices = false);

mx::array moe_block_relu2(const mx::array& x,
                          const mx::array& route,
                          const mx::array& scores,
                          const QPacked& up,
                          const QPacked& down);

mx::array moe_block_relu2_sorted(const mx::array& x,
                                 const mx::array& route,
                                 const mx::array& scores,
                                 const QPacked& up,
                                 const QPacked& down);

mx::array shared_expert_relu2(const mx::array& x,
                              const Linear& up_proj,
                              const Linear& down_proj);

}  // namespace veystrix_render
