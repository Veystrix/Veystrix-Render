#include "mamba_kernel.hpp"
#include "nemo_attention.hpp"
#include "ops.hpp"

#include <mlx/mlx.h>

#include <cassert>
#include <cmath>
#include <iostream>

namespace mx = mlx::core;
using namespace veystrix_render;

int main() {
  // 1. Mamba-2 SSM Metal kernel + full Mamba-2 layer forward pass.
  {
    MambaConfig mcfg;
    mcfg.hidden_size = 64;
    mcfg.num_heads = 4;
    mcfg.head_dim = 16;
    mcfg.n_groups = 2;
    mcfg.ssm_state_size = 32;
    mcfg.conv_kernel = 4;
    mcfg.intermediate_size = 64;
    mcfg.conv_dim = 64 + 2 * 2 * 32;

    MambaWeights mw(
        Linear(mx::zeros({mcfg.intermediate_size + mcfg.conv_dim + mcfg.num_heads, mcfg.hidden_size}, mx::bfloat16)),
        mx::zeros({mcfg.conv_dim, mcfg.conv_kernel, 1}, mx::bfloat16),
        mx::zeros({mcfg.conv_dim}, mx::bfloat16),
        mx::zeros({mcfg.num_heads}, mx::float32),
        mx::zeros({mcfg.num_heads}, mx::float32),
        mx::ones({mcfg.num_heads}, mx::float32),
        mx::ones({mcfg.intermediate_size}, mx::bfloat16),
        Linear(mx::zeros({mcfg.hidden_size, mcfg.intermediate_size}, mx::bfloat16)));

    MambaCacheState cache(
        mx::zeros({1, mcfg.conv_kernel - 1, mcfg.conv_dim}, mx::bfloat16),
        mx::zeros({1, mcfg.num_heads, mcfg.head_dim, mcfg.ssm_state_size}, mx::float32));

    mx::array x = mx::random::normal({1, 1, mcfg.hidden_size}, mx::bfloat16);
    MambaLayerOutput out = mamba_layer_forward(x, mw, cache, mcfg);
    mx::eval(out.output, out.conv_state, out.ssm_state);
    assert(out.output.shape() == (mx::Shape{1, 1, mcfg.hidden_size}));
    assert(out.ssm_state.dtype() == mx::float32);
  }

  // 2. GQA Attention + RoPE + INT8 affine block KV cache.
  {
    NemoAttentionConfig acfg;
    acfg.hidden_size = 128;
    acfg.num_heads = 4;
    acfg.num_key_value_heads = 2;
    acfg.head_dim = 64;
    acfg.scale = 1.0f / std::sqrt(64.0f);
    acfg.use_rope = true;

    NemoAttentionWeights aw;
    aw.q_proj = Linear(mx::random::normal({acfg.num_heads * acfg.head_dim, acfg.hidden_size}, mx::bfloat16));
    aw.k_proj = Linear(mx::random::normal({acfg.num_key_value_heads * acfg.head_dim, acfg.hidden_size}, mx::bfloat16));
    aw.v_proj = Linear(mx::random::normal({acfg.num_key_value_heads * acfg.head_dim, acfg.hidden_size}, mx::bfloat16));
    aw.o_proj = Linear(mx::random::normal({acfg.hidden_size, acfg.num_heads * acfg.head_dim}, mx::bfloat16));

    NemoInt8Cache cache;
    mx::array x = mx::random::normal({1, 2, acfg.hidden_size}, mx::bfloat16);
    mx::array y = nemo_attention_int8_forward(x, aw, acfg, cache);
    mx::eval(y);
    assert(y.shape() == (mx::Shape{1, 2, acfg.hidden_size}));
    assert(cache.offset == 2);
  }

  // 3. Relu2 Q4 G64 routed MoE + Q8 shared expert.
  {
    const int hidden = 64;
    const int inter = 64;
    const int n_exp = 8;
    auto up_q = mx::quantize(mx::random::normal({n_exp, inter, hidden}, mx::bfloat16), 64, 4, "affine");
    auto dn_q = mx::quantize(mx::random::normal({n_exp, hidden, inter}, mx::bfloat16), 64, 4, "affine");
    QPacked up(up_q[0], up_q[1], up_q[2], 64, 4);
    QPacked down(dn_q[0], dn_q[1], dn_q[2], 64, 4);

    mx::array x = mx::random::normal({1, hidden}, mx::bfloat16);
    mx::array logits = mx::random::normal({1, n_exp}, mx::float32);
    RouterOutput r = router(logits, 2);
    mx::array y_routed = moe_block_relu2(x, r.indices, r.scores, up, down);

    auto sup_q = mx::quantize(mx::random::normal({inter, hidden}, mx::bfloat16), 64, 8, "affine");
    auto sdn_q = mx::quantize(mx::random::normal({hidden, inter}, mx::bfloat16), 64, 8, "affine");
    Linear sup = Linear::quantized(sup_q[0], sup_q[1], sup_q[2], 64, 8);
    Linear sdn = Linear::quantized(sdn_q[0], sdn_q[1], sdn_q[2], 64, 8);
    mx::array y_shared = shared_expert_relu2(x, sup, sdn);

    mx::array y = y_routed + y_shared;
    mx::eval(y);
    assert(y.shape() == (mx::Shape{1, hidden}));
  }

  std::cout << "test_kernels: PASSED\n";
  return 0;
}
