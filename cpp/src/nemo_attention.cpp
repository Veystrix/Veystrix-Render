#include "nemo_attention.hpp"

#include <mlx/fast.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace veystrix_render {

namespace {

constexpr int kKvGroupSize = 64;
constexpr int kKvBits = 8;
constexpr int kQueryTokens = 128;

mx::array slice_tokens(const mx::array& a, int start, int end) {
  const int nd = static_cast<int>(a.ndim());
  mx::Shape s(nd, 0), e(nd), st(nd, 1);
  for (int d = 0; d < nd; ++d) {
    e[d] = a.shape(d);
  }
  s[2] = start;
  e[2] = end;
  return mx::slice(a, s, e, st);
}

}  // namespace

mx::array nemo_attention_int8_forward(const mx::array& x,
                                      const NemoAttentionWeights& w,
                                      const NemoAttentionConfig& cfg,
                                      NemoInt8Cache& cache) {
  const int B = static_cast<int>(x.shape(0));
  const int S = static_cast<int>(x.shape(1));
  const int Hq = cfg.num_heads;
  const int Hkv = cfg.num_key_value_heads;
  const int D = cfg.head_dim;

  mx::array q = mx::transpose(
      mx::reshape(linear(x, w.q_proj), mx::Shape{B, S, Hq, D}), {0, 2, 1, 3});
  mx::array k = mx::transpose(
      mx::reshape(linear(x, w.k_proj), mx::Shape{B, S, Hkv, D}), {0, 2, 1, 3});
  mx::array v = mx::transpose(
      mx::reshape(linear(x, w.v_proj), mx::Shape{B, S, Hkv, D}), {0, 2, 1, 3});

  if (cfg.use_rope) {
    q = mx::fast::rope(
        q, D, /*traditional=*/false, cfg.rope_theta, /*scale=*/1.0f, cache.offset);
    k = mx::fast::rope(
        k, D, /*traditional=*/false, cfg.rope_theta, /*scale=*/1.0f, cache.offset);
  }

  std::vector<mx::array> qk = mx::quantize(k, kKvGroupSize, kKvBits, "affine");
  std::vector<mx::array> qv = mx::quantize(v, kKvGroupSize, kKvBits, "affine");
  if (qk.size() != 3 || qv.size() != 3) {
    throw std::runtime_error("nemo_attention_int8_forward: unexpected quantize output");
  }

  int consumed = 0;
  while (consumed < S) {
    const bool fresh = cache.blocks.empty() ||
                       cache.blocks.back().offset == cache.block_tokens;
    const int room = fresh ? cache.block_tokens
                           : (cache.block_tokens - cache.blocks.back().offset);
    const int take = std::min(S - consumed, room);

    mx::array pk = slice_tokens(qk[0], consumed, consumed + take);
    mx::array sk = slice_tokens(qk[1], consumed, consumed + take);
    mx::array bk = slice_tokens(qk[2], consumed, consumed + take);
    mx::array pv = slice_tokens(qv[0], consumed, consumed + take);
    mx::array sv = slice_tokens(qv[1], consumed, consumed + take);
    mx::array bv = slice_tokens(qv[2], consumed, consumed + take);

    if (fresh) {
      cache.blocks.emplace_back(
          std::move(pk), std::move(sk), std::move(bk),
          std::move(pv), std::move(sv), std::move(bv), take);
    } else {
      NemoInt8Block& block = cache.blocks.back();
      block.packed_k = mx::concatenate({block.packed_k, pk}, 2);
      block.scales_k = mx::concatenate({block.scales_k, sk}, 2);
      block.biases_k = mx::concatenate({block.biases_k, bk}, 2);
      block.packed_v = mx::concatenate({block.packed_v, pv}, 2);
      block.scales_v = mx::concatenate({block.scales_v, sv}, 2);
      block.biases_v = mx::concatenate({block.biases_v, bv}, 2);
      block.offset += take;
    }
    cache.offset += take;
    consumed += take;
  }

  mx::array attended = [&]() -> mx::array {
    if (cache.blocks.size() == 1) {
      const NemoInt8Block& block = cache.blocks[0];
      mx::array dk = mx::dequantize(
          block.packed_k, block.scales_k, block.biases_k,
          kKvGroupSize, kKvBits, "affine");
      mx::array dv = mx::dequantize(
          block.packed_v, block.scales_v, block.biases_v,
          kKvGroupSize, kKvBits, "affine");
      return mx::fast::scaled_dot_product_attention(
          q, dk, dv, cfg.scale,
          /*window_size=*/-1,
          /*mask_mode=*/S > 1 ? "causal" : "",
          /*mask_arr=*/std::nullopt,
          /*sinks=*/std::nullopt);
    }

    const int G = Hq / Hkv;
    const int offset = cache.offset - S;
    std::vector<mx::array> outputs;
    const mx::array neg_inf = mx::array(-std::numeric_limits<float>::infinity());

    for (int start = 0; start < S; start += kQueryTokens) {
      const int end = std::min(S, start + kQueryTokens);
      const int qlen = end - start;
      mx::array qc = slice_tokens(q, start, end);
      mx::array qf = mx::astype(qc, mx::float32) * mx::array(cfg.scale);
      qf = mx::reshape(qf, mx::Shape{B, Hkv, G, qlen, D});
      mx::array positions = mx::arange(offset + start, offset + end, 1, mx::int32);

      std::optional<mx::array> previous_max;
      std::optional<mx::array> normalizer;
      std::optional<mx::array> weighted;

      for (size_t bi = 0; bi < cache.blocks.size(); ++bi) {
        const NemoInt8Block& block = cache.blocks[bi];
        const int first = static_cast<int>(bi) * cache.block_tokens;
        if (first >= offset + end) break;

        mx::array pk = mx::expand_dims(block.packed_k, -3);
        mx::array sk = mx::expand_dims(block.scales_k, -3);
        mx::array bk = mx::expand_dims(block.biases_k, -3);
        mx::array pv = mx::expand_dims(block.packed_v, -3);
        mx::array sv = mx::expand_dims(block.scales_v, -3);
        mx::array bv = mx::expand_dims(block.biases_v, -3);

        mx::array scores = mx::quantized_matmul(
            qf, pk, sk, bk, /*transpose=*/true, kKvGroupSize, kKvBits, "affine");
        if (first + block.offset > offset + start + 1) {
          mx::array keypos = mx::arange(first, first + block.offset, 1, mx::int32);
          mx::array valid = mx::reshape(positions, mx::Shape{qlen, 1}) >=
                            mx::reshape(keypos, mx::Shape{1, block.offset});
          scores = mx::where(valid, scores, neg_inf);
        }

        mx::array maximum = mx::max(scores, -1, /*keepdims=*/true);
        if (previous_max) {
          maximum = mx::maximum(maximum, *previous_max);
        }
        mx::array weights = mx::exp(scores - maximum);
        mx::array total = mx::sum(weights, -1, /*keepdims=*/true);
        mx::array result = mx::quantized_matmul(
            weights, pv, sv, bv, /*transpose=*/false, kKvGroupSize, kKvBits, "affine");
        if (previous_max) {
          mx::array correction = mx::exp(*previous_max - maximum);
          total = total + *normalizer * correction;
          result = result + *weighted * correction;
        }
        previous_max = maximum;
        normalizer = total;
        weighted = result;
      }

      mx::array out = mx::astype(*weighted / *normalizer, q.dtype());
      outputs.push_back(mx::reshape(out, mx::Shape{B, Hq, qlen, D}));
    }
    return outputs.size() == 1 ? outputs[0] : mx::concatenate(outputs, 2);
  }();

  mx::array out = mx::reshape(
      mx::transpose(attended, {0, 2, 1, 3}), mx::Shape{B, S, Hq * D});
  return linear(out, w.o_proj);
}

}  // namespace veystrix_render
