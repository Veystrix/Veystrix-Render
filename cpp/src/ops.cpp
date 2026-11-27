#include "ops.hpp"

#include <stdexcept>
#include <vector>

namespace veystrix_render {

mx::array linear(const mx::array& x, const Linear& l) {
  mx::array out = [&]() -> mx::array {
    if (l.q) {
      const QPacked& q = *l.q;
      std::optional<mx::array> biases =
          q.biases.size() ? std::optional<mx::array>(q.biases) : std::nullopt;
      return mx::quantized_matmul(
          x, q.w, q.scales, biases, /*transpose=*/true,
          q.group_size, q.bits, "affine");
    }
    if (l.dense) {
      return mx::matmul(x, mx::transpose(*l.dense));
    }
    throw std::runtime_error("linear(): neither dense nor quantized weight is set");
  }();
  if (l.bias) {
    out = out + *l.bias;
  }
  return out;
}

mx::array rms_norm(const mx::array& x, const mx::array& weight, float eps) {
  auto dtype = x.dtype();
  mx::array y = mx::astype(x, mx::float32);
  mx::array mean = mx::mean(mx::square(y), -1, /*keepdims=*/true);
  y = y * mx::rsqrt(mean + eps);
  y = y * mx::astype(weight, mx::float32);
  y = mx::reshape(y, x.shape());
  return mx::astype(y, dtype);
}

mx::array hc_silu(const mx::array& x) {
  static auto fn = mx::compile(
      [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        return {in[0] * mx::sigmoid(in[0])};
      },
      /*shapeless=*/true);
  return fn({x})[0];
}

mx::array swiglu(const mx::array& gate, const mx::array& up) {
  return up * hc_silu(gate);
}

mx::array relu2(const mx::array& x) {
  return mx::square(mx::maximum(x, mx::astype(mx::array(0.0f), x.dtype())));
}

RouterOutput router(const mx::array& logits, int top_k) {
  const int ndim = static_cast<int>(logits.shape().size());
  const int last = ndim - 1;
  mx::array gates = mx::softmax(logits, last, /*precise=*/true);
  mx::array inds_all = mx::argpartition(gates, /*kth=*/-top_k, last);

  mx::Shape start(ndim, 0), stop(ndim), strides(ndim, 1);
  for (int d = 0; d < ndim; ++d) {
    stop[d] = inds_all.shape(d);
  }
  start[last] = inds_all.shape(last) - top_k;

  mx::array inds = mx::slice(inds_all, start, stop, strides);
  mx::array scores = mx::take_along_axis(gates, inds, last);
  mx::array topk_mass = mx::sum(scores, last, /*keepdims=*/true);
  scores = scores / topk_mass;
  return RouterOutput{inds, scores};
}

mx::array q4_projection(const mx::array& x,
                        const QPacked& proj,
                        const mx::array& route,
                        bool sorted_indices) {
  mx::array rhs = mx::astype(route, mx::int32);
  return mx::gather_qmm(
      x, proj.w, proj.scales, proj.biases,
      /*lhs_indices=*/std::nullopt,
      /*rhs_indices=*/rhs,
      /*transpose=*/true,
      /*group_size=*/proj.group_size,
      /*bits=*/proj.bits,
      /*mode=*/"affine",
      /*global_scale=*/std::nullopt,
      /*sorted_indices=*/sorted_indices);
}

namespace {

mx::array weighted_combine(const mx::array& expert_out, const mx::array& scores) {
  mx::array weighted = expert_out * mx::expand_dims(scores, -1);
  return mx::sum(
      weighted,
      /*axis=*/static_cast<int>(expert_out.shape().size()) - 2,
      /*keepdims=*/false);
}

}  // namespace

mx::array moe_block_relu2(const mx::array& x,
                          const mx::array& route,
                          const mx::array& scores,
                          const QPacked& up,
                          const QPacked& down) {
  mx::array x4 = mx::expand_dims(x, std::vector<int>{-2, -3});
  mx::array u = q4_projection(x4, up, route, /*sorted_indices=*/false);
  mx::array a = relu2(u);
  mx::array d = q4_projection(a, down, route, /*sorted_indices=*/false);
  d = mx::squeeze(d, -2);
  return weighted_combine(d, scores);
}

mx::array moe_block_relu2_sorted(const mx::array& x,
                                 const mx::array& route,
                                 const mx::array& scores,
                                 const QPacked& up,
                                 const QPacked& down) {
  const int T = static_cast<int>(x.shape(0));
  const int H = static_cast<int>(x.shape(1));
  const int M = static_cast<int>(route.shape(1));
  mx::array xf = mx::reshape(
      mx::expand_dims(x, std::vector<int>{-2, -3}), mx::Shape{T, 1, H});

  mx::array flat = mx::reshape(route, mx::Shape{-1});
  mx::array order = mx::argsort(flat);
  mx::array inv = mx::argsort(order);
  mx::array row_src = mx::astype(mx::divide(order, mx::array(M)), mx::int32);
  mx::array xg = mx::take(xf, row_src, 0);
  mx::array idx_sorted = mx::take(flat, order, 0);

  mx::array u = q4_projection(xg, up, idx_sorted, /*sorted_indices=*/true);
  mx::array a = relu2(u);
  mx::array d = q4_projection(a, down, idx_sorted, /*sorted_indices=*/true);
  mx::array ds = mx::take(d, inv, 0);
  ds = mx::reshape(ds, mx::Shape{T, M, 1, H});
  ds = mx::squeeze(ds, 2);
  return weighted_combine(ds, scores);
}

mx::array shared_expert_relu2(const mx::array& x,
                              const Linear& up_proj,
                              const Linear& down_proj) {
  return linear(relu2(linear(x, up_proj)), down_proj);
}

}  // namespace veystrix_render
