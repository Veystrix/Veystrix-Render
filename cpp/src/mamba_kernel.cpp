#include "mamba_kernel.hpp"

#include <mlx/fast.h>

#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace veystrix_render {

namespace {

const std::string kSSMKernelSource = R"MAMBA(
    auto n = thread_position_in_grid.z;
    auto h_idx = n % H;
    auto g_idx = n / G;
    constexpr int n_per_t = Ds / 32;

    auto x = X + n * Dh;
    out += n * Dh;
    auto i_state = state_in + n * Dh * Ds;
    auto o_state = state_out + n * Dh * Ds;

    auto C_ = C + g_idx * Ds;
    auto B_ = B + g_idx * Ds;

    auto ds_idx = thread_position_in_threadgroup.x;
    auto d_idx = thread_position_in_grid.y;

    auto dt_ = static_cast<float>(dt[n]);
    auto A = -fast::exp(static_cast<float>(A_log[h_idx]));
    auto dA = fast::exp(A * dt_);

    float acc = 0.0;
    auto x_ = static_cast<float>(x[d_idx]);

    for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * ds_idx + i;
        auto idx = d_idx * Ds + s_idx;
        auto dB_by_x = x_ * dt_ * static_cast<float>(B_[s_idx]);
        auto state = dA * i_state[idx] + dB_by_x;
        o_state[idx] = static_cast<U>(state);
        acc += state * C_[s_idx];
    }
    acc = simd_sum(acc);
    if (thread_index_in_simdgroup == 0) {
        out[d_idx] = static_cast<T>(acc + x_ * D[h_idx]);
    }
)MAMBA";

mx::array compute_dt(const mx::array& dt_raw,
                     const mx::array& dt_bias,
                     float tmin,
                     float tmax) {
  static auto fn = mx::compile(
      [](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        mx::array dt = mx::astype(in[0], mx::float32);
        dt = mx::logaddexp(dt + in[1], mx::array(0.0f));
        dt = mx::clip(dt, in[2], in[3]);
        return {dt};
      },
      /*shapeless=*/true);
  return fn({dt_raw, dt_bias, mx::array(tmin), mx::array(tmax)})[0];
}

SSMStepOutput mamba_ssm_step_ops(const mx::array& X,
                                 const mx::array& A_log,
                                 const mx::array& Bv,
                                 const mx::array& Cv,
                                 const mx::array& Dv,
                                 const mx::array& dt_raw,
                                 const mx::array& dt_bias,
                                 const mx::array& state,
                                 float tmin,
                                 float tmax) {
  const int B = X.shape(0);
  const int H = X.shape(2);
  const int Dh = X.shape(3);
  const int G = Bv.shape(2);
  const int Ds = Bv.shape(3);
  const int repeats = H / G;

  mx::array dt = compute_dt(dt_raw, dt_bias, tmin, tmax);
  mx::array A = -mx::exp(A_log);
  mx::array dA = mx::exp(mx::reshape(A, mx::Shape{1, 1, H}) * dt);

  auto expand_group = [&](const mx::array& v) {
    mx::array v4 = mx::reshape(v, mx::Shape{B, 1, G, 1, Ds});
    mx::array vb = mx::broadcast_to(v4, mx::Shape{B, 1, G, repeats, Ds});
    return mx::reshape(vb, mx::Shape{B, 1, H, Ds});
  };
  mx::array Bh = expand_group(Bv);
  mx::array Ch = expand_group(Cv);

  mx::array x5 = mx::reshape(X, mx::Shape{B, 1, H, Dh, 1});
  mx::array dt5 = mx::reshape(dt, mx::Shape{B, 1, H, 1, 1});
  mx::array dA5 = mx::reshape(dA, mx::Shape{B, 1, H, 1, 1});
  mx::array B5 = mx::reshape(Bh, mx::Shape{B, 1, H, 1, Ds});
  mx::array C5 = mx::reshape(Ch, mx::Shape{B, 1, H, 1, Ds});
  mx::array st5 = mx::reshape(state, mx::Shape{B, 1, H, Dh, Ds});

  mx::array new_state =
      dA5 * st5 + mx::astype(x5, mx::float32) * dt5 * mx::astype(B5, mx::float32);
  mx::array state_out = mx::reshape(new_state, mx::Shape(state.shape()));
  mx::array acc = mx::sum(new_state * mx::astype(C5, mx::float32), std::vector<int>{-1}, false);
  mx::array D3 = mx::reshape(Dv, mx::Shape{1, 1, H, 1});
  mx::array y = mx::astype(
      acc + mx::astype(X, mx::float32) * mx::astype(D3, mx::float32), X.dtype());
  return {y, state_out};
}

mx::array mamba_causal_conv_decode_silu(const mx::array& conv_input,
                                        const mx::array& raw_weight,
                                        const mx::array& bias) {
  mx::array w = mx::squeeze(raw_weight, 2);
  w = mx::transpose(w, {1, 0});
  w = mx::astype(w, mx::float32);

  mx::array in_f32 = mx::astype(conv_input, mx::float32);
  mx::array prod = in_f32 * mx::expand_dims(w, 0);
  mx::array summed = mx::sum(prod, 1);
  mx::array out = mx::expand_dims(mx::astype(summed, conv_input.dtype()), 1);
  if (bias.size()) {
    out = out + bias;
  }
  return hc_silu(out);
}

mx::array mamba_rms_norm_gated(const mx::array& y,
                               const mx::array& gate,
                               const mx::array& weight,
                               int n_groups,
                               float eps) {
  mx::array x = swiglu(gate, y);
  const int B = x.shape(0);
  const int S = x.shape(1);
  const int I = x.shape(2);
  const int group_size = I / n_groups;
  x = mx::reshape(x, mx::Shape{B, S, n_groups, group_size});
  x = mx::fast::rms_norm(x, std::nullopt, eps);
  x = mx::reshape(x, mx::Shape{B, S, I});
  return weight * x;
}

}  // namespace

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
    float time_step_max) {
  const int B_batch = hidden_states.shape(0);
  const int H = hidden_states.shape(2);
  const int Dh = hidden_states.shape(3);
  const int groups = B.shape(2);
  const int G = H / groups;
  const int Ds = state.shape(3);

  try {
    static auto kernel = mx::fast::metal_kernel(
        "ssm_kernel",
        {"X", "A_log", "B", "C", "D", "dt", "state_in"},
        {"out", "state_out"},
        kSSMKernelSource);

    mx::array dt = compute_dt(dt_raw, dt_bias, time_step_min, time_step_max);
    std::vector<mx::array> inputs{hidden_states, A_log, B, C, D, dt, state};
    std::vector<mx::Shape> out_shapes{
        mx::Shape{B_batch, 1, H, Dh},
        mx::Shape(state.shape()),
    };
    std::vector<mx::Dtype> out_dtypes{hidden_states.dtype(), state.dtype()};
    auto grid = std::make_tuple(32, Dh, H * B_batch);
    auto threadgroup = std::make_tuple(32, 8, 1);
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> tmpl = {
        {"T", hidden_states.dtype()},
        {"U", state.dtype()},
        {"Dh", Dh},
        {"Ds", Ds},
        {"H", H},
        {"G", G},
    };
    std::vector<mx::array> out = kernel(
        inputs, out_shapes, out_dtypes, grid, threadgroup, tmpl,
        std::nullopt, false, mx::StreamOrDevice{});
    return {out[0], out[1]};
  } catch (const std::exception&) {
    return mamba_ssm_step_ops(
        hidden_states, A_log, B, C, D, dt_raw, dt_bias, state,
        time_step_min, time_step_max);
  }
}

MambaLayerOutput mamba_layer_forward(const mx::array& x,
                                     const MambaWeights& w,
                                     const MambaCacheState& cache,
                                     const MambaConfig& cfg) {
  const int B = x.shape(0);
  const int S = x.shape(1);
  const int hidden = cfg.hidden_size;
  const int I = cfg.intermediate_size;
  const int conv_dim = cfg.conv_dim;
  const int H = cfg.num_heads;
  const int Dh = cfg.head_dim;
  const int G = cfg.n_groups;
  const int Ds = cfg.ssm_state_size;
  const int K = cfg.conv_kernel;

  mx::array conv_state = cache.conv_state;
  mx::array ssm_state = cache.ssm_state;
  std::vector<mx::array> steps;
  steps.reserve(S);

  for (int t = 0; t < S; ++t) {
    mx::array xt = mx::slice(x, mx::Shape{0, t, 0}, mx::Shape{B, t + 1, hidden});
    mx::array projected = linear(xt, w.in_proj);

    mx::array gate = mx::slice(projected, mx::Shape{0, 0, 0}, mx::Shape{B, 1, I});
    mx::array conv_input =
        mx::slice(projected, mx::Shape{0, 0, I}, mx::Shape{B, 1, I + conv_dim});
    mx::array dt_raw = mx::slice(
        projected, mx::Shape{0, 0, I + conv_dim}, mx::Shape{B, 1, I + conv_dim + H});

    mx::array cs = mx::astype(conv_state, conv_input.dtype());
    mx::array padded = mx::concatenate({cs, conv_input}, 1);
    const int n_keep = K - 1;
    const int T = padded.shape(1);
    conv_state = mx::contiguous(
        mx::slice(padded, mx::Shape{0, T - n_keep, 0},
                  mx::Shape{padded.shape(0), T, padded.shape(2)}));

    mx::array conv_out =
        mamba_causal_conv_decode_silu(padded, w.conv1d_weight, w.conv1d_bias);

    mx::array hidden_ssm = mx::slice(conv_out, mx::Shape{0, 0, 0}, mx::Shape{B, 1, I});
    mx::array Bv = mx::slice(conv_out, mx::Shape{0, 0, I}, mx::Shape{B, 1, I + G * Ds});
    mx::array Cv = mx::slice(
        conv_out, mx::Shape{0, 0, I + G * Ds}, mx::Shape{B, 1, I + 2 * G * Ds});

    hidden_ssm = mx::reshape(hidden_ssm, mx::Shape{B, 1, H, Dh});
    Bv = mx::reshape(Bv, mx::Shape{B, 1, G, Ds});
    Cv = mx::reshape(Cv, mx::Shape{B, 1, G, Ds});

    mx::array D_cast = mx::astype(w.D, xt.dtype());
    SSMStepOutput step = mamba_ssm_step_kernel(
        hidden_ssm, w.A_log, Bv, Cv, D_cast, dt_raw, w.dt_bias, ssm_state,
        cfg.time_step_min, cfg.time_step_max);
    ssm_state = step.state;

    mx::array y = mx::reshape(step.y, mx::Shape{B, 1, I});
    mx::array normed = mamba_rms_norm_gated(y, gate, w.norm_weight, G, cfg.eps);
    steps.push_back(linear(normed, w.out_proj));
  }

  mx::array output = steps.size() == 1 ? steps[0] : mx::concatenate(steps, 1);
  return {output, conv_state, ssm_state};
}

}  // namespace veystrix_render
