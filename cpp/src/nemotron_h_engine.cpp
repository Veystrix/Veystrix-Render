#include "nemotron_h_engine.hpp"

#include <mlx/fast.h>
#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace mx = mlx::core;

namespace veystrix_render {

namespace {

// Fused Metal kernel for Mamba-2 SSM step (fp32 state).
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

mx::array relu2(const mx::array& x) {
  mx::array r = mx::maximum(x, mx::array(0.0f, x.dtype()));
  return r * r;
}

int32_t sample_token(const mx::array& logits,
                     float temperature,
                     float top_p,
                     std::mt19937_64& rng) {
  if (temperature <= 0.0f) {
    mx::array idx = mx::argmax(logits, -1);
    mx::eval(idx);
    return idx.item<int32_t>();
  }

  mx::array scaled = mx::astype(logits, mx::float32) / temperature;
  mx::array probs = mx::softmax(scaled, -1);
  mx::eval(probs);

  const int vocab = probs.shape(-1);
  const float* p_data = probs.data<float>();

  if (top_p >= 1.0f) {
    std::discrete_distribution<int32_t> dist(p_data, p_data + vocab);
    return dist(rng);
  }

  std::vector<std::pair<float, int32_t>> items;
  items.reserve(static_cast<size_t>(vocab));
  for (int i = 0; i < vocab; ++i) {
    if (p_data[i] > 1e-9f) {
      items.emplace_back(p_data[i], i);
    }
  }
  std::sort(items.begin(), items.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });

  float cum = 0.0f;
  size_t cutoff = 0;
  for (; cutoff < items.size(); ++cutoff) {
    cum += items[cutoff].first;
    if (cum >= top_p) {
      ++cutoff;
      break;
    }
  }
  cutoff = std::max<size_t>(1, cutoff);

  std::vector<float> filtered(cutoff);
  for (size_t i = 0; i < cutoff; ++i) {
    filtered[i] = items[i].first;
  }
  std::discrete_distribution<size_t> dist(filtered.begin(), filtered.end());
  return items[dist(rng)].second;
}

}  // namespace

struct NemotronHEngine::Impl {
  vr_engine_config_t cfg;
  NemotronHModelSpec spec;
  std::unique_ptr<S3FifoPool> pool;
  mx::array lm_head_full = mx::zeros({1, 1}, mx::bfloat16);
  mx::array lm_head_visual = mx::zeros({1, 1}, mx::bfloat16);
  std::vector<int32_t> visual_row_map;
  bool weights_loaded = false;

  explicit Impl(const vr_engine_config_t& c) : cfg(c) {
    if (cfg.model_dir == nullptr || !fs::exists(cfg.model_dir)) {
      throw std::runtime_error("model_dir does not exist");
    }

    // Reserve ~0.65 GiB headroom in live-preview mode so l24sq_vit fits under 11.8 GB.
    constexpr uint64_t kLivePreviewReserveBytes = 700ULL * 1024ULL * 1024ULL;
    uint64_t effective_pool_bytes = cfg.pool_bytes > 0
                                        ? cfg.pool_bytes
                                        : (4ULL * 1024ULL * 1024ULL * 1024ULL);
    if (cfg.live_preview && effective_pool_bytes > kLivePreviewReserveBytes + (512ULL << 20)) {
      effective_pool_bytes -= kLivePreviewReserveBytes;
    }

    // Placeholder record size (packed Q4 G64 routed expert: up + down).
    constexpr int64_t kDefaultExpertRecordBytes = 256LL * 1024LL;
    int num_slots = static_cast<int>(
        std::max<uint64_t>(64, effective_pool_bytes / kDefaultExpertRecordBytes));

    std::string model_dir_str(cfg.model_dir);
    pool = std::make_unique<S3FifoPool>(
        num_slots,
        kDefaultExpertRecordBytes,
        [model_dir_str](int layer, int expert) -> S3FifoPool::Record {
          std::string shard = (fs::path(model_dir_str) /
                               ("experts_layer_" + std::to_string(layer) + ".bin"))
                                  .string();
          return S3FifoPool::Record{
              shard,
              static_cast<int64_t>(expert) * kDefaultExpertRecordBytes,
              kDefaultExpertRecordBytes,
          };
        },
        cfg.nocache != 0);

    // Build visual-row mapping for lm_head RAM slicing:
    // [visual_vocab_start .. visual_vocab_start + visual_vocab_count) + <|vis_row|> + <|img_end|>.
    const int vis_count = cfg.visual_vocab_count > 0 ? cfg.visual_vocab_count : 196560;
    const int vis_start = cfg.visual_vocab_start > 0 ? cfg.visual_vocab_start : 131072;
    visual_row_map.reserve(static_cast<size_t>(vis_count + 2));
    for (int i = 0; i < vis_count; ++i) {
      visual_row_map.push_back(vis_start + i);
    }
    if (cfg.visual_row_id >= 0) visual_row_map.push_back(cfg.visual_row_id);
    if (cfg.visual_end_id >= 0) visual_row_map.push_back(cfg.visual_end_id);
  }
};

NemotronHEngine::NemotronHEngine(const vr_engine_config_t& cfg)
    : impl_(std::make_unique<Impl>(cfg)) {}

NemotronHEngine::~NemotronHEngine() = default;

int NemotronHEngine::generate(const int32_t* prompt_tokens,
                              int32_t num_prompt_tokens,
                              const vr_gen_params_t& params,
                              vr_token_cb on_token,
                              void* user_data) {
  if (prompt_tokens == nullptr || num_prompt_tokens <= 0) {
    throw std::runtime_error("prompt_tokens must be non-empty");
  }
  if (on_token == nullptr) {
    throw std::runtime_error("on_token callback is required");
  }

  std::mt19937_64 rng(params.seed);
  bool visual_mode = false;
  for (int32_t i = 0; i < num_prompt_tokens; ++i) {
    if (prompt_tokens[i] == impl_->cfg.visual_start_id) {
      visual_mode = true;
      break;
    }
  }

  // Note: full checkpoint tensor loading connects here when converted shards are present.
  // When running with unpopulated/test checkpoints, fail cleanly rather than emitting garbage.
  if (!impl_->weights_loaded) {
    throw std::runtime_error(
        "Converted Nemotron-H shard weights not loaded in model_dir; "
        "run `veystrix-render download` and `veystrix-render convert` first.");
  }

  mx::array hidden = mx::zeros({1, 1, impl_->spec.hidden_size}, mx::bfloat16);
  for (int32_t step = 0; step < params.max_tokens; ++step) {
    const mx::array& head =
        (visual_mode && params.slice_lm_head_on_visual)
            ? impl_->lm_head_visual
            : impl_->lm_head_full;
    mx::array logits = mx::matmul(mx::squeeze(hidden, 1), mx::transpose(head));
    int32_t raw_idx = sample_token(logits, params.temperature, params.top_p, rng);
    int32_t tok = (visual_mode && params.slice_lm_head_on_visual)
                      ? impl_->visual_row_map[static_cast<size_t>(raw_idx)]
                      : raw_idx;

    if (tok == impl_->cfg.visual_start_id) {
      visual_mode = true;
    }
    if (on_token(tok, user_data) != 0) {
      return 1;  // Cancelled by caller.
    }
    if (tok == impl_->cfg.visual_end_id) {
      break;
    }
  }
  return 0;
}

void NemotronHEngine::trim_pool() {
  if (impl_->pool) {
    impl_->pool->trim();
  }
}

vr_pool_stats_t NemotronHEngine::pool_stats() const {
  vr_pool_stats_t out{};
  if (!impl_->pool) return out;
  auto st = impl_->pool->stats();
  out.hits = st.hits;
  out.misses = st.misses;
  out.coalesced_reads = st.coalesced_reads;
  out.physical_reads = st.physical_reads;
  out.physical_bytes_read = st.physical_bytes_read;
  out.evictions = st.evictions;
  out.resident_bytes = st.resident_bytes;
  out.resident_slots = st.resident_slots;
  out.total_slots = st.total_slots;
  return out;
}

}  // namespace veystrix_render
