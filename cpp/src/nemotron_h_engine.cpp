#include "nemotron_h_engine.hpp"

#include "safetensors_reader.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace mx = mlx::core;

namespace veystrix_render {

namespace {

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

class ShardRegistry {
 public:
  explicit ShardRegistry(const fs::path& dir) {
    std::vector<fs::path> paths;
    for (const auto& entry : fs::directory_iterator(dir)) {
      if (entry.path().extension() == ".safetensors" &&
          entry.path().filename() != "decoder.safetensors") {
        paths.push_back(entry.path());
      }
    }
    std::sort(paths.begin(), paths.end());
    for (const auto& p : paths) {
      auto shard = std::make_unique<SafetensorsShard>(p.string());
      for (const auto& k : shard->keys()) {
        key_to_shard_[k] = shard.get();
      }
      shards_.push_back(std::move(shard));
    }
  }

  bool has(const std::string& key) const {
    return key_to_shard_.find(key) != key_to_shard_.end();
  }

  mx::array load(const std::string& key) const {
    auto it = key_to_shard_.find(key);
    if (it == key_to_shard_.end()) {
      throw std::runtime_error("Missing required tensor: " + key);
    }
    mx::array arr = it->second->load_tensor(key);
    if (arr.dtype() == mx::uint16) {
      arr = mx::view(arr, mx::bfloat16);
    }
    return arr;
  }

  Linear load_linear(const std::string& prefix, int default_gs, int default_bits) const {
    if (has(prefix + ".weight.packed")) {
      return Linear::quantized(
          load(prefix + ".weight.packed"),
          load(prefix + ".weight.scales"),
          load(prefix + ".weight.biases"),
          default_gs,
          default_bits);
    }
    if (has(prefix + ".weight")) {
      return Linear(load(prefix + ".weight"));
    }
    throw std::runtime_error("Missing linear weight for prefix: " + prefix);
  }

  bool empty() const { return shards_.empty(); }

 private:
  std::vector<std::unique_ptr<SafetensorsShard>> shards_;
  std::unordered_map<std::string, const SafetensorsShard*> key_to_shard_;
};

mx::array copy_from_buf(const uint8_t* src, const mx::Shape& shape, mx::Dtype dtype) {
  mx::array arr = mx::zeros(shape, dtype);
  mx::eval(arr);
  std::memcpy(arr.data<void>(), src, arr.nbytes());
  return arr;
}

}  // namespace

struct NemotronHEngine::Impl {
  vr_engine_config_t cfg;
  NemotronHModelSpec spec;
  std::unique_ptr<S3FifoPool> pool;

  mx::array embed_tokens = mx::zeros({1, 1}, mx::bfloat16);
  mx::array final_norm = mx::zeros({1}, mx::bfloat16);
  mx::array lm_head_full = mx::zeros({1, 1}, mx::bfloat16);
  mx::array lm_head_visual = mx::zeros({1, 1}, mx::bfloat16);
  std::vector<int32_t> visual_row_map;
  std::vector<HybridLayer> layers;
  bool weights_loaded = false;

  explicit Impl(const vr_engine_config_t& c) : cfg(c) {
    if (cfg.model_dir == nullptr || !fs::exists(cfg.model_dir)) {
      throw std::runtime_error("model_dir does not exist");
    }

    constexpr uint64_t kLivePreviewReserveBytes = 700ULL * 1024ULL * 1024ULL;
    uint64_t effective_pool_bytes = cfg.pool_bytes > 0
                                        ? cfg.pool_bytes
                                        : (4ULL * 1024ULL * 1024ULL * 1024ULL);
    if (cfg.live_preview && effective_pool_bytes > kLivePreviewReserveBytes + (512ULL << 20)) {
      effective_pool_bytes -= kLivePreviewReserveBytes;
    }

    int num_slots = static_cast<int>(
        std::max<uint64_t>(64, effective_pool_bytes / kNemotronExpertRecordBytes));

    std::string model_dir_str(cfg.model_dir);
    pool = std::make_unique<S3FifoPool>(
        num_slots,
        kNemotronExpertRecordBytes,
        [model_dir_str](int layer, int expert) -> S3FifoPool::Record {
          std::string shard = (fs::path(model_dir_str) /
                               ("experts_layer_" + std::to_string(layer) + ".bin"))
                                  .string();
          return S3FifoPool::Record{
              shard,
              static_cast<int64_t>(expert) * kNemotronExpertRecordBytes,
              kNemotronExpertRecordBytes,
          };
        },
        cfg.nocache != 0);

    const int vis_count = cfg.visual_vocab_count > 0 ? cfg.visual_vocab_count : 196560;
    const int vis_start = cfg.visual_vocab_start > 0 ? cfg.visual_vocab_start : 131075;
    visual_row_map.reserve(static_cast<size_t>(vis_count + 2));
    for (int i = 0; i < vis_count; ++i) {
      visual_row_map.push_back(vis_start + i);
    }
    if (cfg.visual_row_id >= 0) visual_row_map.push_back(cfg.visual_row_id);
    if (cfg.visual_end_id >= 0) visual_row_map.push_back(cfg.visual_end_id);

    ShardRegistry reg{fs::path(cfg.model_dir)};
    if (!reg.empty() &&
        (reg.has("backbone.embeddings.weight") || reg.has("model.embed_tokens.weight"))) {
      load_from_registry(reg);
    }
  }

  void load_from_registry(const ShardRegistry& reg) {
    const std::string root = reg.has("backbone.embeddings.weight") ? "backbone" : "model";
    embed_tokens = reg.has(root + ".embeddings.weight")
                       ? reg.load(root + ".embeddings.weight")
                       : reg.load(root + ".embed_tokens.weight");
    final_norm = reg.has(root + ".norm_f.weight")
                     ? reg.load(root + ".norm_f.weight")
                     : reg.load(root + ".norm.weight");
    lm_head_full = reg.has("lm_head.weight") ? reg.load("lm_head.weight") : embed_tokens;

    const int vis_count = cfg.visual_vocab_count > 0 ? cfg.visual_vocab_count : 196560;
    const int vis_start = cfg.visual_vocab_start > 0 ? cfg.visual_vocab_start : 131075;
    if (vis_start + vis_count <= lm_head_full.shape(0)) {
      std::vector<mx::array> parts;
      parts.push_back(mx::slice(
          lm_head_full,
          mx::Shape{vis_start, 0},
          mx::Shape{vis_start + vis_count, lm_head_full.shape(1)}));
      if (cfg.visual_row_id >= 0 && cfg.visual_row_id < lm_head_full.shape(0)) {
        parts.push_back(mx::slice(
            lm_head_full,
            mx::Shape{cfg.visual_row_id, 0},
            mx::Shape{cfg.visual_row_id + 1, lm_head_full.shape(1)}));
      }
      if (cfg.visual_end_id >= 0 && cfg.visual_end_id < lm_head_full.shape(0)) {
        parts.push_back(mx::slice(
            lm_head_full,
            mx::Shape{cfg.visual_end_id, 0},
            mx::Shape{cfg.visual_end_id + 1, lm_head_full.shape(1)}));
      }
      lm_head_visual = mx::concatenate(parts, 0);
      mx::eval(lm_head_visual);
    } else {
      lm_head_visual = lm_head_full;
    }

    const int n_layers = static_cast<int>(std::strlen(kNemotronHPattern));
    layers.clear();
    layers.reserve(static_cast<size_t>(n_layers));

    for (int i = 0; i < n_layers; ++i) {
      const char kind = kNemotronHPattern[i];
      const std::string p = root + ".layers." + std::to_string(i);
      HybridLayer layer;
      layer.index = i;
      layer.kind = kind;
      layer.input_norm = reg.load(p + ".norm.weight");

      if (kind == 'M') {
        mx::array conv_b = reg.has(p + ".mixer.conv1d.bias")
                               ? reg.load(p + ".mixer.conv1d.bias")
                               : mx::array{};
        layer.mamba.emplace(
            reg.load_linear(p + ".mixer.in_proj", 64, 8),
            reg.load(p + ".mixer.conv1d.weight"),
            std::move(conv_b),
            mx::astype(reg.load(p + ".mixer.A_log"), mx::float32),
            mx::astype(reg.load(p + ".mixer.dt_bias"), mx::float32),
            mx::astype(reg.load(p + ".mixer.D"), mx::float32),
            reg.load(p + ".mixer.norm.weight"),
            reg.load_linear(p + ".mixer.out_proj", 64, 8));
      } else if (kind == '*') {
        NemoAttentionWeights aw;
        aw.q_proj = reg.load_linear(p + ".mixer.q_proj", 64, 8);
        aw.k_proj = reg.load_linear(p + ".mixer.k_proj", 64, 8);
        aw.v_proj = reg.load_linear(p + ".mixer.v_proj", 64, 8);
        aw.o_proj = reg.load_linear(p + ".mixer.o_proj", 64, 8);
        layer.attn = std::move(aw);
      } else if (kind == 'E') {
        MoeLayerWeights mw;
        mw.gate = reg.load_linear(p + ".mixer.gate", 64, 8);
        if (reg.has(p + ".mixer.gate.e_score_correction_bias")) {
          mw.e_score_correction_bias =
              reg.load(p + ".mixer.gate.e_score_correction_bias");
        }
        mw.shared_up = reg.load_linear(p + ".mixer.shared_experts.up_proj", 64, 8);
        mw.shared_down = reg.load_linear(p + ".mixer.shared_experts.down_proj", 64, 8);

        fs::path bin_path = fs::path(cfg.model_dir) / ("experts_layer_" + std::to_string(i) + ".bin");
        if (fs::exists(bin_path)) {
          mw.streamed = true;
        } else if (reg.has(p + ".mixer.experts.up_proj.weight.packed")) {
          mw.resident_up.emplace(
              reg.load(p + ".mixer.experts.up_proj.weight.packed"),
              reg.load(p + ".mixer.experts.up_proj.weight.scales"),
              reg.load(p + ".mixer.experts.up_proj.weight.biases"),
              spec.routed_group_size,
              spec.routed_bits);
          mw.resident_down.emplace(
              reg.load(p + ".mixer.experts.down_proj.weight.packed"),
              reg.load(p + ".mixer.experts.down_proj.weight.scales"),
              reg.load(p + ".mixer.experts.down_proj.weight.biases"),
              spec.routed_group_size,
              spec.routed_bits);
        } else {
          throw std::runtime_error("Missing routed experts for layer " + std::to_string(i));
        }
        layer.moe = std::move(mw);
      }
      layers.push_back(std::move(layer));
    }

    weights_loaded = true;
  }

  mx::array run_streamed_moe(const HybridLayer& layer,
                             const mx::array& flat,
                             const mx::array& route,
                             const mx::array& scores) {
    mx::eval(route, scores);
    const int T = route.shape(0);
    const int K = route.shape(1);
    const int32_t* r_ptr = route.data<int32_t>();

    // Deduplicate active experts for this layer and remap route indices to 0..U-1.
    std::vector<int32_t> unique_experts;
    std::unordered_map<int32_t, int32_t> local_id;
    std::vector<int32_t> remapped(static_cast<size_t>(T * K));
    for (int i = 0; i < T * K; ++i) {
      int32_t e = r_ptr[i];
      auto it = local_id.find(e);
      if (it == local_id.end()) {
        int32_t idx = static_cast<int32_t>(unique_experts.size());
        unique_experts.push_back(e);
        local_id.emplace(e, idx);
        remapped[static_cast<size_t>(i)] = idx;
      } else {
        remapped[static_cast<size_t>(i)] = it->second;
      }
    }

    const int H = spec.hidden_size;
    const int I = spec.moe_intermediate_size;
    const int up_w_cols = H * spec.routed_bits / 32;
    const int up_s_cols = H / spec.routed_group_size;
    const int dn_w_cols = I * spec.routed_bits / 32;
    const int dn_s_cols = I / spec.routed_group_size;

    const size_t up_w_bytes = static_cast<size_t>(I) * up_w_cols * 4;
    const size_t up_s_bytes = static_cast<size_t>(I) * up_s_cols * 2;
    const size_t dn_w_bytes = static_cast<size_t>(H) * dn_w_cols * 4;
    const size_t dn_s_bytes = static_cast<size_t>(H) * dn_s_cols * 2;

    std::vector<mx::array> up_w_list, up_s_list, up_b_list;
    std::vector<mx::array> dn_w_list, dn_s_list, dn_b_list;
    up_w_list.reserve(unique_experts.size());

    for (int32_t exp_id : unique_experts) {
      int slot = pool->acquire(layer.index, exp_id);
      const uint8_t* p = pool->slot_data(slot);
      up_w_list.push_back(copy_from_buf(p, {I, up_w_cols}, mx::uint32));
      p += up_w_bytes;
      up_s_list.push_back(copy_from_buf(p, {I, up_s_cols}, mx::float16));
      p += up_s_bytes;
      up_b_list.push_back(copy_from_buf(p, {I, up_s_cols}, mx::float16));
      p += up_s_bytes;
      dn_w_list.push_back(copy_from_buf(p, {H, dn_w_cols}, mx::uint32));
      p += dn_w_bytes;
      dn_s_list.push_back(copy_from_buf(p, {H, dn_s_cols}, mx::float16));
      p += dn_s_bytes;
      dn_b_list.push_back(copy_from_buf(p, {H, dn_s_cols}, mx::float16));
    }

    QPacked up_k(mx::stack(up_w_list, 0), mx::stack(up_s_list, 0), mx::stack(up_b_list, 0),
                 spec.routed_group_size, spec.routed_bits);
    QPacked dn_k(mx::stack(dn_w_list, 0), mx::stack(dn_s_list, 0), mx::stack(dn_b_list, 0),
                 spec.routed_group_size, spec.routed_bits);
    mx::array local_route(remapped.data(), mx::Shape{T, K}, mx::int32);

    return (T * K >= 64)
               ? moe_block_relu2_sorted(flat, local_route, scores, up_k, dn_k)
               : moe_block_relu2(flat, local_route, scores, up_k, dn_k);
  }

  mx::array forward_step(const mx::array& token_ids,
                         std::vector<MambaCacheState>& mamba_caches,
                         std::vector<NemoInt8Cache>& attn_caches) {
    mx::array h = mx::take(embed_tokens, token_ids, 0);
    MambaConfig mcfg;
    mcfg.hidden_size = spec.hidden_size;
    mcfg.num_heads = spec.mamba_num_heads;
    mcfg.head_dim = spec.mamba_head_dim;
    mcfg.ssm_state_size = spec.ssm_state_size;
    mcfg.conv_kernel = spec.conv_kernel;
    mcfg.n_groups = spec.n_groups;
    mcfg.intermediate_size = spec.mamba_num_heads * spec.mamba_head_dim;
    mcfg.conv_dim = mcfg.intermediate_size + 2 * spec.n_groups * spec.ssm_state_size;
    mcfg.eps = spec.rms_norm_eps;

    NemoAttentionConfig acfg;
    acfg.hidden_size = spec.hidden_size;
    acfg.num_heads = spec.num_attention_heads;
    acfg.num_key_value_heads = spec.num_kv_heads;
    acfg.head_dim = spec.head_dim;
    acfg.scale = 1.0f / std::sqrt(static_cast<float>(spec.head_dim));
    acfg.rope_theta = spec.rope_theta;

    size_t m_idx = 0;
    size_t a_idx = 0;
    for (const auto& layer : layers) {
      mx::array normed = rms_norm(h, layer.input_norm, spec.rms_norm_eps);
      mx::array residual = h;
      mx::array out = normed;

      if (layer.kind == 'M' && layer.mamba) {
        MambaLayerOutput m_out =
            mamba_layer_forward(normed, *layer.mamba, mamba_caches[m_idx], mcfg);
        mamba_caches[m_idx].conv_state = std::move(m_out.conv_state);
        mamba_caches[m_idx].ssm_state = std::move(m_out.ssm_state);
        out = std::move(m_out.output);
        ++m_idx;
      } else if (layer.kind == '*' && layer.attn) {
        out = nemo_attention_int8_forward(normed, *layer.attn, acfg, attn_caches[a_idx]);
        ++a_idx;
      } else if (layer.kind == 'E' && layer.moe) {
        const int B = normed.shape(0);
        const int S = normed.shape(1);
        mx::array flat = mx::reshape(normed, mx::Shape{B * S, spec.hidden_size});
        mx::array gate_logits = linear(flat, layer.moe->gate);
        if (layer.moe->e_score_correction_bias) {
          gate_logits = gate_logits + *layer.moe->e_score_correction_bias;
        }
        RouterOutput r = router(gate_logits, spec.top_k);
        mx::array scaled_scores = r.scores * spec.routed_scaling_factor;

        mx::array routed =
            layer.moe->streamed
                ? run_streamed_moe(layer, flat, r.indices, scaled_scores)
                : ((B * S * spec.top_k >= 64)
                       ? moe_block_relu2_sorted(
                             flat, r.indices, scaled_scores,
                             *layer.moe->resident_up, *layer.moe->resident_down)
                       : moe_block_relu2(
                             flat, r.indices, scaled_scores,
                             *layer.moe->resident_up, *layer.moe->resident_down));
        mx::array shared = shared_expert_relu2(
            flat, layer.moe->shared_up, layer.moe->shared_down);
        out = mx::reshape(routed + shared, mx::Shape{B, S, spec.hidden_size});
      }
      h = residual + out;
    }

    return rms_norm(h, final_norm, spec.rms_norm_eps);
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
  if (!impl_->weights_loaded) {
    throw std::runtime_error(
        "Converted Nemotron-H shard weights not loaded in model_dir; "
        "run `veystrix-render convert --stream` first.");
  }

  std::mt19937_64 rng(params.seed);
  bool visual_mode = false;
  for (int32_t i = 0; i < num_prompt_tokens; ++i) {
    if (prompt_tokens[i] == impl_->cfg.visual_start_id) {
      visual_mode = true;
      break;
    }
  }

  const int conv_dim = impl_->spec.mamba_num_heads * impl_->spec.mamba_head_dim +
                       2 * impl_->spec.n_groups * impl_->spec.ssm_state_size;
  std::vector<MambaCacheState> mamba_caches;
  std::vector<NemoInt8Cache> attn_caches;
  for (const auto& layer : impl_->layers) {
    if (layer.kind == 'M') {
      mamba_caches.emplace_back(
          mx::zeros({1, impl_->spec.conv_kernel - 1, conv_dim}, mx::bfloat16),
          mx::zeros({1, impl_->spec.mamba_num_heads,
                     impl_->spec.mamba_head_dim, impl_->spec.ssm_state_size},
                    mx::float32));
    } else if (layer.kind == '*') {
      attn_caches.emplace_back();
    }
  }

  std::vector<int32_t> p_vec(prompt_tokens, prompt_tokens + num_prompt_tokens);
  mx::array p_arr(p_vec.data(), mx::Shape{1, num_prompt_tokens}, mx::int32);
  mx::array hidden = impl_->forward_step(p_arr, mamba_caches, attn_caches);
  hidden = mx::slice(
      hidden,
      mx::Shape{0, num_prompt_tokens - 1, 0},
      mx::Shape{1, num_prompt_tokens, impl_->spec.hidden_size});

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
      return 1;
    }
    if (tok == impl_->cfg.visual_end_id) {
      break;
    }

    mx::array next_tok = mx::array(&tok, mx::Shape{1, 1}, mx::int32);
    hidden = impl_->forward_step(next_tok, mamba_caches, attn_caches);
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
