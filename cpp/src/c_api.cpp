#include "veystrix_render_c.h"
#include "nemotron_h_engine.hpp"

#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>

struct vr_engine {
  std::unique_ptr<veystrix_render::NemotronHEngine> impl;
};

namespace {

void write_err(char* err_buf, size_t err_cap, const char* msg) {
  if (err_buf == nullptr || err_cap == 0) return;
  std::snprintf(err_buf, err_cap, "%s", msg ? msg : "unknown error");
}

}  // namespace

extern "C" {

VR_API vr_engine_t* vr_engine_open(const vr_engine_config_t* cfg,
                                   char* err_buf,
                                   size_t err_cap) {
  if (cfg == nullptr) {
    write_err(err_buf, err_cap, "cfg is null");
    return nullptr;
  }
  try {
    auto* eng = new vr_engine();
    eng->impl = std::make_unique<veystrix_render::NemotronHEngine>(*cfg);
    return eng;
  } catch (const std::exception& ex) {
    write_err(err_buf, err_cap, ex.what());
    return nullptr;
  }
}

VR_API void vr_engine_close(vr_engine_t* engine) {
  delete engine;
}

VR_API int vr_engine_generate(vr_engine_t* engine,
                              const int32_t* prompt_tokens,
                              int32_t num_prompt_tokens,
                              const vr_gen_params_t* params,
                              vr_token_cb on_token,
                              void* user_data,
                              char* err_buf,
                              size_t err_cap) {
  if (engine == nullptr || params == nullptr) {
    write_err(err_buf, err_cap, "engine or params is null");
    return -1;
  }
  try {
    return engine->impl->generate(
        prompt_tokens, num_prompt_tokens, *params, on_token, user_data);
  } catch (const std::exception& ex) {
    write_err(err_buf, err_cap, ex.what());
    return -1;
  }
}

VR_API void vr_engine_trim_pool(vr_engine_t* engine) {
  if (engine && engine->impl) {
    engine->impl->trim_pool();
  }
}

VR_API void vr_engine_get_stats(const vr_engine_t* engine,
                                vr_pool_stats_t* out_stats) {
  if (out_stats == nullptr) return;
  if (engine == nullptr || !engine->impl) {
    std::memset(out_stats, 0, sizeof(*out_stats));
    return;
  }
  *out_stats = engine->impl->pool_stats();
}

}  // extern "C"
