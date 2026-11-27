#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define VR_API __attribute__((visibility("default")))
#else
#define VR_API
#endif

typedef struct vr_engine vr_engine_t;

typedef struct vr_engine_config {
  const char* model_dir;
  uint64_t pool_bytes;
  int32_t io_threads;        // Clamped to [1, 4].
  int32_t nocache;           // 1 = F_NOCACHE on pool fills, 0 = cached.
  int32_t live_preview;      // 1 = reserve ~0.65 GiB headroom for l24sq_vit.
  int32_t visual_start_id;   // Token ID of <|img_start|>.
  int32_t visual_row_id;     // Token ID of <|vis_row|>.
  int32_t visual_end_id;     // Token ID of <|img_end|>.
  int32_t visual_vocab_start;
  int32_t visual_vocab_count; // 196560
} vr_engine_config_t;

typedef struct vr_gen_params {
  int32_t max_tokens;
  float temperature;
  float top_p;
  uint64_t seed;
  int32_t slice_lm_head_on_visual; // 1 = slice lm_head after <|img_start|>.
} vr_gen_params_t;

typedef struct vr_pool_stats {
  uint64_t hits;
  uint64_t misses;
  uint64_t coalesced_reads;
  uint64_t physical_reads;
  uint64_t physical_bytes_read;
  uint64_t evictions;
  uint64_t resident_bytes;
  int32_t resident_slots;
  int32_t total_slots;
} vr_pool_stats_t;

// Callback invoked for each generated token ID. Return 0 to continue, non-zero to cancel.
typedef int (*vr_token_cb)(int32_t token_id, void* user_data);

VR_API vr_engine_t* vr_engine_open(const vr_engine_config_t* cfg, char* err_buf, size_t err_cap);
VR_API void vr_engine_close(vr_engine_t* engine);

VR_API int vr_engine_generate(
    vr_engine_t* engine,
    const int32_t* prompt_tokens,
    int32_t num_prompt_tokens,
    const vr_gen_params_t* params,
    vr_token_cb on_token,
    void* user_data,
    char* err_buf,
    size_t err_cap);

// Release S3-FIFO expert pool memory after <|img_end|> before loading l24sq_vit.
VR_API void vr_engine_trim_pool(vr_engine_t* engine);

VR_API void vr_engine_get_stats(const vr_engine_t* engine, vr_pool_stats_t* out_stats);

#ifdef __cplusplus
}
#endif
