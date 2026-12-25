#ifndef ANE_DICTATE_FFI_H
#define ANE_DICTATE_FFI_H

#include "core/realtime_macros.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum dictate_status_c {
    DICTATE_OK = 0,
    DICTATE_BUSY = 1,
    DICTATE_STALE = 2,
    DICTATE_INVALID = 3,
    DICTATE_NOT_LOADED = 4,
    DICTATE_FAILED = 5,
} dictate_status_c;

typedef enum dictate_precision_c {
    DICTATE_PRECISION_Q4 = 0,
} dictate_precision_c;

typedef enum dictate_load_phase_c {
    DICTATE_LOAD_IDLE = 0,
    DICTATE_LOAD_CHECKING_CACHE = 1,
    DICTATE_LOAD_COMPILING_STAGE = 2,
    DICTATE_LOAD_LOADING_CPU_HEAD = 3,
    DICTATE_LOAD_READY = 4,
} dictate_load_phase_c;

typedef struct dictate_load_progress_c {
    uint32_t completed_stages;
    uint32_t total_stages;
    uint32_t warm_stages;
    dictate_load_phase_c phase;
    uint32_t stage_elapsed_ms;
} dictate_load_progress_c;

typedef struct dictate_load_info_c {
    char resolved_directory[1024];
    char precision_name[8];
    char model_family[16];
    double load_ms;
    double prepare_ms;
    bool has_shared_encoder;
    bool has_t32_bucket;
    bool has_t112_bucket;
    size_t stage_count;
    char load_mode[24];
    bool e5_warm;
    bool head_overlapped;
    bool t32_skipped_cold;
    double e5_hk_ms;
    double rdadvise_ms;
    double t112_ms;
#define DICTATE_MAX_LOAD_STAGES 12u

    double stage_ms[DICTATE_MAX_LOAD_STAGES];
    size_t stage_ms_count;
    double t32_ms;
    double cpu_head_ms;
    double overlap_ms;
    double avail_mb;
    double footprint_mb;
} dictate_load_info_c;

typedef struct dictate_plan_stats_c {
    bool available;
    size_t total_ops;
    size_t ane_ops;
    size_t cpu_ops;
    size_t gpu_ops;
    size_t ane_cores;
    double ane_percent;
    char error_message[512];
} dictate_plan_stats_c;

typedef struct dictate_poll_snapshot_c {
    char *committed_text;
    char *tentative_text;
    float *committed_confidences;
    size_t committed_confidence_count;
    float *tentative_confidences;
    size_t tentative_confidence_count;
    float rms_level;
    double last_encoder_ms;
    double last_decoder_ms;
    double recorded_audio_sec;
    bool is_finished;
    bool is_active_speech;
    bool did_run_inference;
    uint64_t segment_epoch;
    char phase_name[16];
    char error_message[512];
    uint64_t dropped_samples;
    uint64_t last_hotword_hits;
    uint64_t stream_hotword_hits;
    uint64_t stop_reconciled_words;
    uint64_t last_draft_offered;
    uint64_t last_draft_accepted;
    uint64_t stream_draft_offered;
    uint64_t stream_draft_accepted;
    uint64_t last_valid_frames;
    uint64_t last_bucket_frames;
    uint64_t stream_valid_frames;
    uint64_t stream_bucket_frames;
    uint64_t last_generated_tokens;
    uint64_t last_decoder_steps;
    uint64_t stream_generated_tokens;
    uint64_t stream_decoder_steps;
    uint64_t last_exact_window_hits;
    uint64_t stream_exact_window_hits;
    uint64_t stream_cross_kv_reuses;
    uint64_t stream_l0_prompt_reuses;
} dictate_poll_snapshot_c;

typedef struct dictate_batch_result_c {
    char *text;
    double frontend_ms;
    double encoder_ms;
    double decoder_ms;
    double total_ms;
    double audio_duration_sec;
    double rtf;
    size_t chunks;
    size_t hotword_hits;
    size_t valid_frames;
    size_t bucket_frames;
    size_t generated_tokens;
    size_t decoder_steps;
    size_t exact_window_hits;
    size_t cross_kv_reuses;
    size_t l0_prompt_reuses;
    size_t draft_offered;
    size_t draft_accepted;
} dictate_batch_result_c;

/* Audio constants & tick scheduling (pure, real-time safe). */
size_t dictate_sample_rate(void) DICTATE_NONBLOCKING;
float dictate_speech_gate_rms(void) DICTATE_NONBLOCKING;
size_t dictate_level_emit_interval_ms(void) DICTATE_NONBLOCKING;
size_t dictate_live_tick_samples(void) DICTATE_NONBLOCKING;
size_t dictate_window_cap_samples(void) DICTATE_NONBLOCKING;
size_t dictate_next_tick_sample(size_t scheduled, size_t total_samples) DICTATE_NONBLOCKING;

/* Real-time 80 Hz Butterworth high-pass filter with 20 ms linear fade-in (value POD, 0 heap). */
typedef struct dictate_hpf_c {
    double z1;
    double z2;
    size_t seen;
} dictate_hpf_c;

void dictate_hpf_reset(dictate_hpf_c *hpf) DICTATE_NONBLOCKING;
float dictate_hpf_process_block(dictate_hpf_c *hpf, float *samples, size_t count) DICTATE_NONBLOCKING;
/* Single-pass alignment-safe little-endian PCM16 -> normalized Float32 + 80 Hz Butterworth HPF + 20 ms fade-in + RMS. */
float dictate_hpf_process_pcm16le_block(dictate_hpf_c *hpf, const void *pcm16le, float *dst_samples,
                                        size_t sample_count) DICTATE_NONBLOCKING;

/* Wait-free causal coalescing poll gate for real-time audio taps (128 B cache-line separated).
 * Conserves exact sub-hop sample remainders across 48->16 kHz tap boundaries and separates the
 * causal ring-drain cut (`dictate_consume_pending_samples`) from post-inference rescheduling
 * (`dictate_poll_gate_poll_finished`). Exact conservation:
 *   - `total_arrived == pushed + dropped` (open and closed; never double-counts close-discarded samples)
 *   - `pushed == consumed + pending_samples + dictate_poll_gate_closed_discarded(gate)`
 * Note: individual telemetry counters are updated relaxed after the core.state CAS, so a concurrent snapshot
 * may observe slightly lagging pushed/dropped/scheduled_polls relative to pending_samples/is_in_flight. */
typedef struct dictate_poll_gate_telemetry_c {
    uint64_t pushed;
    uint64_t dropped;
    uint64_t consumed;
    uint64_t pending_samples;
    uint64_t scheduled_polls;
    uint64_t coalesced_hops;
    bool is_open;
    bool is_in_flight;
} dictate_poll_gate_telemetry_c;

typedef struct dictate_poll_gate_c dictate_poll_gate_c;
dictate_poll_gate_c *dictate_poll_gate_create(size_t hop_samples);
void dictate_poll_gate_destroy(dictate_poll_gate_c *gate);
bool dictate_poll_gate_is_open(const dictate_poll_gate_c *gate) DICTATE_NONBLOCKING;
bool dictate_poll_gate_audio_arrived(dictate_poll_gate_c *gate, size_t sample_count) DICTATE_NONBLOCKING;
size_t dictate_consume_pending_samples(dictate_poll_gate_c *gate,
                                       dictate_poll_gate_telemetry_c *out_telemetry) DICTATE_NONBLOCKING;
void dictate_poll_gate_telemetry(const dictate_poll_gate_c *gate,
                                 dictate_poll_gate_telemetry_c *out_telemetry) DICTATE_NONBLOCKING;
uint64_t dictate_poll_gate_closed_discarded(const dictate_poll_gate_c *gate) DICTATE_NONBLOCKING;
bool dictate_poll_gate_poll_finished(dictate_poll_gate_c *gate) DICTATE_NONBLOCKING;
void dictate_poll_gate_close(dictate_poll_gate_c *gate) DICTATE_NONBLOCKING;

/* Wait-free 64K-sample SPSC audio ring for external / SpeechFramework drains. */
typedef struct dictate_speech_ring_c dictate_speech_ring_c;
dictate_speech_ring_c *dictate_speech_ring_create(void);
void dictate_speech_ring_destroy(dictate_speech_ring_c *ring);
size_t dictate_speech_ring_push(dictate_speech_ring_c *ring, const float *samples, size_t count,
                                float rms) DICTATE_NONBLOCKING;
size_t dictate_speech_ring_drain(dictate_speech_ring_c *ring, float *dst, size_t max_samples,
                                 float *out_rms) DICTATE_NONBLOCKING;
size_t dictate_speech_ring_dropped(const dictate_speech_ring_c *ring) DICTATE_NONBLOCKING;
void dictate_speech_ring_reset(dictate_speech_ring_c *ring) DICTATE_NONBLOCKING;

/* Single-owner streaming + batch ASR engine behind opaque C99 handle.
 * Mutating lifecycle calls (load, unload, set_vocab, start_stream, poll_stream, stop_stream, abort_stream,
 * transcribe_wav, inspect_plan, trim_scratch) are serialized by the caller's single-owner queue/thread;
 * push_audio and push_for_stream are wait-free and safe from a real-time audio thread under a strict
 * single-producer-at-a-time (SPSC) contract (never invoked concurrently from multiple producer threads);
 * is_model_loaded, is_streaming, dropped_samples, and stream_dropped_samples are wait-free from any thread. */
typedef struct dictate_loaded_model_c dictate_loaded_model_c;
typedef struct dictate_engine_c dictate_engine_c;

/* Compiles/loads a CoreML ASR model off-queue without blocking an existing engine handle.
 * On failure returns NULL and populates `out_err_code` (if non-NULL) and `err_buf`. */
dictate_loaded_model_c *dictate_model_load(const char *directory, dictate_precision_c precision,
                                           bool allow_dual_buckets, dictate_load_info_c *out_info, char *err_buf,
                                           size_t err_cap, int *out_err_code);
void dictate_model_destroy(dictate_loaded_model_c *model);

/* Returns freed CoreML / heap pages from malloc magazines back to the OS (Jetsam relief). */
void dictate_release_freed_memory(void);

/* Pre-compiles and vaults CoreML ANE E5BundleCache stages one at a time without retaining MLModel handles,
 * slab buffers, vocabulary tables, or cpu_head.safetensors.
 * Fast no-op when the current binary UUID + OS build + model stage fingerprint is already warm.
 * On low-RAM (< 64 MiB) iOS app extensions, yields early after persisting 1 newly compiled cold stage by returning
 * DICTATE_PREWARM_STAGE_YIELDED so the host recycles the worker process between cold stages without exceeding
 * RunningBoard's 35 MiB per-process Jetsam ceiling. `*out_prewarm_ms` (if non-NULL) is always >= 0.0. */
typedef enum dictate_prewarm_status_c {
    DICTATE_PREWARM_WARM = 0,
    DICTATE_PREWARM_STAGE_YIELDED = 1,
    DICTATE_PREWARM_ERR_INVALID = 2,
    DICTATE_PREWARM_ERR_MISSING = 3,
    DICTATE_PREWARM_ERR_FAILED = 4,
} dictate_prewarm_status_c;

dictate_prewarm_status_c dictate_prewarm_e5(const char *directory, dictate_precision_c precision,
                                            double *out_prewarm_ms, char *err_buf, size_t err_cap);

/* Pre-compiles and vaults a single final-URL .mlmodelc stage directory during pipelined download. When
 * expected_total_stages > 0 and all expected sibling stages in the parent directory are compiled and coherent,
 * stamps e5vault warm so post-download loadModel enters parallel_warm directly. */
dictate_prewarm_status_c dictate_prewarm_stage_e5(const char *stage_mlmodelc_path, size_t expected_total_stages,
                                                  double *out_prewarm_ms, char *err_buf, size_t err_cap);

/* Sanitizes CoreML E5BundleCache and mirrors all live ANE descriptors + model.milhash indices into iOS e5vault. */
void dictate_sync_e5_cache_vault(void);

dictate_engine_c *dictate_engine_create(void);
void dictate_engine_destroy(dictate_engine_c *engine);

/* Releases reusable idle ASR scratch buffers and excess audio window capacity while keeping loaded
 * CoreML stages and mmap'ed weights warm and resident. Returns true if trimmed; returns false if
 * `engine` is NULL or if streaming/transcription is currently active (wait-free reject, zero locks). */
bool dictate_engine_trim_scratch(dictate_engine_c *engine);

/* Clears exact-window and mel-prefix inference caches while keeping loaded CoreML stages, weights, and
 * active vocab warm. Returns DICTATE_INVALID on NULL, DICTATE_BUSY while streaming/closing/trimming,
 * DICTATE_NOT_LOADED when no model is installed, DICTATE_FAILED on exception, or DICTATE_OK on reset. */
dictate_status_c dictate_engine_reset_inference_cache(dictate_engine_c *engine);

bool dictate_engine_is_model_loaded(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
bool dictate_engine_is_streaming(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
/* Active nonzero stream binding ID (distinct from segment_epoch); returns 0 when idle/stopped. */
uint64_t dictate_engine_stream_id(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
size_t dictate_engine_available_samples(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
size_t dictate_engine_write_cursor(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
size_t dictate_engine_dropped_samples(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
/* Per-stream dropped audio sample count (reset on start_stream/abort_stream; preserved across stop_stream). */
uint64_t dictate_engine_stream_dropped_samples(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
uint64_t dictate_engine_current_segment_epoch(const dictate_engine_c *engine) DICTATE_NONBLOCKING;

/* Lock-free in-flight model compilation/load progress snapshot callable from any thread during dictate_engine_load. */
dictate_status_c dictate_engine_load_progress(const dictate_engine_c *engine,
                                              dictate_load_progress_c *out_progress);

/* Unambiguous ownership-transferring model exchange:
 *   - Rejects NULL `engine`/`incoming`/`retired` and `incoming == retired` aliasing with DICTATE_INVALID.
 *   - On DICTATE_OK: installs `*incoming` (may be NULL to unload), sets `*incoming = NULL`, and transfers the
 *     previously installed model (possibly NULL) to `*retired`.
 *   - On any failure: leaves `*incoming` owned by caller, sets `*retired = NULL`, and preserves the active model. */
dictate_status_c dictate_engine_exchange_model(dictate_engine_c *engine, dictate_loaded_model_c **incoming,
                                               dictate_loaded_model_c **retired, char *error,
                                               size_t error_capacity);

/* Unloads any currently resident model BEFORE loading the new one (for iOS Jetsam headroom); a failed load
 * therefore leaves `engine` unloaded rather than preserving the prior model. */
int dictate_engine_load(dictate_engine_c *engine, const char *directory, dictate_precision_c precision,
                        bool allow_dual_buckets, dictate_load_info_c *out_info, char *err_buf, size_t err_cap);
void dictate_engine_unload(dictate_engine_c *engine);
int dictate_engine_set_vocab(dictate_engine_c *engine, const char *vocab_path, char *err_buf, size_t err_cap);

int dictate_engine_start_stream(dictate_engine_c *engine, const char *language_code, bool clean_mode, char *err_buf,
                                size_t err_cap);
/* Wait-free real-time audio push returning the exact number of accepted samples (`<= count`; `0` when not streaming or
 * full). Any rejected tail (`count - accepted`) while streaming increments both lifetime and per-stream drop counters.
 * SPSC contract: at most one producer thread may call push_audio at a time; concurrent multi-producer pushes are
 * unsupported on the underlying SPSC sample ring. Safe to call concurrently with single-owner stream lifecycle calls
 * (active-producer fence prevents post-stop/cross-stream sample or drop-counter contamination). */
size_t dictate_engine_push_audio(dictate_engine_c *engine, const float *samples, size_t count,
                                 float precomputed_rms) DICTATE_NONBLOCKING;
/* Wait-free binding-checked real-time audio push using a single strong CAS on (stream_id, accepting, !active_producer).
 * Returns accepted sample count (<= count); returns 0 immediately on stale/closed/busy binding without blocking. */
size_t dictate_engine_push_for_stream(dictate_engine_c *engine, uint64_t stream_id, const float *pcm, size_t count,
                                      float rms) DICTATE_NONBLOCKING;
/* Non-sleeping input seal for `stream_id`. Clears accepting and sets close_requested atomically.
 * Returns DICTATE_OK once no producer is in flight, DICTATE_BUSY while an admitted push is still running,
 * DICTATE_STALE if `stream_id` does not match an open/closing binding, or DICTATE_INVALID on NULL engine. */
dictate_status_c dictate_engine_close_input(dictate_engine_c *engine, uint64_t stream_id);
/* Polls the active stream. When `gate != NULL`, performs a credited poll bound to `stream_id` (never sampling a
 * later write cursor ahead of consumed gate credits). When `gate == NULL` and `stream_id == 0`, drains coherently
 * from the active stream. Reconciles cleanly across dictate_engine_reset_segment() / discard_up_to(). */
dictate_status_c dictate_engine_poll_stream(dictate_engine_c *engine, uint64_t stream_id, dictate_poll_gate_c *gate,
                                            dictate_poll_snapshot_c *out);
void dictate_engine_stop_stream(dictate_engine_c *engine, dictate_poll_snapshot_c *out_snapshot);
void dictate_engine_abort_stream(dictate_engine_c *engine);
/* Wait-free causal segment reset callable from any thread (e.g., iOS Send-while-speaking):
 * atomically publishes `{epoch, write_cursor}` in one lock-free 16-byte CAS so pre-reset audio is
 * discarded in O(1) while post-reset audio survives. Returns new epoch (>= 1). */
uint64_t dictate_engine_reset_segment(dictate_engine_c *engine) DICTATE_NONBLOCKING;
/* Single-owner queue helper: eagerly applies any pending dictate_engine_reset_segment() request. */
void dictate_engine_apply_pending_segment_reset(dictate_engine_c *engine);
void dictate_poll_snapshot_free(dictate_poll_snapshot_c *snapshot);

int dictate_engine_transcribe_wav(dictate_engine_c *engine, const char *wav_path, const char *language_code,
                                  bool clean_mode, dictate_batch_result_c *out_result, char *err_buf, size_t err_cap);
void dictate_batch_result_free(dictate_batch_result_c *result);

int dictate_inspect_plan(const char *model_dir, dictate_precision_c precision, const char *bucket_name,
                         dictate_plan_stats_c *out_stats, char *err_buf, size_t err_cap);
int dictate_engine_inspect_plan(const dictate_engine_c *engine, const char *bucket_name,
                                dictate_plan_stats_c *out_stats, char *err_buf, size_t err_cap);

/* Canonical bundle manifest inspection & strict schema-v1 JSON parsing (single source of truth). */
typedef enum dictate_manifest_err_c {
    DICTATE_MANIFEST_OK = 0,
    DICTATE_MANIFEST_ERR_INVALID_ARG = 1,
    DICTATE_MANIFEST_ERR_NOT_FOUND = 2,
    DICTATE_MANIFEST_ERR_UNSAFE_PATH = 3,
    DICTATE_MANIFEST_ERR_INVALID = 4,
} dictate_manifest_err_c;

typedef struct dictate_manifest_file_c {
    char *rel_path;
    uint64_t bytes;
    char sha256[65];
} dictate_manifest_file_c;

typedef struct dictate_bundle_manifest_c {
    bool has_bundle_info;
    char resolved_directory[1024];
    char head_path[1024];
    char vocab_path[1024];
    char layout_name[32];
    bool has_shared_encoder;
    bool has_t32_bucket;
    bool has_t112_bucket;
    size_t stage_count;
    bool from_manifest;

    bool has_parsed_manifest;
    uint32_t schema_version;
    char model_family[16];
    char model_type[64];
    dictate_precision_c precision;
    char precision_name[8];
    char encoder_layout[32];
    size_t stages;
    int *buckets;
    size_t bucket_count;
    char head_file[256];
    char vocab_file[256];
    dictate_manifest_file_c *files;
    size_t file_count;
    uint64_t total_bytes;
} dictate_bundle_manifest_c;

bool dictate_is_safe_manifest_rel_path(const char *rel_path);
bool dictate_is_valid_sha256_hex(const char *hex);
dictate_manifest_err_c dictate_parse_bundle_manifest(const char *json_utf8, size_t json_len,
                                                     dictate_bundle_manifest_c *out_manifest, char *err_buf,
                                                     size_t err_cap);
dictate_manifest_err_c dictate_inspect_bundle_manifest(const char *dir_path, int precision_filter,
                                                       bool allow_nested_children,
                                                       dictate_bundle_manifest_c *out_manifest, char *err_buf,
                                                       size_t err_cap);
void dictate_bundle_manifest_free(dictate_bundle_manifest_c *manifest);

/* Enumerates stale iOS artifacts inside `bundle_dir` using canonical BundleManifest rules. */
typedef void (*dictate_entry_visitor_fn)(const char *entry_name, void *ctx);
void dictate_visit_stale_ios_entries(const char *bundle_dir, dictate_entry_visitor_fn visitor, void *ctx);

/* Lock-free privacy-safe operational diagnostic ring (256 slots, single-writer RT-safe record + wait-free JSON). */
typedef enum dictate_diag_kind_c {
    DICTATE_DIAG_NONE = 0,
    DICTATE_DIAG_MIC_START = 1,
    DICTATE_DIAG_MIC_STOP = 2,
    DICTATE_DIAG_MIC_DROP = 3,
    DICTATE_DIAG_ROUTE_CHANGE = 4,
    DICTATE_DIAG_ASR_EVAL = 5,
    DICTATE_DIAG_WORD_COMMIT = 6,
    DICTATE_DIAG_FINAL_FLUSH = 7,
    DICTATE_DIAG_ENGINE_LOAD = 8,
    DICTATE_DIAG_WARNING = 9,
    DICTATE_DIAG_ERROR = 10,
} dictate_diag_kind_c;

typedef struct dictate_diag_trace_c dictate_diag_trace_c;
dictate_diag_trace_c *dictate_diag_trace_create(void);
void dictate_diag_trace_destroy(dictate_diag_trace_c *trace);
void dictate_diag_trace_record(dictate_diag_trace_c *trace, uint64_t timestamp_us, dictate_diag_kind_c kind,
                               int32_t arg0, int32_t arg1, const char *tag, uint8_t flags) DICTATE_NONBLOCKING;
void dictate_diag_trace_clear(dictate_diag_trace_c *trace) DICTATE_NONBLOCKING;
uint64_t dictate_diag_trace_total_recorded(const dictate_diag_trace_c *trace) DICTATE_NONBLOCKING;
char *dictate_diag_trace_format_json(const dictate_diag_trace_c *trace);
void dictate_free_string(char *s);

/* Deterministic bilingual (EN + DE) voice editing post-processor with UTF-8/UTF-16 erase parity. */
typedef enum dictate_voice_cmd_kind_c {
    DICTATE_VOICE_CMD_NONE = 0,
    DICTATE_VOICE_CMD_NEW_LINE = 1,
    DICTATE_VOICE_CMD_NEW_PARAGRAPH = 2,
    DICTATE_VOICE_CMD_SCRATCH_THAT = 3,
    DICTATE_VOICE_CMD_UNDO_SENTENCE = 4,
} dictate_voice_cmd_kind_c;

typedef struct dictate_voice_edit_c {
    size_t erase_utf8_chars;
    size_t erase_utf16_units;
    char *insert_text;
    dictate_voice_cmd_kind_c command;
} dictate_voice_edit_c;

typedef struct dictate_voice_cmd_c dictate_voice_cmd_c;
dictate_voice_cmd_c *dictate_voice_cmd_create(void);
void dictate_voice_cmd_destroy(dictate_voice_cmd_c *proc);
void dictate_voice_cmd_reset(dictate_voice_cmd_c *proc);
void dictate_voice_cmd_process(dictate_voice_cmd_c *proc, const char *utf8_text, bool enabled,
                               dictate_voice_edit_c *out_edit);
void dictate_voice_edit_free(dictate_voice_edit_c *edit);

#ifdef __cplusplus
}
#endif

#endif /* ANE_DICTATE_FFI_H */
