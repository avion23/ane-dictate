#ifndef ANE_DICTATE_FFI_H
#define ANE_DICTATE_FFI_H

#include "core/realtime.hpp"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum dictate_precision_c {
    DICTATE_PRECISION_Q4 = 0,
    DICTATE_PRECISION_Q8 = 1,
} dictate_precision_c;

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
    char phase_name[16];
    char error_message[512];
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

/* Wait-free atomic poll gate for real-time audio taps. */
typedef struct dictate_poll_gate_c dictate_poll_gate_c;
dictate_poll_gate_c *dictate_poll_gate_create(size_t hop_samples);
void dictate_poll_gate_destroy(dictate_poll_gate_c *gate);
bool dictate_poll_gate_is_open(const dictate_poll_gate_c *gate) DICTATE_NONBLOCKING;
bool dictate_poll_gate_audio_arrived(dictate_poll_gate_c *gate, size_t sample_count) DICTATE_NONBLOCKING;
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
 * transcribe_wav, inspect_plan) are serialized by the caller's single-owner queue/thread; push_audio,
 * is_model_loaded, is_streaming, and dropped_samples are wait-free and safe from any real-time thread. */
typedef struct dictate_loaded_model_c dictate_loaded_model_c;
typedef struct dictate_engine_c dictate_engine_c;

/* Compiles/loads a CoreML ASR model off-queue without blocking an existing engine handle.
 * On failure returns NULL and populates `out_err_code` (if non-NULL) and `err_buf`. */
dictate_loaded_model_c *dictate_model_load(const char *directory, dictate_precision_c precision,
                                           bool allow_dual_buckets, dictate_load_info_c *out_info, char *err_buf,
                                           size_t err_cap, int *out_err_code);
void dictate_model_destroy(dictate_loaded_model_c *model);

dictate_engine_c *dictate_engine_create(void);
void dictate_engine_destroy(dictate_engine_c *engine);

bool dictate_engine_is_model_loaded(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
bool dictate_engine_has_native_clean_punctuation(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
bool dictate_engine_is_streaming(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
size_t dictate_engine_available_samples(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
size_t dictate_engine_write_cursor(const dictate_engine_c *engine) DICTATE_NONBLOCKING;
size_t dictate_engine_dropped_samples(const dictate_engine_c *engine) DICTATE_NONBLOCKING;

/* Atomically swaps `new_model` into `engine` (resetting active stream state and applying custom vocab)
 * and returns the previously installed model so the caller may destroy it outside the engine queue. */
dictate_loaded_model_c *dictate_engine_exchange_model(dictate_engine_c *engine, dictate_loaded_model_c *new_model,
                                                      char *err_buf, size_t err_cap);

int dictate_engine_load(dictate_engine_c *engine, const char *directory, dictate_precision_c precision,
                        bool allow_dual_buckets, dictate_load_info_c *out_info, char *err_buf, size_t err_cap);
void dictate_engine_unload(dictate_engine_c *engine);
int dictate_engine_set_vocab(dictate_engine_c *engine, const char *vocab_path, char *err_buf, size_t err_cap);

int dictate_engine_start_stream(dictate_engine_c *engine, const char *language_code, bool clean_mode, char *err_buf,
                                size_t err_cap);
void dictate_engine_push_audio(dictate_engine_c *engine, const float *samples, size_t count,
                               float precomputed_rms) DICTATE_NONBLOCKING;
void dictate_engine_poll_stream(dictate_engine_c *engine, dictate_poll_snapshot_c *out_snapshot);
void dictate_engine_stop_stream(dictate_engine_c *engine, dictate_poll_snapshot_c *out_snapshot);
void dictate_engine_abort_stream(dictate_engine_c *engine);
void dictate_engine_reset_segment(dictate_engine_c *engine, size_t target_write_cursor);
void dictate_poll_snapshot_free(dictate_poll_snapshot_c *snapshot);

int dictate_engine_transcribe_wav(dictate_engine_c *engine, const char *wav_path, dictate_batch_result_c *out_result,
                                  char *err_buf, size_t err_cap);
void dictate_batch_result_free(dictate_batch_result_c *result);

int dictate_engine_inspect_plan(const dictate_engine_c *engine, const char *bucket_name,
                                dictate_plan_stats_c *out_stats, char *err_buf, size_t err_cap);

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
