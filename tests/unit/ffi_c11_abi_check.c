#include "ffi/dictate_ffi.h"

int dictate_c11_abi_smoke_check(void) DICTATE_NONBLOCKING;
int dictate_c11_abi_cold_check(void);

int dictate_c11_abi_smoke_check(void) DICTATE_NONBLOCKING {
    if (dictate_sample_rate() != 16000u)
        return 1;
    if (dictate_live_tick_samples() == 0u)
        return 2;
    dictate_hpf_c hpf = {0.0, 0.0, 0u};
    dictate_hpf_reset(&hpf);
    float buf[4] = {0.25f, -0.25f, 0.5f, -0.5f};
    const float rms = dictate_hpf_process_block(&hpf, buf, 4u);
    const uint8_t pcm16[8] = {0x00u, 0x20u, 0x00u, 0xE0u, 0x00u, 0x40u, 0x00u, 0xC0u};
    float pcm_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    dictate_hpf_reset(&hpf);
    const float pcm_rms = dictate_hpf_process_pcm16le_block(&hpf, pcm16, pcm_out, 4u);
    if (!(pcm_rms >= 0.0f && pcm_rms <= 1.0f))
        return 14;
    if (dictate_speech_ring_dropped(NULL) != 0u)
        return 4;
    if (dictate_diag_trace_total_recorded(NULL) != 0u)
        return 5;
    dictate_diag_trace_record(NULL, 0u, DICTATE_DIAG_MIC_START, 16000, 1, "c11_probe", 0u);
    dictate_diag_trace_clear(NULL);
    dictate_poll_gate_telemetry_c tel = {0};
    if (dictate_consume_pending_samples(NULL, &tel) != 0u)
        return 6;
    dictate_poll_gate_telemetry(NULL, &tel);
    if (tel.is_open || tel.is_in_flight || tel.pushed != 0u || tel.dropped != 0u || tel.consumed != 0u)
        return 7;
    if (dictate_poll_gate_closed_discarded(NULL) != 0u)
        return 10;
    if (dictate_engine_reset_segment(NULL) != 0u)
        return 8;
    if (dictate_engine_current_segment_epoch(NULL) != 0u)
        return 9;
    if (dictate_engine_dropped_samples(NULL) != 0u)
        return 11;
    if (dictate_engine_stream_dropped_samples(NULL) != 0u)
        return 12;
    if (dictate_engine_push_audio(NULL, buf, 4u, 0.25f) != 0u)
        return 13;
    if (dictate_engine_stream_id(NULL) != 0u)
        return 15;
    if (dictate_engine_push_for_stream(NULL, 1u, buf, 4u, 0.25f) != 0u)
        return 16;
    return (rms >= 0.0f && rms <= 1.0f) ? 0 : 3;
}

int dictate_c11_abi_cold_check(void) {
    dictate_poll_snapshot_c snap = {0};
    dictate_load_info_c linfo = {.load_ms = 0.0};
    dictate_batch_result_c bres = {0};
    if (snap.segment_epoch != 0u || snap.dropped_samples != 0u || snap.last_draft_offered != 0u ||
        snap.last_draft_accepted != 0u || snap.stream_draft_offered != 0u || snap.stream_draft_accepted != 0u ||
        snap.stream_generated_tokens != 0u || snap.stream_decoder_steps != 0u || snap.stream_exact_window_hits != 0u ||
        snap.stream_cross_kv_reuses != 0u || snap.stream_l0_prompt_reuses != 0u ||
        linfo.stage_ms_count != 0u || bres.generated_tokens != 0u || bres.decoder_steps != 0u)
        return 1;
    if (!dictate_is_safe_manifest_rel_path("cpu_head.safetensors"))
        return 2;
    if (dictate_is_safe_manifest_rel_path("../escape"))
        return 3;
    if (!dictate_is_valid_sha256_hex("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"))
        return 4;
    if (dictate_is_valid_sha256_hex("0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef"))
        return 5;

    dictate_bundle_manifest_c manifest = {0};
    char err[128] = {0};
    if (dictate_parse_bundle_manifest(NULL, 0u, &manifest, err, sizeof(err)) != DICTATE_MANIFEST_ERR_INVALID_ARG)
        return 6;
    if (dictate_inspect_bundle_manifest("", -1, false, &manifest, err, sizeof(err)) != DICTATE_MANIFEST_ERR_INVALID_ARG)
        return 7;
    dictate_bundle_manifest_free(&manifest);
    dictate_engine_apply_pending_segment_reset(NULL);
    if (dictate_engine_trim_scratch(NULL))
        return 8;
    if (dictate_engine_reset_inference_cache(NULL) != DICTATE_INVALID)
        return 10;
    if (dictate_engine_close_input(NULL, 1u) != DICTATE_INVALID)
        return 11;
    if (dictate_engine_poll_stream(NULL, 1u, NULL, &snap) != DICTATE_INVALID)
        return 12;
    dictate_loaded_model_c *inc = NULL;
    dictate_loaded_model_c *ret = NULL;
    if (dictate_engine_exchange_model(NULL, &inc, &ret, err, sizeof(err)) != DICTATE_INVALID)
        return 13;
    if (dictate_engine_exchange_model(NULL, &inc, &inc, err, sizeof(err)) != DICTATE_INVALID)
        return 14;
    dictate_load_progress_c prog = {0};
    if (dictate_engine_load_progress(NULL, &prog) != DICTATE_INVALID)
        return 15;
    dictate_plan_stats_c pstats = {0};
    if (dictate_inspect_plan("", DICTATE_PRECISION_Q4, NULL, &pstats, err, sizeof(err)) != 30)
        return 16;
    double prewarm_ms = 99.0;
    if (dictate_prewarm_e5("", DICTATE_PRECISION_Q4, &prewarm_ms, err, sizeof(err)) != DICTATE_PREWARM_ERR_INVALID ||
        prewarm_ms != 0.0)
        return 9;
    prewarm_ms = 99.0;
    if (dictate_prewarm_stage_e5("", 3u, &prewarm_ms, err, sizeof(err)) != DICTATE_PREWARM_ERR_INVALID ||
        prewarm_ms != 0.0)
        return 17;
    dictate_release_freed_memory();
    return 0;
}
