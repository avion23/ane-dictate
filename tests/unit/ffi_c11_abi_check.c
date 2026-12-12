#include "ffi/dictate_ffi.h"

int dictate_c11_abi_smoke_check(void) DICTATE_NONBLOCKING;

int dictate_c11_abi_smoke_check(void) DICTATE_NONBLOCKING {
    if (dictate_sample_rate() != 16000u)
        return 1;
    if (dictate_live_tick_samples() == 0u)
        return 2;
    dictate_hpf_c hpf = {0.0, 0.0, 0u};
    dictate_hpf_reset(&hpf);
    float buf[4] = {0.25f, -0.25f, 0.5f, -0.5f};
    const float rms = dictate_hpf_process_block(&hpf, buf, 4u);
    if (dictate_speech_ring_dropped(NULL) != 0u)
        return 4;
    if (dictate_diag_trace_total_recorded(NULL) != 0u)
        return 5;
    dictate_diag_trace_record(NULL, 0u, DICTATE_DIAG_MIC_START, 16000, 1, "c11_probe", 0u);
    dictate_diag_trace_clear(NULL);
    return (rms >= 0.0f && rms <= 1.0f) ? 0 : 3;
}
