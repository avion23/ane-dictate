#pragma once
#include "core/realtime.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace dictate {

enum class DiagKind : uint8_t {
    none = 0,
    mic_start,
    mic_stop,
    mic_drop,
    route_change,
    asr_eval,
    word_commit,
    final_flush,
    engine_load,
    warning,
    error,
};

// Exhaustive name mapping for DiagKind (zero default: catch-all so -Wswitch catches missing enumerators).
constexpr std::string_view diag_kind_name(DiagKind kind) noexcept DICTATE_NONBLOCKING {
    switch (kind) {
    case DiagKind::none:
        return "none";
    case DiagKind::mic_start:
        return "mic_start";
    case DiagKind::mic_stop:
        return "mic_stop";
    case DiagKind::mic_drop:
        return "mic_drop";
    case DiagKind::route_change:
        return "route_change";
    case DiagKind::asr_eval:
        return "asr_eval";
    case DiagKind::word_commit:
        return "word_commit";
    case DiagKind::final_flush:
        return "final_flush";
    case DiagKind::engine_load:
        return "engine_load";
    case DiagKind::warning:
        return "warning";
    case DiagKind::error:
        return "error";
    }
    return "unknown";
}

// Exhaustive classification of low-frequency lifecycle & fault milestones vs high-rate streaming tick events.
// Milestones are pinned in a secondary wait-free ring so 12.5 Hz asr_eval/word_commit ticks never evict
// engine_load, mic_start/stop, route_change, mic_drop, final_flush, warning, or error diagnostics.
constexpr bool is_diag_milestone(DiagKind kind) noexcept DICTATE_NONBLOCKING {
    switch (kind) {
    case DiagKind::none:
    case DiagKind::asr_eval:
    case DiagKind::word_commit:
        return false;
    case DiagKind::mic_start:
    case DiagKind::mic_stop:
    case DiagKind::mic_drop:
    case DiagKind::route_change:
    case DiagKind::final_flush:
    case DiagKind::engine_load:
    case DiagKind::warning:
    case DiagKind::error:
        return true;
    }
    return false;
}

// Privacy-safe operational diagnostic event (64 bytes, 1 cache line).
// Stores ONLY operational metadata and numeric metrics; NEVER transcript or keystroke text.
struct alignas(64) DiagEvent {
    uint64_t timestamp_us = 0;
    uint32_t seq = 0;
    DiagKind kind = DiagKind::none;
    uint8_t flags = 0;
    int16_t reserved = 0;
    int32_t arg0 = 0;
    int32_t arg1 = 0;
    char tag[32] = {};
};

static_assert(sizeof(DiagEvent) <= 64, "DiagEvent must fit within 64 bytes");
static_assert(sizeof(DiagEvent) == 64, "DiagEvent must occupy one 64-byte line");
static_assert(alignof(DiagEvent) == 64, "DiagEvent must be 64-byte aligned");
static_assert(std::is_trivially_copyable_v<DiagEvent>, "DiagEvent must be trivially copyable POD");
static_assert(std::is_standard_layout_v<DiagEvent>, "DiagEvent must have standard layout");
static_assert(offsetof(DiagEvent, timestamp_us) == 0, "Unexpected DiagEvent layout");
static_assert(offsetof(DiagEvent, seq) == 8, "Unexpected DiagEvent layout");
static_assert(offsetof(DiagEvent, kind) == 12, "Unexpected DiagEvent layout");
static_assert(offsetof(DiagEvent, flags) == 13, "Unexpected DiagEvent layout");
static_assert(offsetof(DiagEvent, reserved) == 14, "Unexpected DiagEvent layout");
static_assert(offsetof(DiagEvent, arg0) == 16, "Unexpected DiagEvent layout");
static_assert(offsetof(DiagEvent, arg1) == 20, "Unexpected DiagEvent layout");
static_assert(offsetof(DiagEvent, tag) == 24, "Unexpected DiagEvent layout");
static_assert(offsetof(DiagEvent, tag) + sizeof(DiagEvent::tag) == 56, "Unexpected DiagEvent active payload size");

// Monotonic steady-clock timestamp in microseconds for callers outside RT callbacks.
uint64_t diag_monotonic_us() noexcept;

// Cold-path RFC 8259 JSON formatter (strictly escapes tag, safe for doctor --trace and iOS Copy Trace).
std::string format_diag_trace_json(const DiagEvent *events, size_t count, uint64_t total_recorded = 0,
                                   size_t ring_capacity = 256, const DiagEvent *milestones = nullptr,
                                   size_t milestone_count = 0);
std::string format_diag_trace_json(const std::vector<DiagEvent> &events, uint64_t total_recorded = 0,
                                   size_t ring_capacity = 256);

namespace detail {
inline constexpr size_t kDiagPayloadWords = 7; // 56 active payload bytes (7 x uint64_t)

constexpr size_t diag_log2_pow2(size_t v) noexcept {
    size_t shift = 0;
    while (v > 1) {
        v >>= 1;
        ++shift;
    }
    return shift;
}

constexpr uint64_t pack_8_bytes(const char *p) noexcept DICTATE_NONBLOCKING {
    uint64_t w = 0;
    for (size_t i = 0; i < 8; ++i) {
        w |= static_cast<uint64_t>(static_cast<uint8_t>(p[i])) << (i * 8u);
    }
    return w;
}

constexpr void unpack_8_bytes(uint64_t w, char *p) noexcept DICTATE_NONBLOCKING {
    for (size_t i = 0; i < 8; ++i) {
        p[i] = static_cast<char>(static_cast<uint8_t>((w >> (i * 8u)) & 0xFFu));
    }
}

constexpr void pack_diag_event(const DiagEvent &ev, uint64_t (&words)[kDiagPayloadWords]) noexcept DICTATE_NONBLOCKING {
    words[0] = ev.timestamp_us;
    words[1] = static_cast<uint64_t>(ev.seq) | (static_cast<uint64_t>(static_cast<uint8_t>(ev.kind)) << 32u) |
               (static_cast<uint64_t>(ev.flags) << 40u) |
               (static_cast<uint64_t>(static_cast<uint16_t>(ev.reserved)) << 48u);
    words[2] = static_cast<uint64_t>(static_cast<uint32_t>(ev.arg0)) |
               (static_cast<uint64_t>(static_cast<uint32_t>(ev.arg1)) << 32u);
    words[3] = pack_8_bytes(ev.tag + 0);
    words[4] = pack_8_bytes(ev.tag + 8);
    words[5] = pack_8_bytes(ev.tag + 16);
    words[6] = pack_8_bytes(ev.tag + 24);
}

constexpr DiagEvent unpack_diag_event(const uint64_t (&words)[kDiagPayloadWords]) noexcept DICTATE_NONBLOCKING {
    DiagEvent ev{};
    ev.timestamp_us = words[0];
    ev.seq = static_cast<uint32_t>(words[1] & 0xFFFFFFFFu);
    ev.kind = static_cast<DiagKind>(static_cast<uint8_t>((words[1] >> 32u) & 0xFFu));
    ev.flags = static_cast<uint8_t>((words[1] >> 40u) & 0xFFu);
    ev.reserved = static_cast<int16_t>(static_cast<uint16_t>((words[1] >> 48u) & 0xFFFFu));
    ev.arg0 = static_cast<int32_t>(static_cast<uint32_t>(words[2] & 0xFFFFFFFFu));
    ev.arg1 = static_cast<int32_t>(static_cast<uint32_t>((words[2] >> 32u) & 0xFFFFFFFFu));
    unpack_8_bytes(words[3], ev.tag + 0);
    unpack_8_bytes(words[4], ev.tag + 8);
    unpack_8_bytes(words[5], ev.tag + 16);
    unpack_8_bytes(words[6], ev.tag + 24);
    ev.tag[sizeof(ev.tag) - 1] = '\0';
    return ev;
}
} // namespace detail

// Lock-free single-writer, wait-free-snapshot fixed diagnostic ring buffer.
//
// Concurrency contract:
// - Single producer calls record(...) (strictly wait-free O(1), zero locks, zero heap allocations,
//   compile-time verified via DICTATE_NONBLOCKING).
// - Any reader may concurrently call snapshot(...) or format_json() without blocking or racing:
//   each slot stores an atomic even/odd version word + 7 atomic 64-bit payload words (64 B total/slot,
//   16 KB for Capacity=256). Under the C++17 fence release/acquire protocol, a reader observes either
//   the exact untorn event for monotonic sequence `s` or detects eviction when the writer laps `s`
//   and skips the overwritten slot in O(1) without spinning.
template <size_t Capacity = 256>
class DiagTraceRing {
    static_assert(Capacity >= 2 && (Capacity & (Capacity - 1)) == 0,
                  "DiagTraceRing Capacity must be a power of two >= 2");
    static_assert(std::atomic<uint64_t>::is_always_lock_free, "64-bit atomics must be lock-free");

    static constexpr size_t kMask = Capacity - 1;
    static constexpr size_t kShift = detail::diag_log2_pow2(Capacity);
    static constexpr size_t kMilestoneCap = Capacity >= 8 ? (Capacity / 4) : 2;
    static_assert((kMilestoneCap & (kMilestoneCap - 1)) == 0, "kMilestoneCap must be a power of two");
    static constexpr size_t kMilestoneMask = kMilestoneCap - 1;
    static constexpr size_t kMilestoneShift = detail::diag_log2_pow2(kMilestoneCap);

    struct alignas(64) Slot {
        std::atomic<uint64_t> version{0};
        std::array<std::atomic<uint64_t>, detail::kDiagPayloadWords> words{};
    };
    static_assert(sizeof(Slot) == 64, "Each diagnostic ring slot must fit in 64 bytes");

    static void write_slot(Slot &slot, const uint64_t (&packed)[detail::kDiagPayloadWords]) noexcept
        DICTATE_NONBLOCKING {
        const uint64_t v = slot.version.load(std::memory_order_relaxed);
        slot.version.store(v + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        for (size_t w = 0; w < detail::kDiagPayloadWords; ++w) {
            slot.words[w].store(packed[w], std::memory_order_relaxed);
        }
        slot.version.store(v + 2u, std::memory_order_release);
    }

    template <size_t RingCap, size_t Mask, size_t Shift>
    static size_t snapshot_slots(const std::array<Slot, RingCap> &slots, uint64_t end, uint64_t floor,
                                 uint64_t min_event_seq_exclusive, std::vector<DiagEvent> &out) {
        out.clear();
        uint64_t start = end > RingCap ? (end - RingCap) : 0u;
        if (floor > start) {
            start = floor;
        }
        if (start >= end) {
            return 0;
        }
        out.reserve(static_cast<size_t>(end - start));

        for (uint64_t s = start; s < end; ++s) {
            const Slot &slot = slots[static_cast<size_t>(s & Mask)];
            const uint64_t expected_v = ((s >> Shift) + 1u) * 2u;
            const uint64_t v1 = slot.version.load(std::memory_order_acquire);
            if (v1 != expected_v) {
                continue;
            }
            uint64_t raw[detail::kDiagPayloadWords];
            for (size_t w = 0; w < detail::kDiagPayloadWords; ++w) {
                raw[w] = slot.words[w].load(std::memory_order_relaxed);
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t v2 = slot.version.load(std::memory_order_relaxed);
            if (v2 != expected_v) {
                continue;
            }
            const DiagEvent ev = detail::unpack_diag_event(raw);
            if (min_event_seq_exclusive > 0 && static_cast<uint64_t>(ev.seq) <= min_event_seq_exclusive) {
                continue;
            }
            out.push_back(ev);
        }
        return out.size();
    }

    std::array<Slot, Capacity> slots_{};
    std::array<Slot, kMilestoneCap> milestone_slots_{};
    alignas(128) std::atomic<uint64_t> write_seq_{0};
    std::atomic<uint64_t> milestone_write_seq_{0};
    alignas(128) std::atomic<uint64_t> floor_seq_{0};
    std::atomic<uint64_t> milestone_floor_seq_{0};

  public:
    static constexpr size_t capacity = Capacity;
    static constexpr size_t milestone_capacity = kMilestoneCap;

    DiagTraceRing() noexcept = default;
    DiagTraceRing(const DiagTraceRing &) = delete;
    DiagTraceRing &operator=(const DiagTraceRing &) = delete;
    DiagTraceRing(DiagTraceRing &&) = delete;
    DiagTraceRing &operator=(DiagTraceRing &&) = delete;

    // Single-writer RT-safe append. Overwrites oldest slot on wraparound without blocking or allocating.
    // `seq` is assigned monotonically (1-based) by the ring; `tag` is truncated to 31 bytes + NUL.
    void record(uint64_t timestamp_us, DiagKind kind, int32_t arg0 = 0, int32_t arg1 = 0, std::string_view tag = {},
                uint8_t flags = 0) noexcept DICTATE_NONBLOCKING {
        const uint64_t idx = write_seq_.load(std::memory_order_relaxed);
        DiagEvent ev{};
        ev.timestamp_us = timestamp_us;
        ev.seq = static_cast<uint32_t>(idx + 1u);
        ev.kind = kind;
        ev.flags = flags;
        ev.reserved = 0;
        ev.arg0 = arg0;
        ev.arg1 = arg1;

        const size_t max_len = sizeof(ev.tag) - 1u;
        const size_t copy_len = tag.size() < max_len ? tag.size() : max_len;
        for (size_t i = 0; i < copy_len; ++i) {
            ev.tag[i] = tag[i];
        }
        ev.tag[copy_len] = '\0';

        uint64_t packed[detail::kDiagPayloadWords];
        detail::pack_diag_event(ev, packed);

        write_slot(slots_[static_cast<size_t>(idx & kMask)], packed);
        write_seq_.store(idx + 1u, std::memory_order_release);
        if (is_diag_milestone(kind)) {
            const uint64_t midx = milestone_write_seq_.load(std::memory_order_relaxed);
            write_slot(milestone_slots_[static_cast<size_t>(midx & kMilestoneMask)], packed);
            milestone_write_seq_.store(midx + 1u, std::memory_order_release);
        }
    }

    // Wait-free bounded snapshot of up to Capacity newest events in ascending sequence order.
    // Returns the number of consistent events written into `out`.
    size_t snapshot(std::vector<DiagEvent> &out, uint64_t *out_total_recorded = nullptr) const {
        const uint64_t end = write_seq_.load(std::memory_order_acquire);
        if (out_total_recorded) {
            *out_total_recorded = end;
        }
        const uint64_t floor = floor_seq_.load(std::memory_order_acquire);
        return snapshot_slots<Capacity, kMask, kShift>(slots_, end, floor, 0u, out);
    }

    // Wait-free bounded snapshot of up to milestone_capacity newest lifecycle/fault milestones in ascending seq order.
    // Survives high-frequency asr_eval / word_commit wraparound of the primary ring.
    size_t snapshot_milestones(std::vector<DiagEvent> &out, uint64_t *out_total_milestones = nullptr) const {
        const uint64_t mend = milestone_write_seq_.load(std::memory_order_acquire);
        if (out_total_milestones) {
            *out_total_milestones = mend;
        }
        const uint64_t mfloor = milestone_floor_seq_.load(std::memory_order_acquire);
        const uint64_t primary_floor = floor_seq_.load(std::memory_order_acquire);
        const uint64_t min_seq_excl = primary_floor <= 0xFFFFFFFFULL ? primary_floor : 0u;
        return snapshot_slots<kMilestoneCap, kMilestoneMask, kMilestoneShift>(milestone_slots_, mend, mfloor,
                                                                              min_seq_excl, out);
    }

    // Snapshot primary ring + pinned milestones and format as RFC 8259 JSON.
    std::string format_json() const {
        std::vector<DiagEvent> events;
        std::vector<DiagEvent> milestones;
        uint64_t total = 0;
        snapshot(events, &total);
        snapshot_milestones(milestones);
        return format_diag_trace_json(events.data(), events.size(), total, Capacity, milestones.data(),
                                      milestones.size());
    }

    static std::string format_json(const std::vector<DiagEvent> &events, uint64_t total_recorded = 0) {
        return format_diag_trace_json(events.data(), events.size(), total_recorded, Capacity);
    }

    // Wait-free logical clear: hides all events recorded so far without disturbing monotonic slot versions.
    void clear() noexcept DICTATE_NONBLOCKING {
        milestone_floor_seq_.store(milestone_write_seq_.load(std::memory_order_acquire), std::memory_order_release);
        floor_seq_.store(write_seq_.load(std::memory_order_acquire), std::memory_order_release);
    }

    uint64_t total_recorded() const noexcept DICTATE_NONBLOCKING {
        return write_seq_.load(std::memory_order_acquire);
    }

    uint64_t overwritten_count() const noexcept DICTATE_NONBLOCKING {
        const uint64_t total = write_seq_.load(std::memory_order_acquire);
        return total > Capacity ? (total - Capacity) : 0u;
    }
};

} // namespace dictate
