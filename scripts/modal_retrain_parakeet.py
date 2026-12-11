#!/usr/bin/env python3
"""Modal H100 retraining pipeline for Parakeet-TDT-0.6B-v3 ANE Hybrid-Q4 ('parakeet-coreml:q4').

Executes all four first-principles structural upgrades at scale on real human punctuated speech:
  1. Exact differentiable TDT forward-backward lattice loss ('float64' log-semiring OpenMP C++17 DP,
     verified at startup against NumPy + finite differences on both U > 0 speech and U = 0 non-speech),
     paired with terminal-punctuation conflict masking so teacher KL never fights ground-truth human '?'.
  2. Stochastic bounded right-context masking ('right_context_frames in {1, 2}' across both RelPos
     self-attention and all 24 Conformer depthwise 'kernel=9' convolutions) + live-frontier prefix crops
     with 3.0x right-edge loss weighting so tokens stabilize within <= 160 ms of acoustic lookahead.
  3. On-the-fly room/device acoustics: Allen-Berkley shoebox RIR, 8-talker human cafe babble + ceramic
     dish clinks, MacBook/iPhone MEMS mic transfer profile, -52 dBFS quiet / mid-sentence dropoff,
     cold-BOS tight boundary crops, and non-speech trigger/babble/breath/clink clips ('y_gt = []').
  4. 'LnGuard.ALL' ('eps = 2^-14', 'x / max(0.25 * peak(x), 1)') from step 0 + uploaded M4 Max 65,536-entry
     silicon 'sigmoid'/'silu' LUT STE + Hybrid-Q4 16-centroid Group-32 / Per-Row Q8 STE trained directly
     into the frozen 'apply_hybrid_q4_gptq_head_gauge' FP16 CPU TDT head, regularized with LLRD + L2-SP
     anchoring to pretrained weights 'w_0' + EMA ('0.996').
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.parse
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:
    modal = None  # Allows '--self-test' execution without modal installed in local CI/sandbox.

APP_NAME = "ane-dictate-h100-retrain"
VOLUME_NAME = "ane-dictate-retrain-vol"
TRAIN_CORPUS_NAME = "human_punct_train_v1"
BENCHMARK_NAME = "locked_human_mde050_v1"

# FastConformer + TDT architecture constants (must match src/asr/parakeet/frontend.hpp & policy.py).
RATE = 16000
MELS = 128
N_FFT = 512
WINDOW = 400
HOP = 160
BINS = N_FFT // 2 + 1
PREEMPHASIS = 0.97
LOG_GUARD = 1e-5
NORM_EPS = 1e-5
LEAD_IN_SAMPLES = HOP * 8  # 1,280 samples (80 ms = 1 encoder frame)
TAIL_OUT_SAMPLES = HOP * 24  # 3,840 samples (240 ms = 3 encoder frames)

D_MODEL = 1024
HEADS = 8
HEAD_DIM = D_MODEL // HEADS  # 128
LAYERS = 24
FF_DIM = 4 * D_MODEL  # 4096
KERNEL = 9
SUB_CHANNELS = 256
SUB_FREQ = MELS // 8  # 16
PRED_DIM = 640
JOINT_DIM = 640
VOCAB = 8192
BLANK_ID = 8192
DURATIONS: tuple[int, ...] = (0, 1, 2, 3, 4)
OUTPUTS = VOCAB + 1 + len(DURATIONS)  # 8198
MAX_SYMBOLS = 10

FP16_MAX = 65504.0
FP16_MIN_NORMAL = 2.0**-14
LN_EPS_FP16 = FP16_MIN_NORMAL
LN_PEAK_GUARD_SCALE = 0.25
LN_PEAK_GUARD_FLOOR = 1.0
LINEAR2_PRE_SCALE = 0.5
Q8_OUTLIER_REL_L2 = 0.04
Q8_FP16_SCALE_FLOOR = FP16_MIN_NORMAL
Q8_ROW_ENERGY_FLOOR = 1e-12
Q8_INT8_MAX = 127.0
Q4_OUTLIER_UNI_REL = 2.0
Q4_HYBRID_PROTECTED_LAYERS: frozenset[int] = frozenset({0, 1, 2, 22, 23})
Q4_HYBRID_MACARON_SUFFIXES: frozenset[str] = frozenset({"ff1_up", "ff1_down", "ff2_up", "ff2_down"})

# Verified punctuation token IDs in Parakeet-TDT-0.6B-v3 SentencePiece vocabulary
# (never 7955, which is Greek 'ό' U+03CC).
TOK_DOT = 7883
TOK_COMMA = 7877
TOK_EXCLAM = 8020
TOK_QUESTION = 7956
PUNCT_TOKEN_IDS: dict[str, int] = {
    ",": TOK_COMMA,
    ".": TOK_DOT,
    "?": TOK_QUESTION,
    "!": TOK_EXCLAM,
}
TERMINAL_PUNCT_TOKS: frozenset[int] = frozenset({TOK_DOT, TOK_QUESTION, TOK_EXCLAM})

CLIP_ABS_LIMIT = 0.995
DC_OFFSET_LIMIT = 0.009
DEAD_SILENCE_RMS = 10.0 ** (-62.0 / 20.0)

EN_CODESWITCH_TOKENS: frozenset[str] = frozenset(
    {
        "account",
        "accounts",
        "airline",
        "airlines",
        "airport",
        "analytics",
        "android",
        "app",
        "apple",
        "apps",
        "backstage",
        "backup",
        "backups",
        "bestseller",
        "bitcoin",
        "blockchain",
        "blog",
        "blogger",
        "blogs",
        "bluetooth",
        "boarding",
        "brainstorming",
        "browser",
        "browsers",
        "bug",
        "bugs",
        "business",
        "callcenter",
        "cash",
        "champions",
        "chat",
        "chats",
        "check-in",
        "checkin",
        "cloud",
        "coach",
        "coaching",
        "code",
        "coding",
        "comeback",
        "community",
        "computer",
        "computern",
        "computers",
        "consulting",
        "container",
        "controller",
        "cookie",
        "cookies",
        "cool",
        "coole",
        "coolen",
        "cooler",
        "cooles",
        "coworking",
        "crash",
        "crypto",
        "cup",
        "cyber",
        "dashboard",
        "deadline",
        "deadlines",
        "deal",
        "deals",
        "design",
        "designer",
        "designs",
        "desktop",
        "developer",
        "device",
        "devices",
        "digital",
        "display",
        "displays",
        "download",
        "downloads",
        "e-mail",
        "e-mails",
        "email",
        "emails",
        "encryption",
        "entertainment",
        "event",
        "events",
        "facebook",
        "fashion",
        "feature",
        "features",
        "feedback",
        "festival",
        "festivals",
        "firewall",
        "fitness",
        "flatrate",
        "follower",
        "followers",
        "framework",
        "freelancer",
        "game",
        "gamer",
        "games",
        "gaming",
        "gate",
        "google",
        "hacker",
        "hardware",
        "hashtag",
        "hashtags",
        "headset",
        "highlight",
        "highlights",
        "hip-hop",
        "holding",
        "homepage",
        "hotline",
        "influencer",
        "interface",
        "internet",
        "internets",
        "interview",
        "interviews",
        "investment",
        "investments",
        "investor",
        "ipad",
        "iphone",
        "job",
        "jobs",
        "keynote",
        "know-how",
        "laptop",
        "laptops",
        "layout",
        "league",
        "level",
        "levels",
        "lifestyle",
        "link",
        "links",
        "linux",
        "live",
        "livestream",
        "lobby",
        "lockdown",
        "login",
        "lounge",
        "macbook",
        "mainstream",
        "malware",
        "management",
        "manager",
        "managerin",
        "managern",
        "managers",
        "marketing",
        "match",
        "media",
        "meeting",
        "meetings",
        "messenger",
        "microsoft",
        "mindset",
        "monitoring",
        "netflix",
        "network",
        "networking",
        "news",
        "newsletter",
        "no-go",
        "notebook",
        "notebooks",
        "offline",
        "okay",
        "online",
        "open-source",
        "opensource",
        "outsource",
        "outsourcing",
        "patch",
        "patches",
        "performance",
        "phishing",
        "pipeline",
        "pitch",
        "player",
        "playlist",
        "podcast",
        "podcasts",
        "pop",
        "portable",
        "power",
        "privacy",
        "provider",
        "public",
        "ranking",
        "release",
        "releases",
        "remake",
        "remix",
        "research",
        "review",
        "reviews",
        "roadmap",
        "roaming",
        "router",
        "sale",
        "science",
        "score",
        "screen",
        "screenshot",
        "security",
        "sequel",
        "server",
        "servern",
        "servers",
        "service",
        "services",
        "setup",
        "shitstorm",
        "shop",
        "shopping",
        "shops",
        "show",
        "shows",
        "shuttle",
        "silicon",
        "single",
        "skill",
        "skills",
        "smart",
        "smartphone",
        "smartphones",
        "smartwatch",
        "social",
        "software",
        "softwares",
        "sorry",
        "sound",
        "soundtrack",
        "spam",
        "speaker",
        "spin-off",
        "spoiler",
        "spotify",
        "stand-up",
        "startup",
        "start-up",
        "startups",
        "start-ups",
        "statement",
        "statements",
        "store",
        "stores",
        "story",
        "storytelling",
        "stream",
        "streaming",
        "streams",
        "street",
        "styling",
        "support",
        "surfen",
        "switch",
        "tablet",
        "tablets",
        "talk",
        "talkshow",
        "team",
        "teams",
        "teamwork",
        "tech",
        "thriller",
        "ticket",
        "tickets",
        "timeline",
        "tool",
        "tools",
        "touchscreen",
        "tour",
        "track",
        "tracker",
        "tracking",
        "tracks",
        "trading",
        "trailer",
        "trainer",
        "training",
        "trainings",
        "trend",
        "trends",
        "tutorial",
        "twitter",
        "underground",
        "update",
        "updates",
        "upgrade",
        "upload",
        "usability",
        "user",
        "usern",
        "users",
        "valley",
        "video",
        "videos",
        "viral",
        "virtual",
        "vlog",
        "web",
        "webinar",
        "website",
        "websites",
        "webseite",
        "webseiten",
        "whatsapp",
        "wifi",
        "wikipedia",
        "windows",
        "workflow",
        "workout",
        "workshop",
        "workshops",
        "world",
        "wow",
        "york",
        "youtube",
    }
)

DE_STOPWORDS: frozenset[str] = frozenset(
    {
        "der",
        "die",
        "das",
        "und",
        "in",
        "den",
        "von",
        "zu",
        "mit",
        "sich",
        "auf",
        "für",
        "ist",
        "im",
        "dem",
        "nicht",
        "ein",
        "eine",
        "als",
        "auch",
        "es",
        "an",
        "werden",
        "aus",
        "er",
        "hat",
        "dass",
        "sie",
        "nach",
        "wird",
        "bei",
        "einer",
        "um",
        "am",
        "sind",
        "noch",
        "wie",
        "einem",
        "über",
        "einen",
        "so",
        "zum",
        "war",
        "haben",
        "nur",
        "oder",
        "aber",
        "vor",
        "zur",
        "bis",
        "mehr",
        "durch",
        "man",
        "sein",
        "wurde",
        "sei",
        "ich",
        "du",
        "wir",
        "ihr",
        "uns",
        "mir",
        "mich",
        "dir",
        "dich",
        "mein",
        "meine",
        "dein",
        "deine",
        "seine",
        "unser",
        "unsere",
        "kein",
        "keine",
        "wenn",
        "weil",
        "heute",
        "schon",
        "immer",
        "sehr",
        "kann",
    }
)

# --- OpenMP C++17 Exact float64 TDT Forward-Backward & Fast Greedy TDT Decoder ----------------------------------

_TDT_CPP_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
constexpr double NEG_INF = -1e30;
constexpr int DURATIONS[5] = {0, 1, 2, 3, 4};

inline double logaddexp64(double a, double b) noexcept {
    if (a <= -1e29 && b <= -1e29) return a > b ? a : b;
    if (a > b) {
        const double diff = b - a;
        return diff < -700.0 ? a : a + std::log1p(std::exp(diff));
    } else {
        const double diff = a - b;
        return diff < -700.0 ? b : b + std::log1p(std::exp(diff));
    }
}

void lstm_step_640(
    const float* inp,
    float* h,
    float* c,
    const float* wx0, const float* wh0, const float* b0,
    const float* wx1, const float* wh1, const float* b1,
    const float* pred_w, const float* pred_b,
    float* pred_out,
    int32_t D
) {
    const float* wxs[2] = {wx0, wx1};
    const float* whs[2] = {wh0, wh1};
    const float* bs[2] = {b0, b1};
    std::vector<float> cur_x(inp, inp + D);
    std::vector<float> gates(4 * D);

    for (int layer = 0; layer < 2; ++layer) {
        const float* wx = wxs[layer];
        const float* wh = whs[layer];
        const float* bias = bs[layer];
        float* hl = h + layer * D;
        float* cl = c + layer * D;

        for (int r = 0; r < 4 * D; ++r) {
            const float* wx_r = wx + static_cast<size_t>(r) * D;
            const float* wh_r = wh + static_cast<size_t>(r) * D;
            float acc = bias[r];
            for (int k = 0; k < D; ++k) {
                acc += wx_r[k] * cur_x[k] + wh_r[k] * hl[k];
            }
            gates[r] = acc;
        }
        for (int k = 0; k < D; ++k) {
            const float gi = std::clamp(gates[k], -50.0f, 50.0f);
            const float gf = std::clamp(gates[D + k], -50.0f, 50.0f);
            const float gg = gates[2 * D + k];
            const float go = std::clamp(gates[3 * D + k], -50.0f, 50.0f);
            const float i_g = 1.0f / (1.0f + std::exp(-gi));
            const float f_g = 1.0f / (1.0f + std::exp(-gf));
            const float g_g = std::tanh(gg);
            const float o_g = 1.0f / (1.0f + std::exp(-go));
            const float c_new = f_g * cl[k] + i_g * g_g;
            const float h_new = o_g * std::tanh(c_new);
            cl[k] = c_new;
            hl[k] = h_new;
            cur_x[k] = h_new;
        }
    }
    for (int r = 0; r < D; ++r) {
        const float* pw_r = pred_w + static_cast<size_t>(r) * D;
        float acc = pred_b[r];
        for (int k = 0; k < D; ++k) acc += pw_r[k] * cur_x[k];
        pred_out[r] = acc;
    }
}
} // namespace

extern "C" double tdt_fb_single(
    const float* tok_logits,   // [T, U+1, V1]
    const float* dur_logits,   // [T, U+1, 5]
    const int32_t* targets,    // [U] (may be null when U == 0)
    int32_t T,
    int32_t U,
    int32_t V1,
    int32_t blank_id,
    float* grad_tok,           // [T, U+1, V1]
    float* grad_dur            // [T, U+1, 5]
) {
    const int32_t U1 = U + 1;
    const size_t TU1 = static_cast<size_t>(T) * static_cast<size_t>(U1);

    std::vector<double> lse_tok(TU1, 0.0);
    std::vector<double> log_p_blank(TU1, 0.0);
    std::vector<double> log_p_y(static_cast<size_t>(T) * static_cast<size_t>(std::max(U, 1)), 0.0);
    std::vector<double> log_p_dur(TU1 * 5, 0.0);
    std::vector<double> p_dur(TU1 * 5, 0.0);
    std::vector<double> log_p_dur_pos(TU1 * 4, 0.0);
    std::vector<double> p_dur_pos(TU1 * 4, 0.0);

    #pragma omp parallel for schedule(static) if (TU1 >= 32)
    for (size_t idx = 0; idx < TU1; ++idx) {
        const int32_t t = static_cast<int32_t>(idx / static_cast<size_t>(U1));
        const int32_t u = static_cast<int32_t>(idx % static_cast<size_t>(U1));
        const float* tk = tok_logits + idx * static_cast<size_t>(V1);
        float m_tok = tk[0];
        for (int32_t v = 1; v < V1; ++v) {
            if (tk[v] > m_tok) m_tok = tk[v];
        }
        double sum_tok = 0.0;
        const double dm_tok = static_cast<double>(m_tok);
        for (int32_t v = 0; v < V1; ++v) {
            sum_tok += std::exp(static_cast<double>(tk[v]) - dm_tok);
        }
        const double lse = dm_tok + std::log(sum_tok);
        lse_tok[idx] = lse;
        log_p_blank[idx] = static_cast<double>(tk[blank_id]) - lse;
        if (u < U) {
            log_p_y[static_cast<size_t>(t) * static_cast<size_t>(U) + static_cast<size_t>(u)] =
                static_cast<double>(tk[targets[u]]) - lse;
        }

        const float* dr = dur_logits + idx * 5;
        double m_dur = static_cast<double>(dr[0]);
        for (int d = 1; d < 5; ++d) {
            if (static_cast<double>(dr[d]) > m_dur) m_dur = static_cast<double>(dr[d]);
        }
        double sum_dur = 0.0;
        for (int d = 0; d < 5; ++d) {
            sum_dur += std::exp(static_cast<double>(dr[d]) - m_dur);
        }
        const double lse_d = m_dur + std::log(sum_dur);
        for (int d = 0; d < 5; ++d) {
            const double lp = static_cast<double>(dr[d]) - lse_d;
            log_p_dur[idx * 5 + d] = lp;
            p_dur[idx * 5 + d] = std::exp(lp);
        }

        double m_pos = static_cast<double>(dr[1]);
        for (int d = 2; d < 5; ++d) {
            if (static_cast<double>(dr[d]) > m_pos) m_pos = static_cast<double>(dr[d]);
        }
        double sum_pos = 0.0;
        for (int d = 1; d < 5; ++d) {
            sum_pos += std::exp(static_cast<double>(dr[d]) - m_pos);
        }
        const double lse_p = m_pos + std::log(sum_pos);
        for (int d = 1; d < 5; ++d) {
            const double lp = static_cast<double>(dr[d]) - lse_p;
            log_p_dur_pos[idx * 4 + (d - 1)] = lp;
            p_dur_pos[idx * 4 + (d - 1)] = std::exp(lp);
        }
    }

    const size_t grid_sz = static_cast<size_t>(T + 1) * static_cast<size_t>(U1);
    std::vector<double> alpha(grid_sz, NEG_INF);
    alpha[0] = 0.0;

    for (int32_t t = 0; t < T; ++t) {
        const size_t row = static_cast<size_t>(t) * static_cast<size_t>(U1);
        const size_t y_row = static_cast<size_t>(t) * static_cast<size_t>(std::max(U, 1));
        for (int32_t u = 0; u < U; ++u) {
            const double cand = alpha[row + u] + log_p_y[y_row + u] + log_p_dur[(row + u) * 5 + 0];
            alpha[row + u + 1] = logaddexp64(alpha[row + u + 1], cand);
        }
        for (int d_pos = 1; d_pos < 5; ++d_pos) {
            const int32_t t_next = std::min(T, t + DURATIONS[d_pos]);
            const size_t next_row = static_cast<size_t>(t_next) * static_cast<size_t>(U1);
            for (int32_t u = 0; u < U1; ++u) {
                const double b_cand =
                    alpha[row + u] + log_p_blank[row + u] + log_p_dur_pos[(row + u) * 4 + (d_pos - 1)];
                alpha[next_row + u] = logaddexp64(alpha[next_row + u], b_cand);
            }
            for (int32_t u = 0; u < U; ++u) {
                const double l_cand =
                    alpha[row + u] + log_p_y[y_row + u] + log_p_dur[(row + u) * 5 + d_pos];
                alpha[next_row + u + 1] = logaddexp64(alpha[next_row + u + 1], l_cand);
            }
        }
    }

    std::vector<double> beta(grid_sz, NEG_INF);
    beta[static_cast<size_t>(T) * static_cast<size_t>(U1) + static_cast<size_t>(U)] = 0.0;

    for (int32_t t = T - 1; t >= 0; --t) {
        const size_t row = static_cast<size_t>(t) * static_cast<size_t>(U1);
        const size_t y_row = static_cast<size_t>(t) * static_cast<size_t>(std::max(U, 1));
        for (int d_pos = 1; d_pos < 5; ++d_pos) {
            const int32_t t_next = std::min(T, t + DURATIONS[d_pos]);
            const size_t next_row = static_cast<size_t>(t_next) * static_cast<size_t>(U1);
            for (int32_t u = 0; u < U1; ++u) {
                const double b_cand =
                    log_p_blank[row + u] + log_p_dur_pos[(row + u) * 4 + (d_pos - 1)] + beta[next_row + u];
                beta[row + u] = logaddexp64(beta[row + u], b_cand);
            }
            for (int32_t u = 0; u < U; ++u) {
                const double l_cand =
                    log_p_y[y_row + u] + log_p_dur[(row + u) * 5 + d_pos] + beta[next_row + u + 1];
                beta[row + u] = logaddexp64(beta[row + u], l_cand);
            }
        }
        for (int32_t u = U - 1; u >= 0; --u) {
            const double cand = log_p_y[y_row + u] + log_p_dur[(row + u) * 5 + 0] + beta[row + u + 1];
            beta[row + u] = logaddexp64(beta[row + u], cand);
        }
    }

    const double log_z = alpha[static_cast<size_t>(T) * static_cast<size_t>(U1) + static_cast<size_t>(U)];
    const double nll = -log_z;

    #pragma omp parallel for schedule(static) if (TU1 >= 32)
    for (size_t idx = 0; idx < TU1; ++idx) {
        const int32_t t = static_cast<int32_t>(idx / static_cast<size_t>(U1));
        const int32_t u = static_cast<int32_t>(idx % static_cast<size_t>(U1));
        const size_t row = static_cast<size_t>(t) * static_cast<size_t>(U1);
        const size_t y_row = static_cast<size_t>(t) * static_cast<size_t>(std::max(U, 1));

        double gamma_blank[4] = {0.0, 0.0, 0.0, 0.0};
        double gamma_lbl[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

        if (u < U) {
            const double lg0 = alpha[row + u] + log_p_y[y_row + u] + log_p_dur[idx * 5 + 0] + beta[row + u + 1] - log_z;
            gamma_lbl[0] = std::exp(std::min(lg0, 0.0));
        }
        for (int d_pos = 1; d_pos < 5; ++d_pos) {
            const int32_t t_next = std::min(T, t + DURATIONS[d_pos]);
            const size_t next_row = static_cast<size_t>(t_next) * static_cast<size_t>(U1);
            const double lgb =
                alpha[row + u] + log_p_blank[idx] + log_p_dur_pos[idx * 4 + (d_pos - 1)] + beta[next_row + u] - log_z;
            gamma_blank[d_pos - 1] = std::exp(std::min(lgb, 0.0));
            if (u < U) {
                const double lgl =
                    alpha[row + u] + log_p_y[y_row + u] + log_p_dur[idx * 5 + d_pos] + beta[next_row + u + 1] - log_z;
                gamma_lbl[d_pos] = std::exp(std::min(lgl, 0.0));
            }
        }

        double occ_blank = 0.0;
        for (int k = 0; k < 4; ++k) occ_blank += gamma_blank[k];
        double occ_lbl = 0.0;
        for (int k = 0; k < 5; ++k) occ_lbl += gamma_lbl[k];
        const double occ_total = occ_blank + occ_lbl;

        const float* tk = tok_logits + idx * static_cast<size_t>(V1);
        float* g_tk = grad_tok + idx * static_cast<size_t>(V1);
        const double lse = lse_tok[idx];
        for (int32_t v = 0; v < V1; ++v) {
            const double p_v = std::exp(static_cast<double>(tk[v]) - lse);
            g_tk[v] = static_cast<float>(occ_total * p_v);
        }
        g_tk[blank_id] = static_cast<float>(static_cast<double>(g_tk[blank_id]) - occ_blank);
        if (u < U) {
            const int32_t y_u = targets[u];
            g_tk[y_u] = static_cast<float>(static_cast<double>(g_tk[y_u]) - occ_lbl);
        }

        float* g_dr = grad_dur + idx * 5;
        g_dr[0] = static_cast<float>(occ_lbl * p_dur[idx * 5 + 0] - gamma_lbl[0]);
        for (int d_pos = 1; d_pos < 5; ++d_pos) {
            const double gl_part = occ_lbl * p_dur[idx * 5 + d_pos] - gamma_lbl[d_pos];
            const double gb_part = occ_blank * p_dur_pos[idx * 4 + (d_pos - 1)] - gamma_blank[d_pos - 1];
            g_dr[d_pos] = static_cast<float>(gl_part + gb_part);
        }
    }
    return nll;
}

extern "C" int32_t tdt_greedy_trajectory(
    const float* enc,          // [T, D]
    int32_t T,
    int32_t D,                 // 640
    int32_t V1,                // 8193 (blank_id = V1 - 1)
    const float* embed_w,      // [V1, D]
    const float* wx0, const float* wh0, const float* b0,
    const float* wx1, const float* wh1, const float* b1,
    const float* pred_w, const float* pred_b,
    const float* out_w,        // [V1 + 5, D]
    const float* out_b,        // [V1 + 5]
    int32_t max_steps,         // capacity of step_t / step_tok / t_pvs
    int32_t* out_step_t,       // [max_steps]
    int32_t* out_step_tok,     // [max_steps] (argmax tok_id at each step)
    float* out_pred_vecs,      // [max_steps, D]
    int32_t* out_tokens,       // [max_steps] (non-blank emitted tokens)
    int32_t* out_num_tokens    // scalar count of non-blank tokens
) {
    const int32_t blank_id = V1 - 1;
    const int32_t out_dim = V1 + 5;
    std::vector<float> h(2 * D, 0.0f);
    std::vector<float> c(2 * D, 0.0f);
    std::vector<float> zero_emb(D, 0.0f);
    std::vector<float> pred_vec(D, 0.0f);
    std::vector<float> hidden(D, 0.0f);

    lstm_step_640(zero_emb.data(), h.data(), c.data(), wx0, wh0, b0, wx1, wh1, b1, pred_w, pred_b, pred_vec.data(), D);

    bool stale = false;
    int32_t last_tok = 0;
    int32_t step = 0;
    int32_t symbols = 0;
    int32_t n_steps = 0;
    int32_t n_toks = 0;

    while (step < T && n_steps < max_steps) {
        if (stale) {
            const float* emb = embed_w + static_cast<size_t>(last_tok) * D;
            lstm_step_640(emb, h.data(), c.data(), wx0, wh0, b0, wx1, wh1, b1, pred_w, pred_b, pred_vec.data(), D);
            stale = false;
        }
        const float* enc_t = enc + static_cast<size_t>(step) * D;
        for (int k = 0; k < D; ++k) {
            const float s = enc_t[k] + pred_vec[k];
            hidden[k] = s > 0.0f ? s : 0.0f;
        }

        int32_t best_tok = 0;
        float best_tok_val = -1e30f;
        #pragma omp parallel if (out_dim >= 1024)
        {
            int32_t local_tok = 0;
            float local_val = -1e30f;
            #pragma omp for nowait schedule(static)
            for (int32_t v = 0; v < V1; ++v) {
                const float* ow = out_w + static_cast<size_t>(v) * D;
                float acc = out_b[v];
                for (int k = 0; k < D; ++k) acc += ow[k] * hidden[k];
                if (acc > local_val || (acc == local_val && v < local_tok)) {
                    local_val = acc;
                    local_tok = v;
                }
            }
            #pragma omp critical
            {
                if (local_val > best_tok_val || (local_val == best_tok_val && local_tok < best_tok)) {
                    best_tok_val = local_val;
                    best_tok = local_tok;
                }
            }
        }

        int32_t best_dur_idx = 0;
        float best_dur_val = -1e30f;
        for (int d = 0; d < 5; ++d) {
            const float* ow = out_w + static_cast<size_t>(V1 + d) * D;
            float acc = out_b[V1 + d];
            for (int k = 0; k < D; ++k) acc += ow[k] * hidden[k];
            if (acc > best_dur_val) {
                best_dur_val = acc;
                best_dur_idx = d;
            }
        }

        out_step_t[n_steps] = step;
        out_step_tok[n_steps] = best_tok;
        std::memcpy(out_pred_vecs + static_cast<size_t>(n_steps) * D,
                    pred_vec.data(), static_cast<size_t>(D) * sizeof(float));
        ++n_steps;

        const int skip = DURATIONS[best_dur_idx];
        if (best_tok != blank_id) {
            out_tokens[n_toks++] = best_tok;
            last_tok = best_tok;
            stale = True ? true : false;
        }
        const int advance = (best_tok == blank_id && skip == 0) ? 1 : skip;
        step += advance;
        if (advance != 0) {
            symbols = 0;
        } else {
            ++symbols;
            if (symbols >= 10) {
                ++step;
                symbols = 0;
            }
        }
    }
    *out_num_tokens = n_toks;
    return n_steps;
}
""".replace("True ? true : false", "true")

_TDT_LIB: ctypes.CDLL | None = None


def get_tdt_cpp_lib() -> ctypes.CDLL:
    """Compiles and loads the OpenMP C++17 exact float64 TDT forward-backward & greedy decoder library."""
    global _TDT_LIB
    if _TDT_LIB is not None:
        return _TDT_LIB
    cache_dir = Path(tempfile.gettempdir()) / "ane_tdt_fb_cpp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(_TDT_CPP_SRC.encode("utf-8")).hexdigest()[:12]
    so_path = cache_dir / f"libtdt_fb_{digest}.so"
    if not so_path.is_file():
        cpp_path = cache_dir / f"tdt_fb_{digest}.cpp"
        tmp_so = cache_dir / f"libtdt_fb_{digest}.{os.getpid()}.so"
        cpp_path.write_text(_TDT_CPP_SRC, encoding="utf-8")
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            raise RuntimeError("No C++ compiler (g++ or clang++) found for TDT lattice kernel")
        cmd = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", str(cpp_path), "-o", str(tmp_so)]
        omp_proc = subprocess.run([*cmd, "-fopenmp"], capture_output=True, text=True, check=False)
        if omp_proc.returncode != 0:
            subprocess.run(cmd, check=True)
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.tdt_fb_single.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.tdt_fb_single.restype = ctypes.c_double
    lib.tdt_greedy_trajectory.argtypes = [
        ctypes.c_void_p,  # enc
        ctypes.c_int32,  # T
        ctypes.c_int32,  # D
        ctypes.c_int32,  # V1
        ctypes.c_void_p,  # embed_w
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,  # wx0, wh0, b0
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,  # wx1, wh1, b1
        ctypes.c_void_p,
        ctypes.c_void_p,  # pred_w, pred_b
        ctypes.c_void_p,
        ctypes.c_void_p,  # out_w, out_b
        ctypes.c_int32,  # max_steps
        ctypes.c_void_p,  # out_step_t
        ctypes.c_void_p,  # out_step_tok
        ctypes.c_void_p,  # out_pred_vecs
        ctypes.c_void_p,  # out_tokens
        ctypes.c_void_p,  # out_num_tokens
    ]
    lib.tdt_greedy_trajectory.restype = ctypes.c_int32
    _TDT_LIB = lib
    return lib


def tdt_fb_cpp(
    tok_logits: Any,
    dur_logits: Any,
    targets: Any,
    *,
    blank_id: int = BLANK_ID,
) -> tuple[float, Any, Any]:
    """Calls the C++17 float64 TDT forward-backward kernel on contiguous float32 NumPy arrays."""
    import numpy as np

    tok = np.ascontiguousarray(tok_logits, dtype=np.float32)
    dur = np.ascontiguousarray(dur_logits, dtype=np.float32)
    y = np.ascontiguousarray(targets, dtype=np.int32).reshape(-1)
    t_len, u1, v1 = tok.shape
    u_len = int(y.size)
    if u1 != u_len + 1:
        raise ValueError(f"tok_logits shape {tok.shape} incompatible with targets len {u_len}")
    if dur.shape != (t_len, u1, 5):
        raise ValueError(f"dur_logits shape {dur.shape} != {(t_len, u1, 5)}")
    grad_tok = np.empty_like(tok)
    grad_dur = np.empty_like(dur)
    lib = get_tdt_cpp_lib()
    y_ptr = y.ctypes.data if u_len > 0 else 0
    nll = float(
        lib.tdt_fb_single(
            tok.ctypes.data,
            dur.ctypes.data,
            y_ptr,
            int(t_len),
            int(u_len),
            int(v1),
            int(blank_id),
            grad_tok.ctypes.data,
            grad_dur.ctypes.data,
        )
    )
    return nll, grad_tok, grad_dur


def greedy_tdt_trajectory_cpp(enc_proj_2d: Any, pred_runner: dict[str, Any]) -> tuple[Any, Any, Any, list[int]]:
    """Fast OpenMP C++17 greedy TDT trajectory returning '(step_t, step_tok, pred_vecs, emitted_tokens)'."""
    import numpy as np

    enc = np.ascontiguousarray(enc_proj_2d, dtype=np.float32)
    t_len, d_dim = enc.shape
    v1 = int(pred_runner["out_w"].shape[0]) - 5
    max_steps = max(1, t_len * (MAX_SYMBOLS + 1))
    out_step_t = np.empty((max_steps,), dtype=np.int32)
    out_step_tok = np.empty((max_steps,), dtype=np.int32)
    out_pvs = np.empty((max_steps, d_dim), dtype=np.float32)
    out_toks = np.empty((max_steps,), dtype=np.int32)
    n_toks = ctypes.c_int32(0)

    lib = get_tdt_cpp_lib()
    n_steps = int(
        lib.tdt_greedy_trajectory(
            enc.ctypes.data,
            int(t_len),
            int(d_dim),
            int(v1),
            pred_runner["embed_w"].ctypes.data,
            pred_runner["wx"][0].ctypes.data,
            pred_runner["wh"][0].ctypes.data,
            pred_runner["b"][0].ctypes.data,
            pred_runner["wx"][1].ctypes.data,
            pred_runner["wh"][1].ctypes.data,
            pred_runner["b"][1].ctypes.data,
            pred_runner["pred_w"].ctypes.data,
            pred_runner["pred_b"].ctypes.data,
            pred_runner["out_w"].ctypes.data,
            pred_runner["out_b"].ctypes.data,
            int(max_steps),
            out_step_t.ctypes.data,
            out_step_tok.ctypes.data,
            out_pvs.ctypes.data,
            out_toks.ctypes.data,
            ctypes.byref(n_toks),
        )
    )
    return (
        out_step_t[:n_steps].copy(),
        out_step_tok[:n_steps].copy(),
        out_pvs[:n_steps].copy(),
        out_toks[: int(n_toks.value)].tolist(),
    )


# --- Text, Orthography & Leak Utilities -------------------------------------------------------------------------


def _simple_norm_words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFC", text).lower()
    folded = folded.replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-").replace("\u2014", "-")
    tokens = re.sub(r"[^\w'-]+", " ", folded, flags=re.UNICODE).split()
    return [t.strip("'-_") for t in tokens if t.strip("'-_")]


def _word_ngrams(words: list[str], n: int = 4) -> set[tuple[str, ...]]:
    if not words:
        return set()
    if len(words) < n:
        return {tuple(words)}
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def clean_parakeet_orthography(raw_text: str) -> str:
    """Normalizes quotes/dashes and strips Spanish inverted opening punctuation (¿ / ¡) to match Parakeet v3."""
    txt = unicodedata.normalize("NFC", raw_text)
    txt = txt.replace("\u00bf", "").replace("\u00a1", "")
    txt = (
        txt.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00ab", '"')
        .replace("\u00bb", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def is_well_punctuated_truecase(txt: str) -> bool:
    """Rejects unpunctuated lowercase ASR transcripts so TDT lattice supervision preserves true-casing & .?!"""
    if len(txt) < 8 or len(txt) > 340:
        return False
    stripped = txt.rstrip("\"' )]")
    if not stripped or stripped[-1] not in ".?!":
        return False
    if not any(ch.isupper() for ch in stripped):
        return False
    if not any(ch.islower() for ch in stripped):
        return False
    if any(tok in txt for tok in ("<", ">", "[", "]", "{", "}", "http://", "https://")):
        return False
    return True


def _has_english_codeswitch(text: str) -> bool:
    words = _simple_norm_words(text)
    if len(words) < 5:
        return False
    de_hits = sum(1 for w in words if w in DE_STOPWORDS)
    if de_hits < 2:
        return False
    en_hits = 0
    for w in words:
        if w in EN_CODESWITCH_TOKENS:
            en_hits += 1
            continue
        if "-" in w:
            parts = [p for p in w.split("-") if p]
            if any(p in EN_CODESWITCH_TOKENS for p in parts):
                en_hits += 1
    return en_hits >= 1


def _classify_question(text: str, lang: str) -> tuple[bool, str]:
    stripped = text.strip().rstrip("\"' )]")
    if not stripped.endswith("?"):
        return False, "none"
    words = _simple_norm_words(stripped)
    if not words:
        return False, "none"
    w0 = words[0]
    w1 = words[1] if len(words) > 1 else ""
    lower_raw = stripped.lower()

    if lang == "en":
        en_wh = {
            "who",
            "whom",
            "whose",
            "what",
            "which",
            "where",
            "when",
            "why",
            "how",
            "what's",
            "who's",
            "where's",
            "when's",
            "why's",
            "how's",
            "how'd",
            "what're",
            "where'd",
        }
        en_aux = {
            "is",
            "are",
            "was",
            "were",
            "am",
            "do",
            "does",
            "did",
            "have",
            "has",
            "had",
            "can",
            "could",
            "will",
            "would",
            "shall",
            "should",
            "may",
            "might",
            "must",
            "isn't",
            "aren't",
            "wasn't",
            "weren't",
            "don't",
            "doesn't",
            "didn't",
            "haven't",
            "hasn't",
            "hadn't",
            "can't",
            "couldn't",
            "won't",
            "wouldn't",
            "shouldn't",
        }
        if w0 in en_wh or w0 in en_aux:
            return True, "wh_or_inverted"
        return True, "rising_declarative"

    if lang in ("de", "de+en"):
        de_wh = {
            "wer",
            "wen",
            "wem",
            "wessen",
            "was",
            "wann",
            "wo",
            "wohin",
            "woher",
            "warum",
            "weshalb",
            "wieso",
            "wozu",
            "wie",
            "welche",
            "welcher",
            "welches",
            "welchen",
            "welchem",
            "wieviel",
            "wieviele",
            "inwiefern",
            "worum",
            "worüber",
            "wofür",
            "womit",
            "woran",
            "worauf",
        }
        de_v1 = {
            "ist",
            "sind",
            "war",
            "waren",
            "bist",
            "seid",
            "bin",
            "hat",
            "haben",
            "hatte",
            "hatten",
            "hast",
            "habt",
            "wird",
            "werden",
            "wurde",
            "wurden",
            "wirst",
            "kann",
            "können",
            "konnte",
            "konnten",
            "kannst",
            "könnt",
            "darf",
            "dürfen",
            "muss",
            "müssen",
            "musst",
            "soll",
            "sollen",
            "sollte",
            "sollten",
            "will",
            "wollen",
            "wollte",
            "wollten",
            "mag",
            "möchte",
            "möchten",
            "gibt",
            "geht",
            "kommt",
            "weißt",
            "wissen",
            "glaubst",
            "meinst",
            "siehst",
            "hörst",
            "kennst",
            "brauchst",
            "machst",
            "findest",
            "stimmt",
        }
        de_pron = {"du", "sie", "ihr", "wir", "er", "es", "man", "das", "dies", "der", "die", "ein", "eine", "jemand"}
        if w0 in de_wh or (w0 in de_v1 and w1 in de_pron):
            return True, "wh_or_inverted"
        return True, "rising_declarative"

    if lang == "fr":
        fr_wh = {
            "qui",
            "que",
            "quoi",
            "quel",
            "quelle",
            "quels",
            "quelles",
            "où",
            "quand",
            "comment",
            "pourquoi",
            "combien",
            "lequel",
            "laquelle",
            "lesquels",
            "lesquelles",
        }
        has_clitic_inv = any(
            suf in lower_raw
            for suf in ("-tu", "-vous", "-il", "-elle", "-ils", "-elles", "-on", "-ce", "-t-il", "-t-elle", "-t-on")
        )
        if w0 in fr_wh or "est-ce" in lower_raw or has_clitic_inv:
            return True, "wh_or_inverted"
        return True, "rising_declarative"

    if lang == "es":
        es_wh = {
            "qué",
            "quién",
            "quiénes",
            "cuál",
            "cuáles",
            "cuándo",
            "cuánto",
            "cuánta",
            "cuántos",
            "cuántas",
            "dónde",
            "adónde",
            "cómo",
        }
        if any(w in es_wh for w in words[:4]):
            return True, "wh_or_inverted"
        return True, "rising_declarative"

    if lang == "it":
        it_wh = {
            "chi",
            "che",
            "cosa",
            "quale",
            "quali",
            "quando",
            "dove",
            "dov'è",
            "come",
            "perché",
            "perche",
            "quanto",
            "quanta",
            "quanti",
            "quante",
        }
        if w0 in it_wh or (w0 in {"di", "a", "da", "in", "con", "su", "per"} and w1 in it_wh):
            return True, "wh_or_inverted"
        return True, "rising_declarative"

    if lang == "nl":
        nl_wh = {
            "wie",
            "wat",
            "waar",
            "waarheen",
            "waarom",
            "waardoor",
            "waarvoor",
            "waarmee",
            "wanneer",
            "hoe",
            "hoeveel",
            "welk",
            "welke",
        }
        nl_v1 = {
            "is",
            "zijn",
            "was",
            "waren",
            "ben",
            "bent",
            "heeft",
            "hebben",
            "heb",
            "hebt",
            "had",
            "hadden",
            "kan",
            "kunnen",
            "kun",
            "kunt",
            "kon",
            "zal",
            "zullen",
            "zou",
            "zouden",
            "wil",
            "willen",
            "wilt",
            "moet",
            "moeten",
            "mag",
            "mogen",
            "ga",
            "gaat",
            "gaan",
            "kom",
            "komt",
            "komen",
            "weet",
            "denk",
            "vind",
            "zie",
        }
        nl_pron = {"je", "jij", "u", "hij", "zij", "ze", "het", "we", "wij", "jullie", "er", "dat", "dit", "de", "een"}
        if w0 in nl_wh or (w0 in nl_v1 and w1 in nl_pron):
            return True, "wh_or_inverted"
        return True, "rising_declarative"

    return True, "wh_or_inverted"


# --- Audio, Acoustics & Preprocessor (Bit-Exact with src/asr/parakeet/frontend.cpp) -----------------------------


def slaney_filterbank_np() -> Any:
    import numpy as np

    sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / sp
    log_step = math.log(6.4) / 27.0

    def to_mel(hz: float) -> float:
        return min_log_mel + math.log(hz / min_log_hz) / log_step if hz >= min_log_hz else hz / sp

    def to_hz(m: float) -> float:
        return min_log_hz * math.exp(log_step * (m - min_log_mel)) if m >= min_log_mel else sp * m

    top = to_mel(8000.0)
    step = top / (MELS + 1)
    edges = np.array([to_hz(top if i == MELS + 1 else i * step) for i in range(MELS + 2)], dtype=np.float64)
    freqs = np.arange(BINS, dtype=np.float64) * (16000.0 / N_FFT)
    bank = np.zeros((MELS, BINS), dtype=np.float32)
    for m in range(MELS):
        lo, mid, hi = edges[m], edges[m + 1], edges[m + 2]
        rising = (freqs - lo) / (mid - lo)
        falling = (hi - freqs) / (hi - mid)
        w = np.maximum(0.0, np.minimum(rising, falling)).astype(np.float32).astype(np.float64)
        bank[m] = (w * (2.0 / (hi - lo))).astype(np.float32)
    return bank


def hann_window_np() -> Any:
    import numpy as np

    w = np.zeros(N_FFT, dtype=np.float32)
    idx = np.arange(WINDOW, dtype=np.float64)
    w[:WINDOW] = (0.5 - 0.5 * np.cos(2.0 * math.pi * idx / WINDOW)).astype(np.float32)
    return w


def frame_piece_samples(samples: Any) -> Any:
    """Applies ParakeetBackend::transcribe_words [1280 lead-in zeros | samples | up to 3840 tail zeros]."""
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = int(x.size)
    if n == 0:
        return np.zeros(LEAD_IN_SAMPLES + TAIL_OUT_SAMPLES, dtype=np.float32)
    check_z = min(n, TAIL_OUT_SAMPLES)
    trailing_zeros = 0
    while trailing_zeros < check_z and x[n - 1 - trailing_zeros] == 0.0:
        trailing_zeros += 1
    tail_pad = max(0, TAIL_OUT_SAMPLES - trailing_zeros)
    out = np.zeros(LEAD_IN_SAMPLES + n + tail_pad, dtype=np.float32)
    out[LEAD_IN_SAMPLES : LEAD_IN_SAMPLES + n] = x
    return out


def compute_mel_np(samples: Any, filterbank: Any, win: Any) -> Any:
    """Bit-exact Slaney log-mel [frames, 128] float32 matching audio.py & common.cpp (MagMode.L2)."""
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = int(x.size)
    pad = N_FFT // 2
    if n <= pad:
        raise ValueError(f"Audio clip length {n} <= pad {pad}")
    frames = (n + 2 * pad - WINDOW + HOP) // HOP
    total = max(n + 2 * pad, (frames - 1) * HOP + N_FFT)
    padded = np.zeros(total, dtype=np.float32)
    pre = np.empty(n, dtype=np.float32)
    pre[0] = x[0]
    pre[1:] = x[1:] - np.float32(PREEMPHASIS) * x[:-1]
    padded[: n + 2 * pad] = np.pad(pre, (pad, pad), mode="reflect")

    idx = np.arange(frames)[:, None] * HOP + np.arange(N_FFT)[None, :]
    framed = padded[idx] * win[None, :]
    spec = np.fft.rfft(framed, n=N_FFT, axis=-1)
    mag = (spec.real**2 + spec.imag**2).astype(np.float32)
    mel_raw = filterbank @ mag.T
    log_mel = np.log(mel_raw + np.float32(LOG_GUARD))
    mean = np.mean(log_mel, axis=1, keepdims=True, dtype=np.float32)
    dev = log_mel.astype(np.float64) - mean.astype(np.float64)
    std = np.sqrt(np.mean(dev * dev, axis=1, keepdims=True).astype(np.float32))
    inv_std = np.float32(1.0) / (std + np.float32(NORM_EPS))
    return ((log_mel - mean) * inv_std).T.astype(np.float32)


def pink_noise_np(rng: Any, n: int) -> Any:
    import numpy as np

    if n <= 0:
        return np.empty(0, dtype=np.float32)
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, 1.0 / RATE)
    scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
    pink = np.fft.irfft(np.fft.rfft(white) * scale, n=n)
    pink /= np.sqrt(np.mean(pink**2) + 1e-12)
    return pink.astype(np.float32)


def shoebox_rir_fast(rng: Any, rt60_s: float = 0.42, max_order: int = 4) -> Any:
    import numpy as np

    room = np.array([6.5, 5.2, 3.1], dtype=np.float64) * rng.uniform(0.8, 1.2, size=3)
    mic = np.array([rng.uniform(0.35, 0.65) * room[0], rng.uniform(0.35, 0.65) * room[1], rng.uniform(0.8, 1.3)])
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    dist_r = float(rng.uniform(0.45, 1.6))
    src = np.clip(
        np.array([mic[0] + dist_r * math.cos(angle), mic[1] + dist_r * math.sin(angle), rng.uniform(1.1, 1.65)]),
        0.25,
        room - 0.25,
    )
    direct = max(float(np.linalg.norm(src - mic)), 0.1)
    vol = float(room[0] * room[1] * room[2])
    surf = float(2.0 * (room[0] * room[1] + room[1] * room[2] + room[0] * room[2]))
    beta = math.exp(-0.1611 * vol / (surf * rt60_s))
    radius = max(2.0 * max_order * float(np.max(room)), direct)
    axes_pos = []
    axes_refl = []
    for axis in range(3):
        cells = int(math.ceil(radius / (2.0 * room[axis]))) + 1
        n = np.arange(-cells, cells + 1, dtype=np.float64)
        pos = np.concatenate([src[axis] + 2.0 * n * room[axis], -src[axis] + 2.0 * n * room[axis]])
        refl = np.concatenate([np.abs(2.0 * n), np.abs(2.0 * n - 1.0)])
        axes_pos.append(pos - mic[axis])
        axes_refl.append(refl)
    dist = np.sqrt(
        axes_pos[0][:, None, None] ** 2 + axes_pos[1][None, :, None] ** 2 + axes_pos[2][None, None, :] ** 2
    ).ravel()
    refl = (axes_refl[0][:, None, None] + axes_refl[1][None, :, None] + axes_refl[2][None, None, :]).ravel()
    keep = dist <= radius
    dist = dist[keep]
    refl = refl[keep]
    gain = np.power(beta, refl) * (direct / np.maximum(dist, 1e-3))
    delay = np.rint(dist * (RATE / 343.0)).astype(np.int64)
    n_out = int(delay.max()) + 4
    rir = np.bincount(delay, weights=gain, minlength=n_out).astype(np.float32)
    d0 = int(np.argmax(np.abs(rir) >= 0.5 * float(np.max(np.abs(rir)))))
    return rir[d0:]


def dish_clink_np(rng: Any) -> Any:
    import numpy as np

    modes = int(rng.integers(3, 7))
    freqs = rng.uniform(2000.0, 5800.0, size=modes)
    decays = rng.uniform(0.015, 0.045, size=modes)
    amps = rng.uniform(0.3, 1.0, size=modes)
    phases = rng.uniform(0.0, 2.0 * math.pi, size=modes)
    n = int(math.ceil(float(decays.max()) * RATE))
    t = np.arange(n, dtype=np.float64) / RATE
    env = np.power(10.0, -3.0 * t[None, :] / decays[:, None])
    y = np.sum(amps[:, None] * env * np.sin(2.0 * math.pi * freqs[:, None] * t[None, :] + phases[:, None]), axis=0)
    return (y / max(float(np.max(np.abs(y))), 1e-6)).astype(np.float32)


def apply_mems_mic_np(rng: Any, x: Any) -> Any:
    import numpy as np
    from scipy.signal import butter, iirpeak, lfilter, sosfilt

    hp_hz = float(rng.uniform(85.0, 135.0))
    sos_hp = butter(2, hp_hz / (0.5 * RATE), btype="highpass", output="sos")
    y = sosfilt(sos_hp, x).astype(np.float32)
    peak_hz = min(float(rng.uniform(3600.0, 5200.0)), 0.44 * RATE)
    b_pk, a_pk = iirpeak(peak_hz / (0.5 * RATE), Q=float(rng.uniform(1.8, 3.2)))
    gain = float(rng.uniform(0.18, 0.42))
    mixed = y + gain * lfilter(b_pk, a_pk, y).astype(np.float32)
    in_rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    out_rms = float(np.sqrt(np.mean(mixed * mixed) + 1e-12))
    if out_rms > 1e-9:
        mixed = mixed * (in_rms / out_rms)
    return np.clip(mixed, -0.98, 0.98).astype(np.float32)


def conditioned_live_window_np(x: Any, *, offset_nonzero: bool = False) -> Any:
    import numpy as np

    arr = np.asarray(x, dtype=np.float32).copy()
    n = int(arr.size)
    if offset_nonzero:
        n_in = min(n, int(round(15.0 * RATE / 1000.0)))
        if n_in > 0:
            idx = np.arange(n_in, dtype=np.float32)
            arr[:n_in] *= 0.5 * (1.0 - np.cos(math.pi * (idx + 0.5) / float(n_in)))
    n_out = min(n, int(round(25.0 * RATE / 1000.0)))
    if n_out > 0:
        idx = np.arange(n_out, dtype=np.float32)
        arr[n - n_out :] *= 0.5 * (1.0 + np.cos(math.pi * (idx + 0.5) / float(n_out)))
    return np.concatenate([arr, np.zeros(TAIL_OUT_SAMPLES, dtype=np.float32)]).astype(np.float32)


def active_span_np(x: Any) -> tuple[int, int]:
    import numpy as np

    frame = RATE // 100
    frames = int(x.size) // frame
    if frames == 0:
        return 0, int(x.size)
    lvl = np.sqrt(np.mean(np.square(x[: frames * frame].reshape(frames, frame), dtype=np.float64), axis=1))
    mx = float(lvl.max())
    if mx <= 0.0:
        return 0, int(x.size)
    loud = np.flatnonzero(lvl >= 0.05 * mx)
    return int(loud[0]) * frame, min(int(x.size), (int(loud[-1]) + 1) * frame)


def synthesize_nonspeech_clip(rng: Any, babble_pool: list[Any], idx: int) -> Any:
    import numpy as np
    from scipy.signal import butter, fftconvolve, sosfilt

    dur_s = float(rng.uniform(0.9, 3.8))
    n = int(round(dur_s * RATE))
    kind = idx % 6
    if kind == 0:
        sos = butter(3, [140.0, 1750.0], btype="bandpass", fs=RATE, output="sos")
        y = sosfilt(sos, rng.standard_normal(n)).astype(np.float32)
        env = np.sin(np.linspace(0.0, math.pi, n, dtype=np.float32)) ** 1.4
        y = y * env
        rms_db = float(rng.uniform(-36.0, -19.0))
        y *= (10.0 ** (rms_db / 20.0)) / max(float(np.sqrt(np.mean(y * y))), 1e-8)
    elif kind == 1:
        y = 0.002 * pink_noise_np(rng, n)
        for _ in range(int(rng.integers(1, 5))):
            clink = dish_clink_np(rng) * float(10.0 ** (rng.uniform(-22.0, -8.0) / 20.0))
            at = int(rng.integers(0, max(1, n - clink.size)))
            stop = min(n, at + clink.size)
            y[at:stop] += clink[: stop - at]
    elif kind == 2:
        t = np.arange(n, dtype=np.float32) / RATE
        f0 = 60.0 if (idx % 2 == 0) else 50.0
        hum = 0.5 * np.sin(2.0 * math.pi * f0 * t) + 0.25 * np.sin(4.0 * math.pi * f0 * t)
        y = (0.4 * hum + 0.6 * pink_noise_np(rng, n)).astype(np.float32)
        rms_db = float(rng.uniform(-46.0, -24.0))
        y *= (10.0 ** (rms_db / 20.0)) / max(float(np.sqrt(np.mean(y * y))), 1e-8)
    elif kind == 3:
        y = (rng.standard_normal(n) * (10.0 ** (-62.0 / 20.0))).astype(np.float32)
        for _ in range(int(rng.integers(1, 6))):
            blen = int(rng.integers(48, 320))
            t = np.arange(blen, dtype=np.float32) / RATE
            freq = float(rng.uniform(600.0, 2400.0))
            burst = np.sin(2.0 * math.pi * freq * t) * np.exp(-t / 0.006) * np.hanning(blen).astype(np.float32)
            peak = float(10.0 ** (rng.uniform(-26.0, -10.0) / 20.0))
            at = int(rng.integers(0, max(1, n - blen)))
            y[at : at + blen] += burst * (peak / max(float(np.max(np.abs(burst))), 1e-6))
    elif kind == 4 and len(babble_pool) >= 8:
        mix = np.zeros(n, dtype=np.float64)
        rir = shoebox_rir_fast(rng, rt60_s=0.65, max_order=4)
        for _ in range(12):
            c = babble_pool[int(rng.integers(len(babble_pool)))][::-1]
            st = int(rng.integers(max(1, c.size)))
            seg = np.resize(np.roll(c, -st), n)
            wet = fftconvolve(seg, rir, mode="full")[:n]
            mix += wet / max(float(np.sqrt(np.mean(wet * wet))), 1e-6)
        sos = butter(3, 950.0, btype="lowpass", fs=RATE, output="sos")
        y = sosfilt(sos, mix).astype(np.float32)
        rms_db = float(rng.uniform(-40.0, -28.0))
        y *= (10.0 ** (rms_db / 20.0)) / max(float(np.sqrt(np.mean(y * y))), 1e-8)
    else:
        rms_db = float(rng.uniform(-72.0, -55.0))
        y = pink_noise_np(rng, n) * float(10.0 ** (rms_db / 20.0))
    return frame_piece_samples(np.clip(y, -0.98, 0.98).astype(np.float32))


def augment_speech_pair(
    rng: Any,
    clean_clip: Any,
    babble_pool: list[Any],
    cond_roll: float,
) -> tuple[Any, Any, int | None]:
    import numpy as np
    from scipy.signal import butter, fftconvolve, sosfilt

    x = np.asarray(clean_clip, dtype=np.float32)
    n = int(x.size)

    if cond_roll < 0.25 and n >= int(1.0 * RATE):
        first, last = active_span_np(x)
        min_crop = min(n, max(int(0.72 * RATE), 1280 * 9))
        lo = max(min_crop, min(n, first + max((last - first) // 3, 1)))
        hi = max(lo, min(n, last))
        crop_len = int(rng.integers(lo, hi + 1)) if hi > lo else lo
        prefix = x[:crop_len].copy()
        if len(babble_pool) >= 4 and rng.random() < 0.45:
            snr_db = float(rng.uniform(6.0, 15.0))
            noise = np.zeros(crop_len, dtype=np.float64)
            for _ in range(6):
                b = babble_pool[int(rng.integers(len(babble_pool)))]
                st = int(rng.integers(max(1, b.size)))
                seg = np.resize(np.roll(b, -st), crop_len)
                noise += seg / max(float(np.sqrt(np.mean(seg * seg))), 1e-6)
            p_rms = max(float(np.sqrt(np.mean(prefix * prefix))), 1e-6)
            n_rms = max(float(np.sqrt(np.mean(noise * noise))), 1e-6)
            prefix = np.clip(
                prefix + noise.astype(np.float32) * (p_rms / (n_rms * (10.0 ** (snr_db / 20.0)))), -0.98, 0.98
            )
        if rng.random() < 0.35:
            prefix = apply_mems_mic_np(rng, prefix)
        cond_win = conditioned_live_window_np(prefix, offset_nonzero=bool(rng.integers(2)))
        student_framed = frame_piece_samples(cond_win)
        teacher_framed = frame_piece_samples(x)
        sup_frames = 1 + max(1, crop_len // 1280)
        return student_framed, teacher_framed, sup_frames

    if cond_roll < 0.47 and len(babble_pool) >= 6:
        rt60 = float(rng.uniform(0.25, 0.62))
        rir_t = shoebox_rir_fast(rng, rt60_s=rt60, max_order=4)
        wet_t = fftconvolve(x.astype(np.float64), rir_t.astype(np.float64), mode="full")[:n].astype(np.float32)
        t_rms = max(float(np.sqrt(np.mean(wet_t * wet_t))), 1e-6)
        voices = np.zeros(n, dtype=np.float64)
        rir_b = shoebox_rir_fast(rng, rt60_s=rt60, max_order=3)
        for _ in range(8):
            b = babble_pool[int(rng.integers(len(babble_pool)))]
            st = int(rng.integers(max(1, b.size)))
            seg = np.resize(np.roll(b, -st), n)
            wb = fftconvolve(seg.astype(np.float64), rir_b.astype(np.float64), mode="full")[:n]
            wb_rms = max(float(np.sqrt(np.mean(wb * wb))), 1e-6)
            voices += wb * (10.0 ** (rng.uniform(-3.0, 3.0) / 20.0) / wb_rms)
        v_rms = max(float(np.sqrt(np.mean(voices * voices))), 1e-6)
        for _ in range(int(rng.poisson(0.7 * n / RATE))):
            cl = dish_clink_np(rng).astype(np.float64) * (v_rms * (10.0 ** (rng.uniform(11.0, 18.0) / 20.0)))
            at = int(rng.integers(n))
            stop = min(n, at + cl.size)
            voices[at:stop] += cl[: stop - at]
        snr_db = float(rng.uniform(4.5, 14.0))
        room_rms = max(float(np.sqrt(np.mean(voices * voices))), 1e-6)
        mix = wet_t.astype(np.float64) + voices * (t_rms / (room_rms * (10.0 ** (snr_db / 20.0))))
        peak = float(np.max(np.abs(mix)))
        if peak > 0.98:
            mix *= 0.98 / peak
        s_clip = mix.astype(np.float32)
        if rng.random() < 0.4:
            s_clip = apply_mems_mic_np(rng, s_clip)
        return frame_piece_samples(s_clip), frame_piece_samples(x), None

    if cond_roll < 0.62:
        rir = shoebox_rir_fast(rng, rt60_s=float(rng.uniform(0.25, 0.68)), max_order=4)
        wet = fftconvolve(x.astype(np.float64), rir.astype(np.float64), mode="full")[:n].astype(np.float32)
        in_rms = max(float(np.sqrt(np.mean(x * x))), 1e-6)
        wet_rms = max(float(np.sqrt(np.mean(wet * wet))), 1e-6)
        s_clip = apply_mems_mic_np(rng, wet * (in_rms / wet_rms))
        return frame_piece_samples(s_clip), frame_piece_samples(x), None

    if cond_roll < 0.75:
        if rng.random() < 0.5:
            target_db = float(rng.uniform(-52.0, -38.0))
            cur_rms = max(float(np.sqrt(np.mean(x * x))), 1e-8)
            s_clip = (x * ((10.0 ** (target_db / 20.0)) / cur_rms)).astype(np.float32)
        else:
            mid = int(rng.uniform(0.35, 0.65) * n)
            env = np.ones(n, dtype=np.float32)
            env[mid:] = float(rng.uniform(0.12, 0.25))
            s_clip = (x * env + 0.0008 * pink_noise_np(rng, n)).astype(np.float32)
        if rng.random() < 0.4:
            sos = butter(2, [170.0, 5600.0], btype="bandpass", fs=RATE, output="sos")
            s_clip = sosfilt(sos, s_clip).astype(np.float32)
        return frame_piece_samples(np.clip(s_clip, -0.98, 0.98)), frame_piece_samples(x), None

    if cond_roll < 0.85:
        first, last = active_span_np(x)
        q = max((last - first) // 5, 1)
        max_on = int(0.14 * RATE)
        start = max(0, first + int(rng.integers(-max_on, min(max_on, q) + 1)))
        stop = min(n, last + int(rng.integers(-min(max_on, q), max_on + 1)))
        if stop - start >= int(0.8 * RATE):
            cropped = x[start:stop].copy()
            s_crop = apply_mems_mic_np(rng, cropped) if rng.random() < 0.5 else cropped
            return frame_piece_samples(s_crop), frame_piece_samples(cropped), None

    floor_amp = float(10.0 ** (rng.uniform(-66.0, -52.0) / 20.0))
    s_clip = np.clip(x + floor_amp * pink_noise_np(rng, n), -0.98, 0.98).astype(np.float32)
    return frame_piece_samples(s_clip), frame_piece_samples(x), None


# --- Outlier Sets, Head Gauge & Silicon LUT Helpers (Bit-Exact with export/parakeet_coreml.py) -------------------

LINEAR_OP_MODULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ff1_up", ("feed_forward1.linear1",)),
    ("ff1_down", ("feed_forward1.linear2",)),
    ("qkv", ("self_attn.linear_q", "self_attn.linear_k", "self_attn.linear_v")),
    ("att_out", ("self_attn.linear_out",)),
    ("pw1", ("conv.pointwise_conv1",)),
    ("pw2", ("conv.pointwise_conv2",)),
    ("ff2_up", ("feed_forward2.linear1",)),
    ("ff2_down", ("feed_forward2.linear2",)),
)

CPU_HEAD_PREFIXES = (
    "encoder.pre_encode.",
    "decoder.",
    "joint.pred.",
    "joint.joint_net.2.",
)


def is_ane_forced_fp16_linear(module_key: str) -> bool:
    m = re.match(r"^encoder\.layers\.(\d+)\.(.+)$", module_key)
    if m is None:
        return False
    idx = int(m.group(1))
    mod = m.group(2).removesuffix(".weight")
    if mod == "self_attn.linear_out":
        return idx <= 0
    if mod == "conv.pointwise_conv2":
        return idx <= 2
    return False


def q8_worst_row_rel_l2(w_f32: Any) -> float:
    import numpy as np

    w = np.asarray(w_f32, dtype=np.float32).reshape(w_f32.shape[0], -1)
    peaks = np.max(np.abs(w), axis=1)
    scales = (
        np.maximum(peaks / np.float32(Q8_INT8_MAX), np.float32(Q8_FP16_SCALE_FLOOR))
        .astype(np.float16)
        .astype(np.float32)
    )
    q = np.clip(np.rint(w * (np.float32(1.0) / scales)[:, None]), -Q8_INT8_MAX, Q8_INT8_MAX).astype(np.float64)
    w64 = w.astype(np.float64)
    diff = w64 - q * scales.astype(np.float64)[:, None]
    row_sq = np.sum(w64 * w64, axis=1)
    err_sq = np.sum(diff * diff, axis=1)
    mask = row_sq > Q8_ROW_ENERGY_FLOOR
    if not np.any(mask):
        return 0.0
    return float(np.max(np.sqrt(err_sq[mask] / row_sq[mask])))


def q4_group_uni_rel(w_f32: Any, group_size: int = 32) -> float:
    import numpy as np

    w = np.asarray(w_f32, dtype=np.float32).reshape(w_f32.shape[0], -1)
    out_c, in_c = w.shape
    ng = out_c // group_size
    if ng == 0:
        return 0.0
    g = w[: ng * group_size].reshape(ng, group_size, in_c)
    row_rms = np.sqrt(np.mean(g * g, axis=2))
    lo = np.min(g, axis=(1, 2), keepdims=True)
    hi = np.max(g, axis=(1, 2), keepdims=True)
    step = np.maximum((hi - lo) / 15.0, 1e-8)
    valid = row_rms > 1e-6
    if not np.any(valid):
        return 0.0
    return float(np.max(np.where(valid, (step[:, 0, 0:1] / 3.464) / np.maximum(row_rms, 1e-6), 0.0)))


def compute_hybrid_q4_outlier_sets(weights: dict[str, Any]) -> tuple[set[str], set[str]]:
    import numpy as np

    linear_ops_f32: dict[str, Any] = {}
    q8_outliers: set[str] = set()
    for i in range(LAYERS):
        p = f"encoder.layers.{i}."
        for suffix, modules in LINEAR_OP_MODULES:
            keys = [f"{p}{m}.weight" for m in modules]
            rows = [np.asarray(weights[k], dtype=np.float32).reshape(weights[k].shape[0], -1) for k in keys]
            mat = rows[0] if len(rows) == 1 else np.concatenate(rows, axis=0)
            is_mac = suffix in ("ff1_down", "ff2_down")
            linear_ops_f32[f"l{i}_{suffix}"] = mat * np.float32(LINEAR2_PRE_SCALE) if is_mac else mat
            if any(is_ane_forced_fp16_linear(f"{p}{m}") for m in modules):
                q8_outliers.add(f"l{i}_{suffix}")
    linear_ops_f32["enc"] = np.asarray(weights["joint.enc.weight"], dtype=np.float32)
    q8_outliers.update(name for name, w in linear_ops_f32.items() if q8_worst_row_rel_l2(w) > Q8_OUTLIER_REL_L2)
    protected = {
        f"l{i}_{suffix}"
        for i in range(LAYERS)
        for suffix, _ in LINEAR_OP_MODULES
        if i in Q4_HYBRID_PROTECTED_LAYERS or suffix not in Q4_HYBRID_MACARON_SUFFIXES
    } | {"enc"}
    q4_outliers = protected | {name for name, w in linear_ops_f32.items() if q4_group_uni_rel(w) > Q4_OUTLIER_UNI_REL}
    return q8_outliers, q4_outliers


def verify_punct_token_ids(pieces: Sequence[str]) -> dict[str, int]:
    """Asserts that Parakeet punctuation token IDs match the loaded vocabulary pieces."""
    n_pieces = len(pieces)
    for piece, tok_id in PUNCT_TOKEN_IDS.items():
        if tok_id < 0 or tok_id >= n_pieces:
            raise ValueError(
                f"Parakeet vocab too short for {piece!r}: expected token ID {tok_id} < len(pieces)={n_pieces}"
            )
        actual = pieces[tok_id]
        if actual != piece:
            actual_cp = f"U+{ord(actual[0]):04X}" if len(actual) == 1 else "multi-char"
            raise ValueError(
                f"Parakeet vocab mismatch for {piece!r}: expected pieces[{tok_id}] == {piece!r}, "
                f"got {actual!r} ({actual_cp})"
            )
    return dict(PUNCT_TOKEN_IDS)


def apply_hybrid_q4_gptq_head_gauge_np(
    weights: dict[str, Any],
    *,
    pieces: Sequence[str] | None = None,
) -> dict[str, Any]:
    import numpy as np

    tok_ids = verify_punct_token_ids(pieces) if pieces is not None else dict(PUNCT_TOKEN_IDS)
    out = {k: np.asarray(v, dtype=np.float32).copy() for k, v in weights.items() if k.startswith(CPU_HEAD_PREFIXES)}
    bias = out["joint.joint_net.2.bias"]
    weight = out["joint.joint_net.2.weight"]
    required_rows = max(VOCAB, *tok_ids.values()) + 1
    if bias.shape[0] < required_rows or weight.shape[0] < required_rows:
        raise ValueError(
            f"joint.joint_net.2 shape too small for Parakeet head gauge: "
            f"bias={bias.shape}, weight={weight.shape}, need >= {required_rows} rows"
        )
    s_pred = np.float32(math.exp(-0.06))
    out["joint.pred.weight"] *= s_pred
    out["joint.pred.bias"] *= s_pred
    bias[VOCAB] += np.float32(0.03)
    bias[tok_ids["."]] += np.float32(-0.15)
    bias[tok_ids[","]] += np.float32(-0.24)
    bias[tok_ids["?"]] += np.float32(0.20)
    weight[tok_ids["?"], :] *= np.float32(1.08)
    bias[tok_ids["!"]] += np.float32(0.10)
    return {k: v.astype(np.float16).astype(np.float32) for k, v in out.items()}


def fold_conformer_bn_np(
    gamma: Any, beta: Any, mean: Any, var: Any, dw_w: Any, eps: float = NORM_EPS
) -> tuple[Any, Any]:
    import numpy as np

    g = np.asarray(gamma, dtype=np.float32)
    b = np.asarray(beta, dtype=np.float32)
    m = np.asarray(mean, dtype=np.float32)
    v = np.asarray(var, dtype=np.float32)
    w = np.asarray(dw_w, dtype=np.float32)
    scale = g / np.sqrt(v + np.float32(eps))
    folded_w = w * scale.reshape(-1, *([1] * (w.ndim - 1)))
    folded_b = b - m * scale
    return folded_w, folded_b


def unfold_conformer_bn_np(
    folded_w_2d: Any,
    folded_b_1d: Any,
    gamma: Any,
    mean: Any,
    var: Any,
    orig_dw_shape: tuple[int, ...],
    eps: float = NORM_EPS,
) -> tuple[Any, Any]:
    import numpy as np

    g = np.asarray(gamma, dtype=np.float32)
    m = np.asarray(mean, dtype=np.float32)
    v = np.asarray(var, dtype=np.float32)
    scale = g / np.sqrt(v + np.float32(eps))
    safe_sc = np.where(np.abs(scale) > 1e-12, scale, np.float32(1.0))
    dw_unfolded = (np.asarray(folded_w_2d, dtype=np.float32) / safe_sc[:, None]).reshape(orig_dw_shape)
    bn_bias_unfolded = np.asarray(folded_b_1d, dtype=np.float32) + m * scale
    return dw_unfolded, bn_bias_unfolded


def load_or_build_luts_f32(lut_dir: Path | None) -> tuple[Any, Any, str]:
    import numpy as np

    def _extract(npz_obj: Any, key: str) -> Any:
        arr = np.asarray(npz_obj[key], dtype=np.uint16).reshape(-1)
        if arr.shape != (65536,):
            raise ValueError(f"Expected 65536-entry LUT for {key}, got {arr.shape}")
        if "x" in npz_obj:
            x_idx = np.asarray(npz_obj["x"], dtype=np.uint16).reshape(-1)
            if not np.array_equal(x_idx, np.arange(65536, dtype=np.uint16)):
                reord = np.empty(65536, dtype=np.uint16)
                reord[x_idx] = arr
                arr = reord
        f16 = arr.view(np.float16)
        return np.where(np.isfinite(f16), f16.astype(np.float32), np.float32(0.0))

    if lut_dir is not None:
        bundle = lut_dir / "ane_m4_luts.npz"
        if bundle.is_file():
            with np.load(bundle) as z:
                return _extract(z, "sigmoid"), _extract(z, "silu"), str(bundle)
        sig_p = lut_dir / "act_sigmoid.npz"
        silu_p = lut_dir / "act_silu.npz"
        if sig_p.is_file() and silu_p.is_file():
            with np.load(sig_p) as zs, np.load(silu_p) as zl:
                return _extract(zs, "standalone"), _extract(zl, "standalone"), str(lut_dir)

    x_u16 = np.arange(65536, dtype=np.uint16)
    x_f16 = x_u16.view(np.float16)
    fin = np.isfinite(x_f16)
    x_f32 = np.where(fin, x_f16.astype(np.float32), np.float32(0.0))
    sig = 1.0 / (1.0 + np.exp(-np.clip(x_f32, -40.0, 40.0)))
    silu = x_f32 * sig
    sig_f16 = np.where(fin, sig.astype(np.float16), np.float16(0.0)).astype(np.float32)
    silu_f16 = np.where(fin, silu.astype(np.float16), np.float16(0.0)).astype(np.float32)
    return sig_f16, silu_f16, "analytical_fp16"


# --- PyTorch H100 ANE-STE Student & Clean Teacher Modules -------------------------------------------------------


def build_torch_modules():
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def relative_positions_torch(t: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        inv_sqrt_d = np.float32(1.0 / math.sqrt(HEAD_DIM))
        step = -math.log(10000.0) / float(D_MODEL)
        inv_freq = np.exp(2.0 * np.arange(D_MODEL // 2, dtype=np.float64) * step).astype(np.float32)
        pos = (np.float32(t - 1) - np.arange(2 * t - 1, dtype=np.float32))[:, None]
        ang = pos * inv_freq[None, :]
        out = np.empty((1, 2 * t - 1, D_MODEL), dtype=np.float32)
        out[0, :, 0::2] = np.sin(ang) * inv_sqrt_d
        out[0, :, 1::2] = np.cos(ang) * inv_sqrt_d
        return torch.from_numpy(out).to(device=device, dtype=dtype)

    def rel_shift_torch(bd_full: torch.Tensor, t: int) -> torch.Tensor:
        b_sz = bd_full.shape[0]
        zero_col = torch.zeros((b_sz, HEADS, t, 1), device=bd_full.device, dtype=bd_full.dtype)
        bd_pad = torch.cat([zero_col, bd_full], dim=-1)
        bd_r1 = bd_pad.view(b_sz, HEADS, 2 * t, t)
        bd_s1 = bd_r1[:, :, 1:, :]
        bd_r2 = bd_s1.reshape(b_sz, HEADS, t, 2 * t - 1)
        return bd_r2[:, :, :, :t]

    def guarded_layer_norm_torch(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = LN_EPS_FP16
    ) -> torch.Tensor:
        peak = torch.amax(torch.abs(x), dim=-1, keepdim=True)
        scale = torch.clamp(peak * LN_PEAK_GUARD_SCALE, min=LN_PEAK_GUARD_FLOOR)
        x_in = x / scale
        mean = x_in.mean(dim=-1, keepdim=True)
        diff = x_in - mean
        var = (diff * diff).mean(dim=-1, keepdim=True)
        return diff * torch.rsqrt(var + eps) * weight + bias

    def plain_layer_norm_torch(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = NORM_EPS
    ) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        diff = x - mean
        var = (diff * diff).mean(dim=-1, keepdim=True)
        return diff * torch.rsqrt(var + eps) * weight + bias

    def ane_lut_ste_torch(x: torch.Tensor, lut_f32: torch.Tensor, exact_fn: Any) -> torch.Tensor:
        x_c = torch.clamp(x, -FP16_MAX, FP16_MAX)
        idx = x_c.to(torch.float16).view(torch.int16).to(torch.int32) & 0xFFFF
        y_lut = lut_f32[idx].to(x.dtype)
        y_exact = exact_fn(x)
        return y_lut.detach() + (y_exact - y_exact.detach())

    def ste_fp16(w: torch.Tensor) -> torch.Tensor:
        wq = torch.clamp(w, -FP16_MAX, FP16_MAX).to(torch.float16).to(w.dtype)
        return wq.detach() + (w - w.detach())

    def ste_q8_per_row_torch(w: torch.Tensor) -> torch.Tensor:
        peak = torch.amax(torch.abs(w), dim=1, keepdim=True)
        scale = torch.clamp(peak / Q8_INT8_MAX, min=Q8_FP16_SCALE_FLOOR).to(torch.float16).to(w.dtype)
        wq = torch.clamp(torch.round(w / scale), -Q8_INT8_MAX, Q8_INT8_MAX) * scale
        return wq.detach() + (w - w.detach())

    @torch.no_grad()
    def compute_kmeans_group32_centroids(w: torch.Tensor, group_size: int = 32, n_iter: int = 6) -> torch.Tensor:
        out_c, in_c = w.shape
        ng = out_c // group_size
        n_elems = group_size * in_c
        wg = w.detach().float().reshape(ng, n_elems)
        s, _ = torch.sort(wg, dim=1)
        p_sum = torch.cat([torch.zeros((ng, 1), device=w.device, dtype=torch.float32), torch.cumsum(s, dim=1)], dim=1)
        idx_init = torch.clamp(
            ((0.5 + torch.arange(16, device=w.device, dtype=torch.float32)) / 16.0 * n_elems).long(),
            0,
            n_elems - 1,
        )
        c = s[:, idx_init]
        zeros_b = torch.zeros((ng, 1), device=w.device, dtype=torch.int64)
        full_b = torch.full((ng, 1), n_elems, device=w.device, dtype=torch.int64)
        for _ in range(n_iter):
            mids = 0.5 * (c[:, :-1] + c[:, 1:])
            bounds_mid = torch.searchsorted(s, mids, right=True)
            bounds = torch.cat([zeros_b, bounds_mid, full_b], dim=1)
            pref = torch.gather(p_sum, 1, bounds)
            sums = pref[:, 1:] - pref[:, :-1]
            cnts = (bounds[:, 1:] - bounds[:, :-1]).float()
            c_new = torch.where(cnts > 0.0, sums / torch.clamp(cnts, min=1.0), c)
            c, _ = torch.sort(c_new, dim=1)
        return torch.clamp(c, -FP16_MAX, FP16_MAX).to(torch.float16).to(torch.float32)

    def ste_q4_kmeans_torch(w: torch.Tensor, cents: torch.Tensor | None, group_size: int = 32) -> torch.Tensor:
        out_c, in_c = w.shape
        ng = out_c // group_size
        if cents is None:
            wg = w.reshape(ng, group_size, in_c)
            mean = wg.mean(dim=(1, 2), keepdim=True)
            std = torch.sqrt(((wg - mean) ** 2).mean(dim=(1, 2), keepdim=True) + 1e-12)
            lo = torch.maximum(wg.amin(dim=(1, 2), keepdim=True), mean - 4.5 * std)
            hi = torch.minimum(wg.amax(dim=(1, 2), keepdim=True), mean + 4.5 * std)
            step = torch.clamp((hi - lo) / 15.0, min=1e-8)
            wq = (torch.clamp(torch.round((wg - lo) / step), 0.0, 15.0) * step + lo).reshape(out_c, in_c)
            return wq.detach() + (w - w.detach())
        with torch.no_grad():
            wg = w.detach().reshape(ng, group_size * in_c)
            mids = 0.5 * (cents[:, :-1] + cents[:, 1:])
            idx = torch.searchsorted(mids.contiguous(), wg.contiguous(), right=False)
            wq = torch.gather(cents, 1, idx).reshape(out_c, in_c).to(w.dtype)
        return wq + (w - w.detach())

    class TDTJointUtteranceLossFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            enc_frames: torch.Tensor,
            pred_states: torch.Tensor,
            joint_out_w: torch.Tensor,
            joint_out_b: torch.Tensor,
            targets_np: np.ndarray,
            normalize_by_frames: bool = True,
        ) -> torch.Tensor:
            t_len = int(enc_frames.shape[0])
            enc_f32 = enc_frames.detach().float()
            pred_f32 = pred_states.detach().float()
            pre_act = enc_f32[:, None, :] + pred_f32[None, :, :]
            relu_mask = (pre_act > 0.0).to(torch.float32)
            h = pre_act * relu_mask
            logits = F.linear(h, joint_out_w.float(), joint_out_b.float())
            logits_cpu = logits.cpu().numpy()
            v1 = VOCAB + 1
            nll, g_tok, g_dur = tdt_fb_cpp(
                logits_cpu[:, :, :v1],
                logits_cpu[:, :, v1:],
                targets_np,
                blank_id=BLANK_ID,
            )
            g_logits = torch.cat(
                [
                    torch.from_numpy(g_tok).to(device=enc_frames.device),
                    torch.from_numpy(g_dur).to(device=enc_frames.device),
                ],
                dim=-1,
            )
            scale = 1.0 / float(max(t_len, 1)) if normalize_by_frames else 1.0
            g_h = torch.matmul(g_logits, joint_out_w.float()) * relu_mask
            grad_enc = (g_h.sum(dim=1) * scale).to(enc_frames.dtype)
            ctx.save_for_backward(grad_enc)
            return torch.tensor(nll * scale, device=enc_frames.device, dtype=torch.float32)

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
            (grad_enc,) = ctx.saved_tensors
            return grad_enc * grad_output.to(grad_enc.dtype), None, None, None, None, None

    class SubsamplingStem(nn.Module):
        def __init__(self, weights: dict[str, np.ndarray]) -> None:
            super().__init__()
            for k, idx in enumerate((0, 2, 3, 5, 6)):
                w_np = np.transpose(
                    np.asarray(weights[f"encoder.pre_encode.conv.{idx}.weight"], dtype=np.float32), (0, 3, 1, 2)
                )
                b_np = np.asarray(weights[f"encoder.pre_encode.conv.{idx}.bias"], dtype=np.float32)
                self.register_buffer(f"w{k}", torch.from_numpy(np.ascontiguousarray(w_np)))
                self.register_buffer(f"b{k}", torch.from_numpy(np.ascontiguousarray(b_np)))

        @torch.no_grad()
        def forward(self, mel: torch.Tensor) -> torch.Tensor:
            x = mel.unsqueeze(1)
            x = F.relu(F.conv2d(x, self.w0, self.b0, stride=(2, 2), padding=(1, 1)))
            x = F.conv2d(x, self.w1, self.b1, stride=(2, 2), padding=(1, 1), groups=SUB_CHANNELS)
            x = F.relu(F.conv2d(x, self.w2, self.b2))
            x = F.conv2d(x, self.w3, self.b3, stride=(2, 2), padding=(1, 1), groups=SUB_CHANNELS)
            x = F.relu(F.conv2d(x, self.w4, self.b4))
            b_sz, c_out, t_sub, f_sub = x.shape
            return x.permute(0, 2, 1, 3).contiguous().view(b_sz, t_sub, c_out * f_sub)

    class ParakeetTorchTeacher(nn.Module):
        def __init__(self, weights: dict[str, np.ndarray]) -> None:
            super().__init__()
            self.stem = SubsamplingStem(weights)
            self.register_buffer(
                "sub_out_w", torch.from_numpy(np.asarray(weights["encoder.pre_encode.out.weight"], dtype=np.float32))
            )
            self.register_buffer(
                "sub_out_b", torch.from_numpy(np.asarray(weights["encoder.pre_encode.out.bias"], dtype=np.float32))
            )
            self.register_buffer(
                "joint_enc_w", torch.from_numpy(np.asarray(weights["joint.enc.weight"], dtype=np.float32))
            )
            self.register_buffer(
                "joint_enc_b", torch.from_numpy(np.asarray(weights["joint.enc.bias"], dtype=np.float32))
            )
            self.register_buffer(
                "joint_out_w", torch.from_numpy(np.asarray(weights["joint.joint_net.2.weight"], dtype=np.float32))
            )
            self.register_buffer(
                "joint_out_b", torch.from_numpy(np.asarray(weights["joint.joint_net.2.bias"], dtype=np.float32))
            )

            for i in range(LAYERS):
                p = f"encoder.layers.{i}."
                dw_w, dw_b = fold_conformer_bn_np(
                    weights[p + "conv.batch_norm.weight"],
                    weights[p + "conv.batch_norm.bias"],
                    weights[p + "conv.batch_norm.running_mean"],
                    weights[p + "conv.batch_norm.running_var"],
                    weights[p + "conv.depthwise_conv.weight"],
                )
                qkv = np.concatenate(
                    [
                        weights[p + "self_attn.linear_q.weight"],
                        weights[p + "self_attn.linear_k.weight"],
                        weights[p + "self_attn.linear_v.weight"],
                    ],
                    axis=0,
                ).astype(np.float32)
                bufs = {
                    "ff1_nw": weights[p + "norm_feed_forward1.weight"],
                    "ff1_nb": weights[p + "norm_feed_forward1.bias"],
                    "ff1_w1": weights[p + "feed_forward1.linear1.weight"],
                    "ff1_w2": np.asarray(weights[p + "feed_forward1.linear2.weight"], dtype=np.float32) * 0.5,
                    "att_nw": weights[p + "norm_self_att.weight"],
                    "att_nb": weights[p + "norm_self_att.bias"],
                    "qkv_w": qkv,
                    "att_out_w": weights[p + "self_attn.linear_out.weight"],
                    "pos_w": weights[p + "self_attn.linear_pos.weight"],
                    "pos_u": np.asarray(weights[p + "self_attn.pos_bias_u"], dtype=np.float32).reshape(HEADS, HEAD_DIM),
                    "pos_v": np.asarray(weights[p + "self_attn.pos_bias_v"], dtype=np.float32).reshape(HEADS, HEAD_DIM),
                    "conv_nw": weights[p + "norm_conv.weight"],
                    "conv_nb": weights[p + "norm_conv.bias"],
                    "pw1_w": np.asarray(weights[p + "conv.pointwise_conv1.weight"], dtype=np.float32).reshape(
                        2 * D_MODEL, D_MODEL
                    ),
                    "dw_w": dw_w.reshape(D_MODEL, 1, KERNEL),
                    "dw_b": dw_b,
                    "pw2_w": np.asarray(weights[p + "conv.pointwise_conv2.weight"], dtype=np.float32).reshape(
                        D_MODEL, D_MODEL
                    ),
                    "ff2_nw": weights[p + "norm_feed_forward2.weight"],
                    "ff2_nb": weights[p + "norm_feed_forward2.bias"],
                    "ff2_w1": weights[p + "feed_forward2.linear1.weight"],
                    "ff2_w2": np.asarray(weights[p + "feed_forward2.linear2.weight"], dtype=np.float32) * 0.5,
                    "out_nw": weights[p + "norm_out.weight"],
                    "out_nb": weights[p + "norm_out.bias"],
                }
                for bk, bv in bufs.items():
                    self.register_buffer(f"l{i}_{bk}", torch.from_numpy(np.ascontiguousarray(bv, dtype=np.float32)))

        @torch.no_grad()
        def forward_from_sub(
            self,
            sub_feat: torch.Tensor,
            valid_mask: torch.Tensor | None = None,
            attn_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = F.linear(sub_feat, self.sub_out_w, self.sub_out_b)
            b_sz, t_len, _ = x.shape
            pos = relative_positions_torch(t_len, x.device, x.dtype)
            vm3 = valid_mask.unsqueeze(-1) if valid_mask is not None else None
            for i in range(LAYERS):
                g = lambda name, _i=i: getattr(self, f"l{_i}_{name}")  # noqa: E731
                h1 = plain_layer_norm_torch(x, g("ff1_nw"), g("ff1_nb"))
                x = x + F.linear(F.silu(F.linear(h1, g("ff1_w1"))), g("ff1_w2"))

                ha = plain_layer_norm_torch(x, g("att_nw"), g("att_nb"))
                q_r, k_r, v_r = F.linear(ha, g("qkv_w")).chunk(3, dim=-1)
                q_r = q_r.view(b_sz, t_len, HEADS, HEAD_DIM)
                k = k_r.view(b_sz, t_len, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
                v = v_r.view(b_sz, t_len, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
                p_proj = F.linear(pos, g("pos_w")).view(1, 2 * t_len - 1, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
                q_u = (q_r + g("pos_u")).permute(0, 2, 1, 3)
                q_v = (q_r + g("pos_v")).permute(0, 2, 1, 3)
                ac = torch.matmul(q_u, k.transpose(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
                bd = rel_shift_torch(torch.matmul(q_v, p_proj.transpose(-2, -1)), t_len)
                scores = ac + bd if attn_mask is None else (ac + bd + attn_mask)
                o = torch.matmul(F.softmax(scores, dim=-1), v).permute(0, 2, 1, 3).reshape(b_sz, t_len, D_MODEL)
                x = x + F.linear(o, g("att_out_w"))

                hc = plain_layer_norm_torch(x, g("conv_nw"), g("conv_nb"))
                pa, pb = F.linear(hc, g("pw1_w")).chunk(2, dim=-1)
                glu = pa * torch.sigmoid(pb)
                if vm3 is not None:
                    glu = glu * vm3
                z = F.conv1d(glu.transpose(1, 2), g("dw_w"), g("dw_b"), padding=4, groups=D_MODEL).transpose(1, 2)
                x = x + F.linear(F.silu(z), g("pw2_w"))

                h2 = plain_layer_norm_torch(x, g("ff2_nw"), g("ff2_nb"))
                x = x + F.linear(F.silu(F.linear(h2, g("ff2_w1"))), g("ff2_w2"))
                x = plain_layer_norm_torch(x, g("out_nw"), g("out_nb"))

            enc = F.linear(x, self.joint_enc_w, self.joint_enc_b)
            return enc, x

    class ParakeetANEStudent(nn.Module):
        def __init__(
            self,
            weights: dict[str, np.ndarray],
            sig_lut_f32: np.ndarray,
            silu_lut_f32: np.ndarray,
            q8_outliers: set[str],
            q4_outliers: set[str],
            *,
            train_sub_out: bool = False,
        ) -> None:
            super().__init__()
            self.q8_outliers = set(q8_outliers)
            self.q4_outliers = set(q4_outliers)
            self.register_buffer("sig_lut", torch.from_numpy(np.ascontiguousarray(sig_lut_f32, dtype=np.float32)))
            self.register_buffer("silu_lut", torch.from_numpy(np.ascontiguousarray(silu_lut_f32, dtype=np.float32)))

            sub_w = torch.from_numpy(np.ascontiguousarray(weights["encoder.pre_encode.out.weight"], dtype=np.float32))
            sub_b = torch.from_numpy(np.ascontiguousarray(weights["encoder.pre_encode.out.bias"], dtype=np.float32))
            if train_sub_out:
                self.sub_out_w = nn.Parameter(sub_w)
                self.sub_out_b = nn.Parameter(sub_b)
            else:
                self.register_buffer("sub_out_w", sub_w)
                self.register_buffer("sub_out_b", sub_b)

            self.joint_enc_w = nn.Parameter(
                torch.from_numpy(np.ascontiguousarray(weights["joint.enc.weight"], dtype=np.float32))
            )
            self.joint_enc_b = nn.Parameter(
                torch.from_numpy(np.ascontiguousarray(weights["joint.enc.bias"], dtype=np.float32))
            )

            self.layers = nn.ModuleList()
            for i in range(LAYERS):
                p = f"encoder.layers.{i}."
                dw_w, dw_b = fold_conformer_bn_np(
                    weights[p + "conv.batch_norm.weight"],
                    weights[p + "conv.batch_norm.bias"],
                    weights[p + "conv.batch_norm.running_mean"],
                    weights[p + "conv.batch_norm.running_var"],
                    weights[p + "conv.depthwise_conv.weight"],
                )
                qkv = np.concatenate(
                    [
                        weights[p + "self_attn.linear_q.weight"],
                        weights[p + "self_attn.linear_k.weight"],
                        weights[p + "self_attn.linear_v.weight"],
                    ],
                    axis=0,
                ).astype(np.float32)
                blk = nn.ParameterDict(
                    {
                        "ff1_nw": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(weights[p + "norm_feed_forward1.weight"], dtype=np.float32)
                            )
                        ),
                        "ff1_nb": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(weights[p + "norm_feed_forward1.bias"], dtype=np.float32)
                            )
                        ),
                        "ff1_w1": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(weights[p + "feed_forward1.linear1.weight"], dtype=np.float32)
                            )
                        ),
                        "ff1_w2": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(
                                    np.asarray(weights[p + "feed_forward1.linear2.weight"], dtype=np.float32) * 0.5
                                )
                            )
                        ),
                        "att_nw": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(weights[p + "norm_self_att.weight"], dtype=np.float32)
                            )
                        ),
                        "att_nb": nn.Parameter(
                            torch.from_numpy(np.ascontiguousarray(weights[p + "norm_self_att.bias"], dtype=np.float32))
                        ),
                        "qkv_w": nn.Parameter(torch.from_numpy(np.ascontiguousarray(qkv))),
                        "att_out_w": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(weights[p + "self_attn.linear_out.weight"], dtype=np.float32)
                            )
                        ),
                        "pos_w": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(weights[p + "self_attn.linear_pos.weight"], dtype=np.float32)
                            )
                        ),
                        "pos_u": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(weights[p + "self_attn.pos_bias_u"], dtype=np.float32).reshape(
                                    HEADS, HEAD_DIM
                                )
                            )
                        ),
                        "pos_v": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(weights[p + "self_attn.pos_bias_v"], dtype=np.float32).reshape(
                                    HEADS, HEAD_DIM
                                )
                            )
                        ),
                        "conv_nw": nn.Parameter(
                            torch.from_numpy(np.ascontiguousarray(weights[p + "norm_conv.weight"], dtype=np.float32))
                        ),
                        "conv_nb": nn.Parameter(
                            torch.from_numpy(np.ascontiguousarray(weights[p + "norm_conv.bias"], dtype=np.float32))
                        ),
                        "pw1_w": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(
                                    weights[p + "conv.pointwise_conv1.weight"], dtype=np.float32
                                ).reshape(2 * D_MODEL, D_MODEL)
                            )
                        ),
                        "dw_w": nn.Parameter(
                            torch.from_numpy(np.ascontiguousarray(dw_w.reshape(D_MODEL, KERNEL), dtype=np.float32))
                        ),
                        "dw_b": nn.Parameter(torch.from_numpy(np.ascontiguousarray(dw_b, dtype=np.float32))),
                        "pw2_w": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(
                                    weights[p + "conv.pointwise_conv2.weight"], dtype=np.float32
                                ).reshape(D_MODEL, D_MODEL)
                            )
                        ),
                        "ff2_nw": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(weights[p + "norm_feed_forward2.weight"], dtype=np.float32)
                            )
                        ),
                        "ff2_nb": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(weights[p + "norm_feed_forward2.bias"], dtype=np.float32)
                            )
                        ),
                        "ff2_w1": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(weights[p + "feed_forward2.linear1.weight"], dtype=np.float32)
                            )
                        ),
                        "ff2_w2": nn.Parameter(
                            torch.from_numpy(
                                np.ascontiguousarray(
                                    np.asarray(weights[p + "feed_forward2.linear2.weight"], dtype=np.float32) * 0.5
                                )
                            )
                        ),
                        "out_nw": nn.Parameter(
                            torch.from_numpy(np.ascontiguousarray(weights[p + "norm_out.weight"], dtype=np.float32))
                        ),
                        "out_nb": nn.Parameter(
                            torch.from_numpy(np.ascontiguousarray(weights[p + "norm_out.bias"], dtype=np.float32))
                        ),
                    }
                )
                self.layers.append(blk)

            self.q4_centroids: dict[str, torch.Tensor] = {}

        @torch.no_grad()
        def refresh_q4_centroids(self) -> None:
            op_map = {
                "ff1_up": "ff1_w1",
                "ff1_down": "ff1_w2",
                "qkv": "qkv_w",
                "att_out": "att_out_w",
                "pw1": "pw1_w",
                "pw2": "pw2_w",
                "ff2_up": "ff2_w1",
                "ff2_down": "ff2_w2",
            }
            for i in range(LAYERS):
                blk = self.layers[i]
                for suf, pkey in op_map.items():
                    op_name = f"l{i}_{suf}"
                    if op_name in self.q8_outliers or op_name in self.q4_outliers:
                        continue
                    self.q4_centroids[op_name] = compute_kmeans_group32_centroids(blk[pkey], group_size=32, n_iter=6)

        def _quant_w(self, op_name: str, w: torch.Tensor, use_ste: bool) -> torch.Tensor:
            if not use_ste:
                return w
            if op_name in self.q8_outliers:
                return ste_fp16(w)
            if op_name in self.q4_outliers:
                return ste_q8_per_row_torch(w)
            return ste_q4_kmeans_torch(w, self.q4_centroids.get(op_name), group_size=32)

        def forward(
            self,
            sub_feat: torch.Tensor,
            *,
            valid_mask: torch.Tensor | None = None,
            attn_mask: torch.Tensor | None = None,
            right_context_frames: int | None = None,
            use_ste: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x = F.linear(sub_feat, ste_fp16(self.sub_out_w) if use_ste else self.sub_out_w, self.sub_out_b)
            b_sz, t_len, _ = x.shape
            pos = relative_positions_torch(t_len, x.device, x.dtype)
            vm3 = valid_mask.unsqueeze(-1) if valid_mask is not None else None

            eff_attn_mask = attn_mask
            if right_context_frames is not None:
                idx = torch.arange(t_len, device=x.device)
                rc_block = (idx[None, :] - idx[:, None]) > int(right_context_frames)
                rc_mask = torch.where(
                    rc_block,
                    torch.tensor(-1e4, device=x.device, dtype=x.dtype),
                    torch.tensor(0.0, device=x.device, dtype=x.dtype),
                )[None, None, :, :]
                eff_attn_mask = rc_mask if eff_attn_mask is None else (eff_attn_mask + rc_mask)

            pad_half = (KERNEL - 1) // 2
            max_k = (
                KERNEL
                if right_context_frames is None
                else min(KERNEL, pad_half + 1 + max(0, int(right_context_frames)))
            )
            if max_k < KERNEL:
                tap_mask = torch.zeros((1, 1, KERNEL), device=x.device, dtype=x.dtype)
                tap_mask[:, :, :max_k] = 1.0
            else:
                tap_mask = None

            for i in range(LAYERS):
                blk = self.layers[i]
                h1 = guarded_layer_norm_torch(x, blk["ff1_nw"], blk["ff1_nb"])
                ff1_up = F.linear(h1, self._quant_w(f"l{i}_ff1_up", blk["ff1_w1"], use_ste))
                ff1_act = ane_lut_ste_torch(ff1_up, self.silu_lut, F.silu) if use_ste else F.silu(ff1_up)
                x = x + F.linear(ff1_act, self._quant_w(f"l{i}_ff1_down", blk["ff1_w2"], use_ste))

                ha = guarded_layer_norm_torch(x, blk["att_nw"], blk["att_nb"])
                q_r, k_r, v_r = F.linear(ha, self._quant_w(f"l{i}_qkv", blk["qkv_w"], use_ste)).chunk(3, dim=-1)
                q_r = q_r.view(b_sz, t_len, HEADS, HEAD_DIM)
                k = k_r.view(b_sz, t_len, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
                v = v_r.view(b_sz, t_len, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
                pos_w = ste_fp16(blk["pos_w"]) if use_ste else blk["pos_w"]
                p_proj = F.linear(pos, pos_w).view(1, 2 * t_len - 1, HEADS, HEAD_DIM).permute(0, 2, 1, 3)
                q_u = (q_r + blk["pos_u"]).permute(0, 2, 1, 3)
                q_v = (q_r + blk["pos_v"]).permute(0, 2, 1, 3)
                ac = torch.matmul(q_u, k.transpose(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
                bd = rel_shift_torch(torch.matmul(q_v, p_proj.transpose(-2, -1)), t_len)
                scores = ac + bd if eff_attn_mask is None else (ac + bd + eff_attn_mask)
                o = torch.matmul(F.softmax(scores, dim=-1), v).permute(0, 2, 1, 3).reshape(b_sz, t_len, D_MODEL)
                x = x + F.linear(o, self._quant_w(f"l{i}_att_out", blk["att_out_w"], use_ste))

                hc = guarded_layer_norm_torch(x, blk["conv_nw"], blk["conv_nb"])
                pa, pb = F.linear(hc, self._quant_w(f"l{i}_pw1", blk["pw1_w"], use_ste)).chunk(2, dim=-1)
                gate = ane_lut_ste_torch(pb, self.sig_lut, torch.sigmoid) if use_ste else torch.sigmoid(pb)
                glu = pa * gate
                if vm3 is not None:
                    glu = glu * vm3
                dw_w = (ste_fp16(blk["dw_w"]) if use_ste else blk["dw_w"]).unsqueeze(1)
                if tap_mask is not None:
                    dw_w = dw_w * tap_mask
                dw_b = ste_fp16(blk["dw_b"]) if use_ste else blk["dw_b"]
                z = F.conv1d(glu.transpose(1, 2), dw_w, dw_b, padding=pad_half, groups=D_MODEL).transpose(1, 2)
                z_act = ane_lut_ste_torch(z, self.silu_lut, F.silu) if use_ste else F.silu(z)
                x = x + F.linear(z_act, self._quant_w(f"l{i}_pw2", blk["pw2_w"], use_ste))

                h2 = guarded_layer_norm_torch(x, blk["ff2_nw"], blk["ff2_nb"])
                ff2_up = F.linear(h2, self._quant_w(f"l{i}_ff2_up", blk["ff2_w1"], use_ste))
                ff2_act = ane_lut_ste_torch(ff2_up, self.silu_lut, F.silu) if use_ste else F.silu(ff2_up)
                x = x + F.linear(ff2_act, self._quant_w(f"l{i}_ff2_down", blk["ff2_w2"], use_ste))

                x = guarded_layer_norm_torch(x, blk["out_nw"], blk["out_nb"])

            enc = F.linear(
                x,
                self._quant_w("enc", self.joint_enc_w, use_ste),
                ste_fp16(self.joint_enc_b) if use_ste else self.joint_enc_b,
            )
            return enc, x

        @torch.no_grad()
        def export_to_safetensors_dict(self, base_weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            out = {k: np.array(v, copy=True) for k, v in base_weights.items()}
            out["encoder.pre_encode.out.weight"] = self.sub_out_w.detach().cpu().float().numpy()
            out["encoder.pre_encode.out.bias"] = self.sub_out_b.detach().cpu().float().numpy()
            out["joint.enc.weight"] = self.joint_enc_w.detach().cpu().float().numpy()
            out["joint.enc.bias"] = self.joint_enc_b.detach().cpu().float().numpy()

            unfold_mac = np.float32(1.0 / LINEAR2_PRE_SCALE)
            for i in range(LAYERS):
                p = f"encoder.layers.{i}."
                blk = self.layers[i]
                out[p + "norm_feed_forward1.weight"] = blk["ff1_nw"].detach().cpu().float().numpy()
                out[p + "norm_feed_forward1.bias"] = blk["ff1_nb"].detach().cpu().float().numpy()
                out[p + "feed_forward1.linear1.weight"] = blk["ff1_w1"].detach().cpu().float().numpy()
                out[p + "feed_forward1.linear2.weight"] = blk["ff1_w2"].detach().cpu().float().numpy() * unfold_mac
                out[p + "norm_self_att.weight"] = blk["att_nw"].detach().cpu().float().numpy()
                out[p + "norm_self_att.bias"] = blk["att_nb"].detach().cpu().float().numpy()
                qkv = blk["qkv_w"].detach().cpu().float().numpy()
                out[p + "self_attn.linear_q.weight"] = qkv[0:D_MODEL].copy()
                out[p + "self_attn.linear_k.weight"] = qkv[D_MODEL : 2 * D_MODEL].copy()
                out[p + "self_attn.linear_v.weight"] = qkv[2 * D_MODEL : 3 * D_MODEL].copy()
                out[p + "self_attn.linear_out.weight"] = blk["att_out_w"].detach().cpu().float().numpy()
                out[p + "self_attn.linear_pos.weight"] = blk["pos_w"].detach().cpu().float().numpy()
                out[p + "self_attn.pos_bias_u"] = (
                    blk["pos_u"].detach().cpu().float().numpy().reshape(out[p + "self_attn.pos_bias_u"].shape)
                )
                out[p + "self_attn.pos_bias_v"] = (
                    blk["pos_v"].detach().cpu().float().numpy().reshape(out[p + "self_attn.pos_bias_v"].shape)
                )
                out[p + "norm_conv.weight"] = blk["conv_nw"].detach().cpu().float().numpy()
                out[p + "norm_conv.bias"] = blk["conv_nb"].detach().cpu().float().numpy()
                pw1_k = p + "conv.pointwise_conv1.weight"
                pw2_k = p + "conv.pointwise_conv2.weight"
                out[pw1_k] = blk["pw1_w"].detach().cpu().float().numpy().reshape(out[pw1_k].shape)
                out[pw2_k] = blk["pw2_w"].detach().cpu().float().numpy().reshape(out[pw2_k].shape)
                dw_k = p + "conv.depthwise_conv.weight"
                dw_unfolded, bn_b_unfolded = unfold_conformer_bn_np(
                    blk["dw_w"].detach().cpu().float().numpy(),
                    blk["dw_b"].detach().cpu().float().numpy(),
                    out[p + "conv.batch_norm.weight"],
                    out[p + "conv.batch_norm.running_mean"],
                    out[p + "conv.batch_norm.running_var"],
                    out[dw_k].shape,
                )
                out[dw_k] = dw_unfolded
                out[p + "conv.batch_norm.bias"] = bn_b_unfolded
                out[p + "norm_feed_forward2.weight"] = blk["ff2_nw"].detach().cpu().float().numpy()
                out[p + "norm_feed_forward2.bias"] = blk["ff2_nb"].detach().cpu().float().numpy()
                out[p + "feed_forward2.linear1.weight"] = blk["ff2_w1"].detach().cpu().float().numpy()
                out[p + "feed_forward2.linear2.weight"] = blk["ff2_w2"].detach().cpu().float().numpy() * unfold_mac
                out[p + "norm_out.weight"] = blk["out_nw"].detach().cpu().float().numpy()
                out[p + "norm_out.bias"] = blk["out_nb"].detach().cpu().float().numpy()
            return out

    return {
        "TDTJointUtteranceLossFn": TDTJointUtteranceLossFn,
        "SubsamplingStem": SubsamplingStem,
        "ParakeetTorchTeacher": ParakeetTorchTeacher,
        "ParakeetANEStudent": ParakeetANEStudent,
        "ane_lut_ste_torch": ane_lut_ste_torch,
        "guarded_layer_norm_torch": guarded_layer_norm_torch,
        "compute_kmeans_group32_centroids": compute_kmeans_group32_centroids,
        "ste_q4_kmeans_torch": ste_q4_kmeans_torch,
    }


def lstm_pred_step_np(
    inp: Any,
    h_state: Any,
    c_state: Any,
    wx_list: list[Any],
    wh_list: list[Any],
    b_list: list[Any],
    pred_w: Any,
    pred_b: Any,
) -> tuple[Any, Any, Any]:
    import numpy as np

    x = inp
    h_new = np.empty_like(h_state)
    c_new = np.empty_like(c_state)
    for layer in range(2):
        gates = wx_list[layer] @ x + wh_list[layer] @ h_state[layer] + b_list[layer]
        i_g = 1.0 / (1.0 + np.exp(-np.clip(gates[0:PRED_DIM], -50.0, 50.0)))
        f_g = 1.0 / (1.0 + np.exp(-np.clip(gates[PRED_DIM : 2 * PRED_DIM], -50.0, 50.0)))
        g_g = np.tanh(gates[2 * PRED_DIM : 3 * PRED_DIM])
        o_g = 1.0 / (1.0 + np.exp(-np.clip(gates[3 * PRED_DIM : 4 * PRED_DIM], -50.0, 50.0)))
        c_l = f_g * c_state[layer] + i_g * g_g
        h_l = o_g * np.tanh(c_l)
        c_new[layer] = c_l
        h_new[layer] = h_l
        x = h_l
    return pred_w @ x + pred_b, h_new, c_new


def build_predictor_runner(head_weights: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    return {
        "embed_w": np.ascontiguousarray(head_weights["decoder.prediction.embed.weight"], dtype=np.float32),
        "wx": [
            np.ascontiguousarray(head_weights[f"decoder.prediction.dec_rnn.lstm.{i}.Wx"], dtype=np.float32)
            for i in range(2)
        ],
        "wh": [
            np.ascontiguousarray(head_weights[f"decoder.prediction.dec_rnn.lstm.{i}.Wh"], dtype=np.float32)
            for i in range(2)
        ],
        "b": [
            np.ascontiguousarray(head_weights[f"decoder.prediction.dec_rnn.lstm.{i}.bias"], dtype=np.float32)
            for i in range(2)
        ],
        "pred_w": np.ascontiguousarray(head_weights["joint.pred.weight"], dtype=np.float32),
        "pred_b": np.ascontiguousarray(head_weights["joint.pred.bias"], dtype=np.float32),
        "out_w": np.ascontiguousarray(head_weights["joint.joint_net.2.weight"], dtype=np.float32),
        "out_b": np.ascontiguousarray(head_weights["joint.joint_net.2.bias"], dtype=np.float32),
    }


def compute_pred_states_for_tokens(pred_runner: dict[str, Any], token_ids: Any) -> Any:
    import numpy as np

    y = np.asarray(token_ids, dtype=np.int32).reshape(-1)
    d_dim = int(pred_runner["pred_b"].shape[0])
    h_s = np.zeros((2, d_dim), dtype=np.float32)
    c_s = np.zeros((2, d_dim), dtype=np.float32)
    p0, h_s, c_s = lstm_pred_step_np(
        np.zeros(d_dim, dtype=np.float32),
        h_s,
        c_s,
        pred_runner["wx"],
        pred_runner["wh"],
        pred_runner["b"],
        pred_runner["pred_w"],
        pred_runner["pred_b"],
    )
    states = [p0]
    embed_w = pred_runner["embed_w"]
    for tok_id in y:
        pk, h_s, c_s = lstm_pred_step_np(
            embed_w[int(tok_id)],
            h_s,
            c_s,
            pred_runner["wx"],
            pred_runner["wh"],
            pred_runner["b"],
            pred_runner["pred_w"],
            pred_runner["pred_b"],
        )
        states.append(pk)
    return np.stack(states, axis=0).astype(np.float32)


def greedy_tdt_decode_np(enc_proj_2d: Any, pred_runner: dict[str, Any]) -> list[int]:
    _, _, _, toks = greedy_tdt_trajectory_cpp(enc_proj_2d, pred_runner)
    return toks


def edit_distance_seq(a: list[int], b: list[int]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


# --- Self-Verification Suite (Gate 0 & Gate 1) -------------------------------------------------------------------


def run_self_tests() -> None:
    """Verifies C++ OpenMP TDT forward-backward + C++ greedy TDT trajectory + PyTorch LUT/BN/STE invariants."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(20261208)

    # 1. Exact NumPy TDT forward-backward parity on U > 0 and U = 0
    def _lse_last(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1, keepdims=True)
        return m + np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True))

    def _ref_tdt_np(
        tok: np.ndarray, dur: np.ndarray, y: np.ndarray, blank_id: int
    ) -> tuple[float, np.ndarray, np.ndarray]:
        tok64 = tok.astype(np.float64)
        dur64 = dur.astype(np.float64)
        t_l, u1, _ = tok64.shape
        u_l = int(y.size)
        log_p_tok = tok64 - _lse_last(tok64)
        p_tok = np.exp(log_p_tok)
        log_p_blank = log_p_tok[:, :, blank_id]
        u_idx = np.arange(u_l, dtype=np.int64)
        log_p_y = log_p_tok[:, :u_l, :][:, u_idx, y] if u_l > 0 else np.zeros((t_l, 0), dtype=np.float64)
        log_p_dur = dur64 - _lse_last(dur64)
        p_dur = np.exp(log_p_dur)
        dur_pos = dur64[:, :, 1:]
        log_p_dur_pos = dur_pos - _lse_last(dur_pos)
        p_dur_pos = np.exp(log_p_dur_pos)
        alpha = np.full((t_l + 1, u1), -1e30, dtype=np.float64)
        alpha[0, 0] = 0.0
        for t in range(t_l):
            for u in range(u_l):
                alpha[t, u + 1] = float(np.logaddexp(alpha[t, u + 1], alpha[t, u] + log_p_y[t, u] + log_p_dur[t, u, 0]))
            for dp in range(1, 5):
                tn = min(t_l, t + dp)
                alpha[tn, :] = np.logaddexp(alpha[tn, :], alpha[t, :] + log_p_blank[t, :] + log_p_dur_pos[t, :, dp - 1])
                if u_l > 0:
                    alpha[tn, 1:] = np.logaddexp(alpha[tn, 1:], alpha[t, :u_l] + log_p_y[t, :] + log_p_dur[t, :u_l, dp])
        beta = np.full((t_l + 1, u1), -1e30, dtype=np.float64)
        beta[t_l, u_l] = 0.0
        for t in range(t_l - 1, -1, -1):
            for dp in range(1, 5):
                tn = min(t_l, t + dp)
                beta[t, :] = np.logaddexp(beta[t, :], log_p_blank[t, :] + log_p_dur_pos[t, :, dp - 1] + beta[tn, :])
                if u_l > 0:
                    beta[t, :u_l] = np.logaddexp(beta[t, :u_l], log_p_y[t, :] + log_p_dur[t, :u_l, dp] + beta[tn, 1:])
            for u in range(u_l - 1, -1, -1):
                beta[t, u] = float(np.logaddexp(beta[t, u], log_p_y[t, u] + log_p_dur[t, u, 0] + beta[t, u + 1]))
        log_z = float(alpha[t_l, u_l])
        gb = np.zeros((t_l, u1, 4), dtype=np.float64)
        gl = np.zeros((t_l, u1, 5), dtype=np.float64)
        for t in range(t_l):
            if u_l > 0:
                gl[t, :u_l, 0] = np.exp(
                    np.minimum(alpha[t, :u_l] + log_p_y[t, :] + log_p_dur[t, :u_l, 0] + beta[t, 1:] - log_z, 0.0)
                )
            for dp in range(1, 5):
                tn = min(t_l, t + dp)
                gb[t, :, dp - 1] = np.exp(
                    np.minimum(alpha[t, :] + log_p_blank[t, :] + log_p_dur_pos[t, :, dp - 1] + beta[tn, :] - log_z, 0.0)
                )
                if u_l > 0:
                    gl[t, :u_l, dp] = np.exp(
                        np.minimum(alpha[t, :u_l] + log_p_y[t, :] + log_p_dur[t, :u_l, dp] + beta[tn, 1:] - log_z, 0.0)
                    )
        occ_b = np.sum(gb, axis=-1)
        occ_l = np.sum(gl, axis=-1)
        gt = (occ_b + occ_l)[:, :, None] * p_tok
        gt[:, :, blank_id] -= occ_b
        if u_l > 0:
            gt[:, u_idx, y] -= occ_l[:, :u_l]
        gd = occ_l[:, :, None] * p_dur - gl
        gd[:, :, 1:] += occ_b[:, :, None] * p_dur_pos - gb
        return -log_z, gt.astype(np.float32), gd.astype(np.float32)

    for u_case, y_arr in (
        ("U=5", np.array([3, 14, 7, 29, 41], dtype=np.int32)),
        ("U=0", np.empty((0,), dtype=np.int32)),
    ):
        t_test = 13
        v1_test = 65
        blank_test = 64
        tok_in = rng.standard_normal((t_test, y_arr.size + 1, v1_test)).astype(np.float32)
        dur_in = rng.standard_normal((t_test, y_arr.size + 1, 5)).astype(np.float32)
        nll_cpp, gt_cpp, gd_cpp = tdt_fb_cpp(tok_in, dur_in, y_arr, blank_id=blank_test)
        nll_ref, gt_ref, gd_ref = _ref_tdt_np(tok_in, dur_in, y_arr, blank_test)
        assert abs(nll_cpp - nll_ref) < 1e-6, f"{u_case}: NLL diff {abs(nll_cpp - nll_ref)}"
        assert float(np.max(np.abs(gt_cpp - gt_ref))) < 1e-6, f"{u_case}: grad_tok diff"
        assert float(np.max(np.abs(gd_cpp - gd_ref))) < 1e-6, f"{u_case}: grad_dur diff"

    # 2. C++ OpenMP greedy TDT trajectory vs exact NumPy reference
    d_g, v1_g, t_g = 32, 41, 11
    pr_test = {
        "embed_w": np.ascontiguousarray(rng.standard_normal((v1_g, d_g)) * 0.2, dtype=np.float32),
        "wx": [np.ascontiguousarray(rng.standard_normal((4 * d_g, d_g)) * 0.1, dtype=np.float32) for _ in range(2)],
        "wh": [np.ascontiguousarray(rng.standard_normal((4 * d_g, d_g)) * 0.1, dtype=np.float32) for _ in range(2)],
        "b": [np.ascontiguousarray(rng.standard_normal((4 * d_g,)) * 0.05, dtype=np.float32) for _ in range(2)],
        "pred_w": np.ascontiguousarray(rng.standard_normal((d_g, d_g)) * 0.2, dtype=np.float32),
        "pred_b": np.ascontiguousarray(rng.standard_normal((d_g,)) * 0.05, dtype=np.float32),
        "out_w": np.ascontiguousarray(rng.standard_normal((v1_g + 5, d_g)) * 0.3, dtype=np.float32),
        "out_b": np.ascontiguousarray(rng.standard_normal((v1_g + 5,)) * 0.1, dtype=np.float32),
    }
    enc_g = np.ascontiguousarray(rng.standard_normal((t_g, d_g)) * 0.4, dtype=np.float32)
    st_cpp, stok_cpp, pv_cpp, emitted_cpp = greedy_tdt_trajectory_cpp(enc_g, pr_test)

    # Pure NumPy reference greedy trajectory
    def _lstm_var(inp_v, hs, cs):
        xv = inp_v
        hn, cn = np.empty_like(hs), np.empty_like(cs)
        for li in range(2):
            gt = pr_test["wx"][li] @ xv + pr_test["wh"][li] @ hs[li] + pr_test["b"][li]
            ig = 1.0 / (1.0 + np.exp(-np.clip(gt[:d_g], -50, 50)))
            fg = 1.0 / (1.0 + np.exp(-np.clip(gt[d_g : 2 * d_g], -50, 50)))
            gg = np.tanh(gt[2 * d_g : 3 * d_g])
            og = 1.0 / (1.0 + np.exp(-np.clip(gt[3 * d_g :], -50, 50)))
            cl = fg * cs[li] + ig * gg
            hl = og * np.tanh(cl)
            cn[li], hn[li], xv = cl, hl, hl
        return pr_test["pred_w"] @ xv + pr_test["pred_b"], hn, cn

    hs_r, cs_r = np.zeros((2, d_g), np.float32), np.zeros((2, d_g), np.float32)
    pv_r, hs_r, cs_r = _lstm_var(np.zeros(d_g, np.float32), hs_r, cs_r)
    stale_r, step_r, sym_r = False, 0, 0
    emitted_ref: list[int] = []
    st_ref: list[int] = []
    while step_r < t_g:
        if stale_r:
            pv_r, hs_r, cs_r = _lstm_var(pr_test["embed_w"][emitted_ref[-1]], hs_r, cs_r)
            stale_r = False
        lg_r = pr_test["out_w"] @ np.maximum(enc_g[step_r] + pv_r, 0.0) + pr_test["out_b"]
        tk_r = int(np.argmax(lg_r[:v1_g]))
        sk_r = DURATIONS[int(np.argmax(lg_r[v1_g:]))]
        st_ref.append(step_r)
        if tk_r != (v1_g - 1):
            emitted_ref.append(tk_r)
            stale_r = True
        adv_r = 1 if (tk_r == (v1_g - 1) and sk_r == 0) else sk_r
        step_r += adv_r
        if adv_r != 0:
            sym_r = 0
        else:
            sym_r += 1
            if sym_r >= 10:
                step_r += 1
                sym_r = 0
    assert emitted_cpp == emitted_ref, f"C++ greedy tokens {emitted_cpp} != NumPy {emitted_ref}"
    assert st_cpp.tolist() == st_ref, f"C++ step_t {st_cpp.tolist()} != NumPy {st_ref}"

    # 3. Finite-difference VJP check on PyTorch TDTJointUtteranceLossFn
    mods = build_torch_modules()
    TDTLoss = mods["TDTJointUtteranceLossFn"]
    t_fd, u_fd, d_fd = 9, 3, 16
    enc_pt = torch.tensor(rng.standard_normal((t_fd, d_fd)).astype(np.float32), requires_grad=True)
    pred_pt = torch.tensor(rng.standard_normal((u_fd + 1, d_fd)).astype(np.float32))
    jw_pt = torch.tensor((rng.standard_normal((OUTPUTS, d_fd)) * 0.2).astype(np.float32))
    jb_pt = torch.tensor((rng.standard_normal((OUTPUTS,)) * 0.1).astype(np.float32))
    y_fd = np.array([17, 512, TOK_QUESTION], dtype=np.int32)
    loss_val = TDTLoss.apply(enc_pt, pred_pt, jw_pt, jb_pt, y_fd, True)
    loss_val.backward()
    assert enc_pt.grad is not None
    analytic_g = enc_pt.grad.detach().numpy().copy()
    eps_fd = 1e-3
    for probe_t, probe_d in ((0, 0), (4, 7), (8, 15)):
        base_np = enc_pt.detach().numpy().copy()
        p_plus = base_np.copy()
        p_minus = base_np.copy()
        p_plus[probe_t, probe_d] += eps_fd
        p_minus[probe_t, probe_d] -= eps_fd
        lp = float(TDTLoss.apply(torch.from_numpy(p_plus), pred_pt, jw_pt, jb_pt, y_fd, True).item())
        lm = float(TDTLoss.apply(torch.from_numpy(p_minus), pred_pt, jw_pt, jb_pt, y_fd, True).item())
        num_g = (lp - lm) / (2.0 * eps_fd)
        err = abs(num_g - float(analytic_g[probe_t, probe_d]))
        assert err < 2e-3, f"FD mismatch at ({probe_t},{probe_d}): err={err}"

    # 4. Silicon LUT IEEE-754 uint16 bit-indexing parity
    sig_lut, silu_lut, _ = load_or_build_luts_f32(None)
    test_vals = np.array([-65504.0, -12.5, -1.0, -0.001, -0.0, 0.0, 0.001, 1.0, 7.75, 65504.0], dtype=np.float32)
    np_idx = np.clip(test_vals, -FP16_MAX, FP16_MAX).astype(np.float16).view(np.uint16).astype(np.int32)
    pt_out = mods["ane_lut_ste_torch"](torch.from_numpy(test_vals), torch.from_numpy(silu_lut), F.silu).numpy()
    assert np.allclose(pt_out, silu_lut[np_idx], atol=0.0), "LUT bit-index mismatch between PyTorch and NumPy"

    # 5. BatchNorm fold -> unfold exact round-trip & orthography
    gamma = rng.uniform(0.4, 1.8, size=(D_MODEL,)).astype(np.float32)
    beta = rng.standard_normal((D_MODEL,)).astype(np.float32) * 0.2
    mean = rng.standard_normal((D_MODEL,)).astype(np.float32) * 0.5
    var = rng.uniform(0.05, 2.5, size=(D_MODEL,)).astype(np.float32)
    dw_orig = (rng.standard_normal((D_MODEL, KERNEL, 1)) * 0.1).astype(np.float32)
    fw, fb = fold_conformer_bn_np(gamma, beta, mean, var, dw_orig)
    uw, ub = unfold_conformer_bn_np(fw.reshape(D_MODEL, KERNEL), fb, gamma, mean, var, dw_orig.shape)
    assert float(np.max(np.abs(uw - dw_orig))) < 1e-6
    assert float(np.max(np.abs(ub - beta))) < 1e-6
    assert clean_parakeet_orthography("¿Podrías revisar el servidor?") == "Podrías revisar el servidor?"
    assert is_well_punctuated_truecase("Potresti controllare se l'aggiornamento parte alle 18:15?")
    assert not is_well_punctuated_truecase("lowercase unpunctuated mls transcript here")
    print("[self-test] ALL 6 FIRST-PRINCIPLES KERNEL & INVARIANT TESTS PASSED!", flush=True)


# --- Modal Cloud Definitions -------------------------------------------------------------------------------------

if modal is not None:
    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    cpu_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "flac", "libsndfile1", "zstd")
        .pip_install(
            "httpx>=0.27",
            "numpy>=2.0",
            "pyarrow>=18.0",
            "scipy>=1.13",
            "sentencepiece>=0.2",
            "soundfile>=0.12",
            "zstandard>=0.23",
        )
    )

    gpu_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("g++", "ffmpeg", "libsndfile1", "zstd")
        .pip_install(
            "numpy>=2.0",
            "safetensors>=0.4",
            "scipy>=1.13",
            "sentencepiece>=0.2",
            "soundfile>=0.12",
            "torch>=2.4",
            "zstandard>=0.23",
        )
    )

    @app.function(image=cpu_image, cpu=4, memory=8192, timeout=3600, volumes={"/vol": vol})
    def extract_train_stratum_worker(spec: dict[str, Any], disallow: dict[str, Any]) -> dict[str, Any]:
        """Extracts disjoint split='train' true-cased punctuated human speech for one language stratum."""
        import httpx
        import numpy as np
        import pyarrow.parquet as pq
        import soundfile as sf
        from scipy.signal import resample_poly

        lang: str = spec["lang"]
        total_quota: int = int(spec["total_clips"])
        q_quota: int = int(spec["interrogative_clips"])
        val_quota: int = int(spec["val_clips"])
        want_total = total_quota + val_quota
        stmt_quota = want_total - q_quota

        out_dir = Path(f"/vol/train_corpora/{TRAIN_CORPUS_NAME}/{lang}")
        done_manifest = out_dir / "stratum_manifest.json"
        if done_manifest.is_file():
            cached = json.loads(done_manifest.read_text(encoding="utf-8"))
            if (
                len(cached.get("train_clips", [])) >= int(total_quota * 0.85)
                and len(cached.get("val_clips", [])) >= val_quota
            ):
                print(
                    f"[train-worker:{lang}] Reusing cached stratum "
                    f"({len(cached['train_clips'])} train, {len(cached['val_clips'])} val)",
                    flush=True,
                )
                return cached

        if out_dir.exists():
            shutil.rmtree(out_dir)
        (out_dir / "wav").mkdir(parents=True, exist_ok=True)
        cache_root = Path("/vol/hf_parquet_cache")
        cache_root.mkdir(parents=True, exist_ok=True)

        seen_exact: set[tuple[str, ...]] = {tuple(x) for x in disallow["exact_norm"]}
        disallow_ngrams: list[set[tuple[str, ...]]] = [{tuple(g) for g in ng_list} for ng_list in disallow["ngrams"]]
        inverted_ng: dict[tuple[str, ...], list[int]] = {}
        for d_idx, d_set in enumerate(disallow_ngrams):
            for gram in d_set:
                inverted_ng.setdefault(gram, []).append(d_idx)
        seen_sha: set[str] = set(disallow.get("wav_sha256", []))

        def has_leak_or_register(words: list[str], register: bool = False) -> bool:
            tup = tuple(words)
            if not tup or tup in seen_exact:
                return True
            ng = _word_ngrams(words, 4)
            if len(ng) >= 2:
                cand_hits: dict[int, int] = {}
                for gram in ng:
                    for d_idx in inverted_ng.get(gram, ()):
                        cand_hits[d_idx] = cand_hits.get(d_idx, 0) + 1
                for d_idx, inter in cand_hits.items():
                    union_sz = len(ng) + len(disallow_ngrams[d_idx]) - inter
                    if union_sz > 0 and (inter / float(union_sz)) >= 0.45:
                        return True
            if register:
                seen_exact.add(tup)
                if len(ng) >= 2:
                    new_idx = len(disallow_ngrams)
                    disallow_ngrams.append(ng)
                    for gram in ng:
                        inverted_ng.setdefault(gram, []).append(new_idx)
            return False

        def decode_to_pcm16_checked(audio_bytes: bytes) -> tuple[bytes, float, str] | None:
            arr: np.ndarray | None = None
            sr: int = 0
            try:
                data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
                arr = data.mean(axis=1, dtype=np.float32)
            except Exception:
                with tempfile.TemporaryDirectory() as td:
                    in_p = Path(td) / "in.bin"
                    out_p = Path(td) / "out.wav"
                    in_p.write_bytes(audio_bytes)
                    proc = subprocess.run(
                        [
                            "ffmpeg",
                            "-nostdin",
                            "-v",
                            "error",
                            "-y",
                            "-i",
                            str(in_p),
                            "-ac",
                            "1",
                            "-ar",
                            str(RATE),
                            "-c:a",
                            "pcm_s16le",
                            str(out_p),
                        ],
                        capture_output=True,
                        check=False,
                    )
                    if proc.returncode != 0 or not out_p.is_file():
                        return None
                    with wave.open(str(out_p), "rb") as w:
                        sr = w.getframerate()
                        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
                        arr = pcm.astype(np.float32) / 32768.0
            if arr is None or sr <= 0 or arr.size == 0 or not np.all(np.isfinite(arr)):
                return None
            if sr != RATE:
                g = math.gcd(RATE, sr)
                arr = resample_poly(arr, RATE // g, sr // g).astype(np.float32)
            dur_s = arr.size / float(RATE)
            if not (1.2 <= dur_s <= 13.5):
                return None
            peak_raw = float(np.max(np.abs(arr)))
            dc_raw = float(np.mean(arr, dtype=np.float64))
            rms_raw = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
            if peak_raw >= CLIP_ABS_LIMIT or abs(dc_raw) > DC_OFFSET_LIMIT or rms_raw < DEAD_SILENCE_RMS:
                return None
            pcm16 = np.clip(np.rint(arr * 32767.0), -32767, 32767).astype("<i2")
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(pcm16.tobytes())
            wav_bytes = buf.getvalue()
            sha = hashlib.sha256(wav_bytes).hexdigest()
            if sha in seen_sha:
                return None
            return wav_bytes, round(dur_s, 3), sha

        client = httpx.Client(follow_redirects=True, timeout=180.0)

        def list_shards(repo: str, cfg: str, split: str) -> list[str]:
            if split != "train":
                raise ValueError(f"CRITICAL: Training worker strictly requires split='train', got {split!r}")
            q_repo = urllib.parse.quote(repo, safe="/")
            q_cfg = urllib.parse.quote(cfg, safe="/")
            url = f"https://huggingface.co/api/datasets/{q_repo}/parquet/{q_cfg}/train"
            for attempt in range(5):
                r = client.get(url)
                if r.status_code == 200:
                    return list(r.json())
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2.0**attempt)
                    continue
                return []
            return []

        def ensure_shard(url: str, slug: str, idx: int) -> Path | None:
            dst = cache_root / slug / f"{idx:04d}.parquet"
            if dst.is_file() and dst.stat().st_size > 1024:
                return dst
            dst.parent.mkdir(parents=True, exist_ok=True)
            part = dst.with_name(dst.name + ".part")
            for attempt in range(4):
                try:
                    with client.stream("GET", url) as r:
                        if r.status_code in (429, 500, 502, 503, 504):
                            time.sleep(2.0**attempt)
                            continue
                        r.raise_for_status()
                        with part.open("wb") as f:
                            for chunk in r.iter_bytes(chunk_size=1 << 20):
                                f.write(chunk)
                    os.replace(part, dst)
                    return dst
                except Exception:
                    part.unlink(missing_ok=True)
                    time.sleep(2.0**attempt)
            return None

        q_bucket: list[dict[str, Any]] = []
        stmt_bucket: list[dict[str, Any]] = []

        def satisfied() -> bool:
            if lang == "de+en":
                return (len(q_bucket) + len(stmt_bucket)) >= want_total
            return len(q_bucket) >= q_quota and len(stmt_bucket) >= stmt_quota

        for src in spec["sources"]:
            if satisfied():
                break
            repo = src["repo"]
            cfg = src["config"]
            tcol = src["text_col"]
            max_shards = int(src.get("max_shards", 40))
            only_q = bool(src.get("only_questions", False))
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{repo}__{cfg}__train")
            urls = list_shards(repo, cfg, "train")
            for s_idx, url in enumerate(urls[:max_shards]):
                if satisfied():
                    break
                local_pq = ensure_shard(url, slug, s_idx)
                if local_pq is None:
                    continue
                pf = pq.ParquetFile(local_pq)
                names = set(pf.schema_arrow.names)
                if tcol not in names or "audio" not in names:
                    continue
                id_cols = [c for c in ("id", "audio_id", "client_id", "path", "file_id", "segment_id") if c in names][
                    :2
                ]
                meta = pf.read(columns=[tcol, *id_cols])
                texts = meta[tcol].to_pylist()
                id_lists = [meta[c].to_pylist() for c in id_cols]
                cands: list[tuple[int, str, str, bool, str, list[str]]] = []

                for r_i, raw_txt in enumerate(texts):
                    if raw_txt is None:
                        continue
                    txt = clean_parakeet_orthography(str(raw_txt))
                    if not is_well_punctuated_truecase(txt):
                        continue
                    words = _simple_norm_words(txt)
                    if not (3 <= len(words) <= 46):
                        continue
                    is_cs = _has_english_codeswitch(txt)
                    if lang == "de" and is_cs:
                        continue
                    if lang == "de+en" and not is_cs:
                        continue
                    is_q, q_sub = _classify_question(txt, lang)
                    if only_q and not is_q:
                        continue
                    if lang != "de+en":
                        if is_q and len(q_bucket) >= q_quota + 30:
                            continue
                        if not is_q and len(stmt_bucket) >= stmt_quota + 30:
                            continue
                    if has_leak_or_register(words, register=False):
                        continue
                    uid = "_".join(str(lst[r_i]) for lst in id_lists if lst[r_i] is not None) or f"r{r_i}"
                    cands.append((r_i, uid, txt, is_q, q_sub, words))

                if not cands:
                    continue

                rg_offsets: list[tuple[int, int, int]] = []
                acc = 0
                for rg_i in range(pf.metadata.num_row_groups):
                    n_rg = pf.metadata.row_group(rg_i).num_rows
                    rg_offsets.append((rg_i, acc, acc + n_rg))
                    acc += n_rg
                by_rg: dict[int, list[tuple[int, str, str, bool, str, list[str]]]] = {}
                for item in cands:
                    r_i = item[0]
                    for rg_i, lo, hi in rg_offsets:
                        if lo <= r_i < hi:
                            by_rg.setdefault(rg_i, []).append((r_i - lo, *item[1:]))
                            break

                for rg_i, rg_cands in by_rg.items():
                    if satisfied():
                        break
                    rg_audio = pf.read_row_group(rg_i, columns=["audio"])["audio"].to_pylist()
                    for rel_i, uid, txt, is_q, q_sub, words in rg_cands:
                        if satisfied():
                            break
                        if lang != "de+en":
                            if is_q and len(q_bucket) >= q_quota + 30:
                                continue
                            if not is_q and len(stmt_bucket) >= stmt_quota + 30:
                                continue
                        if has_leak_or_register(words, register=False):
                            continue
                        aud_obj = rg_audio[rel_i]
                        if not aud_obj or not aud_obj.get("bytes"):
                            continue
                        decoded = decode_to_pcm16_checked(aud_obj["bytes"])
                        if decoded is None:
                            continue
                        wav_bytes, dur_s, sha = decoded
                        seen_sha.add(sha)
                        has_leak_or_register(words, register=True)
                        idx_local = len(q_bucket) + len(stmt_bucket)
                        safe_uid = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{repo.split('/')[-1]}_{uid}").strip("-.")[:48]
                        fname = f"{lang.replace('+', '_')}_{idx_local:05d}_{safe_uid}.wav"
                        wav_path = out_dir / "wav" / fname
                        wav_path.write_bytes(wav_bytes)
                        rec = {
                            "wav_path": str(wav_path),
                            "wav_sha256": sha,
                            "ref": txt,
                            "lang": lang,
                            "audio_s": dur_s,
                            "is_interrogative": is_q,
                            "question_subtype": q_sub,
                            "source_dataset": f"{repo}:{cfg}/train",
                        }
                        if is_q:
                            q_bucket.append(rec)
                        else:
                            stmt_bucket.append(rec)

        val_q_n = min(len(q_bucket) // 5, max(8, val_quota // 3))
        val_s_n = min(len(stmt_bucket), val_quota - val_q_n)
        val_clips = q_bucket[:val_q_n] + stmt_bucket[:val_s_n]
        rem_q = q_bucket[val_q_n:]
        rem_s = stmt_bucket[val_s_n:]
        train_clips = (rem_q[:q_quota] + rem_s[: max(0, total_quota - len(rem_q[:q_quota]))])[:total_quota]
        if len(train_clips) < total_quota:
            extra = rem_q[q_quota:] + rem_s[max(0, total_quota - len(rem_q[:q_quota])) :]
            train_clips.extend(extra[: total_quota - len(train_clips)])

        payload = {
            "lang": lang,
            "train_clips": train_clips,
            "val_clips": val_clips,
            "counts": {
                "train": len(train_clips),
                "val": len(val_clips),
                "questions_train": sum(1 for c in train_clips if c["is_interrogative"]),
                "questions_val": sum(1 for c in val_clips if c["is_interrogative"]),
                "train_hours": round(sum(c["audio_s"] for c in train_clips) / 3600.0, 2),
            },
        }
        done_manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        vol.commit()
        print(f"[train-worker:{lang}] Extracted {payload['counts']}", flush=True)
        return payload

    @app.function(
        image=gpu_image,
        gpu="H100",
        cpu=16,
        memory=65536,
        timeout=7200,
        volumes={"/vol": vol},
    )
    def train_parakeet_h100(
        strata_manifests: list[dict[str, Any]],
        run_id: str,
        *,
        total_steps: int = 1500,
        batch_size: int = 8,
        grad_accum: int = 2,
        peak_lr: float = 1.4e-5,
        llrd_gamma: float = 0.90,
        l2sp_weight: float = 0.02,
        tdt_lattice_weight: float = 0.70,
        eval_every: int = 250,
    ) -> dict[str, Any]:
        """Runs bit-verified ANE-STE + TDT-lattice + 2-frame right-context H100 training."""
        import numpy as np
        import sentencepiece as spm
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from safetensors.numpy import load_file, save_file

        vol.reload()
        t0 = time.time()
        print(f"[h100] Starting run_id={run_id} on {torch.cuda.get_device_name(0)}", flush=True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        run_self_tests()

        base_dir = Path("/vol/base_model")
        st_path = base_dir / "model.safetensors"
        spm_path = base_dir / "tokenizer.model"
        lut_dir = base_dir / "luts"
        if not st_path.is_file() or not spm_path.is_file():
            raise FileNotFoundError(f"Missing base model assets in {base_dir}")

        sig_lut_np, silu_lut_np, lut_src = load_or_build_luts_f32(lut_dir)
        if lut_src == "analytical_fp16":
            raise RuntimeError("Refusing to train on H100 without uploaded M4 Max silicon activation LUTs!")
        print(f"[h100] Loaded M4 Max silicon activation LUTs from {lut_src}", flush=True)

        base_weights = load_file(str(st_path))
        q8_outliers, q4_outliers = compute_hybrid_q4_outlier_sets(base_weights)
        print(
            f"[h100] Hybrid-Q4 outlier protection: {len(q4_outliers)} promoted "
            f"({len(q4_outliers - q8_outliers)} Q8, {len(q4_outliers & q8_outliers)} FP16), "
            f"{193 - len(q4_outliers)} Group-32 Q4 ops",
            flush=True,
        )

        sp = spm.SentencePieceProcessor(model_file=str(spm_path))
        sp_pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
        verify_punct_token_ids(sp_pieces)
        teacher_head = build_predictor_runner(base_weights)
        gauged_cpu_head = apply_hybrid_q4_gptq_head_gauge_np(base_weights, pieces=sp_pieces)
        student_head = build_predictor_runner(gauged_cpu_head)

        device = torch.device("cuda:0")
        mods = build_torch_modules()
        TDTLoss = mods["TDTJointUtteranceLossFn"]
        teacher = mods["ParakeetTorchTeacher"](base_weights).to(device).eval()
        student = mods["ParakeetANEStudent"](
            base_weights,
            sig_lut_np,
            silu_lut_np,
            q8_outliers,
            q4_outliers,
            train_sub_out=False,
        ).to(device)
        student.refresh_q4_centroids()

        joint_out_w_gpu = torch.from_numpy(student_head["out_w"]).to(device=device, dtype=torch.float32)
        joint_out_b_gpu = torch.from_numpy(student_head["out_b"]).to(device=device, dtype=torch.float32)
        teacher_out_w_gpu = torch.from_numpy(teacher_head["out_w"]).to(device=device, dtype=torch.float32)
        teacher_out_b_gpu = torch.from_numpy(teacher_head["out_b"]).to(device=device, dtype=torch.float32)

        fb_np = slaney_filterbank_np()
        win_np = hann_window_np()

        def _read_pcm16(path_str: str) -> np.ndarray:
            with wave.open(path_str, "rb") as w:
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            return pcm.astype(np.float32) / 32768.0

        train_records: list[dict[str, Any]] = []
        val_records: list[dict[str, Any]] = []
        by_lang_indices: dict[str, list[int]] = {}

        from concurrent.futures import ThreadPoolExecutor

        train_candidates: list[tuple[str, dict[str, Any], np.ndarray]] = []
        val_candidates: list[tuple[str, dict[str, Any], np.ndarray]] = []
        for sm in strata_manifests:
            lg = sm["lang"]
            for rec in sm["train_clips"]:
                y_gt = np.asarray(sp.encode(rec["ref"], out_type=int), dtype=np.int32)
                if y_gt.size > 0 and int(np.max(y_gt)) < VOCAB:
                    train_candidates.append((lg, rec, y_gt))
            for rec in sm["val_clips"]:
                y_gt = np.asarray(sp.encode(rec["ref"], out_type=int), dtype=np.int32)
                if y_gt.size > 0 and int(np.max(y_gt)) < VOCAB:
                    val_candidates.append((lg, rec, y_gt))

        all_wav_paths = [rec["wav_path"] for _, rec, _ in train_candidates] + [
            rec["wav_path"] for _, rec, _ in val_candidates
        ]
        print(f"[h100] Parallel-preloading {len(all_wav_paths)} WAVs from /vol across 64 I/O threads ...", flush=True)
        with ThreadPoolExecutor(max_workers=64) as pool:
            loaded_wavs = list(pool.map(_read_pcm16, all_wav_paths))
        n_tr = len(train_candidates)
        for (lg, rec, y_gt), audio in zip(train_candidates, loaded_wavs[:n_tr], strict=True):
            idx = len(train_records)
            train_records.append(
                {
                    "audio": audio,
                    "ref": rec["ref"],
                    "lang": lg,
                    "is_q": bool(rec["is_interrogative"]),
                    "y_gt": y_gt,
                }
            )
            by_lang_indices.setdefault(lg, []).append(idx)
        for (lg, rec, y_gt), audio in zip(val_candidates, loaded_wavs[n_tr:], strict=True):
            mel = compute_mel_np(frame_piece_samples(audio), fb_np, win_np)
            with torch.no_grad():
                sub_cpu = teacher.stem(torch.from_numpy(mel[None, :, :]).to(device)).cpu()
            val_records.append(
                {
                    "sub_cpu": sub_cpu,
                    "ref": rec["ref"],
                    "lang": lg,
                    "is_q": bool(rec["is_interrogative"]),
                    "y_gt": y_gt,
                }
            )

        lang_counts = {k: len(v) for k, v in by_lang_indices.items()}
        print(
            f"[h100] Loaded {len(train_records)} human train clips + {len(val_records)} val clips across {lang_counts}",
            flush=True,
        )
        babble_pool = [r["audio"] for r in train_records[::4]][:512]
        rng_ns = np.random.default_rng(20261208)
        nonspeech_val_subs: list[torch.Tensor] = []
        with torch.no_grad():
            for k in range(36):
                ns_wav = synthesize_nonspeech_clip(rng_ns, babble_pool, k)
                ns_mel = compute_mel_np(ns_wav, fb_np, win_np)
                nonspeech_val_subs.append(teacher.stem(torch.from_numpy(ns_mel[None, :, :]).to(device)).cpu())

        empty_y = np.empty((0,), dtype=np.int32)
        bos_pred_state_gpu = torch.from_numpy(compute_pred_states_for_tokens(student_head, empty_y)).to(device)

        @torch.no_grad()
        def evaluate_validation(tag: str) -> dict[str, Any]:
            student.eval()
            tot_toks = 0
            err_full = 0
            err_rc2 = 0
            q_ref = 0
            q_hit_full = 0
            q_hit_rc2 = 0
            edge_agree = 0
            edge_total = 0
            lang_err_rc2: dict[str, list[int]] = {}

            for vrec in val_records:
                sub = vrec["sub_cpu"].to(device)
                enc_full, _ = student(sub, right_context_frames=None, use_ste=True)
                enc_rc2, _ = student(sub, right_context_frames=2, use_ste=True)
                hyp_full = greedy_tdt_decode_np(enc_full[0].cpu().numpy(), student_head)
                hyp_rc2 = greedy_tdt_decode_np(enc_rc2[0].cpu().numpy(), student_head)
                y_ref = vrec["y_gt"].tolist()
                n_ref = max(len(y_ref), 1)
                d_full = edit_distance_seq(y_ref, hyp_full)
                d_rc2 = edit_distance_seq(y_ref, hyp_rc2)
                tot_toks += n_ref
                err_full += d_full
                err_rc2 += d_rc2
                lg_pair = lang_err_rc2.setdefault(vrec["lang"], [0, 0])
                lg_pair[0] += d_rc2
                lg_pair[1] += n_ref
                if vrec["is_q"] or (TOK_QUESTION in y_ref):
                    q_ref += 1
                    if TOK_QUESTION in hyp_full:
                        q_hit_full += 1
                    if TOK_QUESTION in hyp_rc2:
                        q_hit_rc2 += 1
                if hyp_full:
                    edge_total += 1
                    if hyp_rc2 and hyp_rc2[-1] == hyp_full[-1]:
                        edge_agree += 1

            ns_halluc_tokens = 0
            for ns_sub_cpu in nonspeech_val_subs:
                enc_ns, _ = student(ns_sub_cpu.to(device), right_context_frames=2, use_ste=True)
                hyp_ns = greedy_tdt_decode_np(enc_ns[0].cpu().numpy(), student_head)
                ns_halluc_tokens += len(hyp_ns)

            ter_full = 100.0 * err_full / max(tot_toks, 1)
            ter_rc2 = 100.0 * err_rc2 / max(tot_toks, 1)
            q_rec_full = 100.0 * q_hit_full / max(q_ref, 1)
            q_rec_rc2 = 100.0 * q_hit_rc2 / max(q_ref, 1)
            edge_stab = 100.0 * edge_agree / max(edge_total, 1)
            per_lang_ter = {
                lg: round(100.0 * pair[0] / max(pair[1], 1), 2) for lg, pair in sorted(lang_err_rc2.items())
            }
            score = 0.45 * ter_full + 0.55 * ter_rc2 - 0.04 * min(q_rec_rc2, 97.0) + 5.0 * ns_halluc_tokens
            metrics = {
                "tag": tag,
                "ter_full_pct": round(ter_full, 3),
                "ter_rc2_pct": round(ter_rc2, 3),
                "q_recall_full_pct": round(q_rec_full, 2),
                "q_recall_rc2_pct": round(q_rec_rc2, 2),
                "rc2_edge_agreement_pct": round(edge_stab, 2),
                "nonspeech_hallucinated_tokens": ns_halluc_tokens,
                "per_lang_ter_rc2_pct": per_lang_ter,
                "composite_score": round(score, 4),
            }
            print(f"[h100][val:{tag}] {json.dumps(metrics)}", flush=True)
            return metrics

        val0 = evaluate_validation("step_0_init")
        if val0["ter_full_pct"] > 35.0:
            raise RuntimeError(f"Gate 0 sanity failed: initial student TER={val0['ter_full_pct']:.2f}% > 35%")

        param_groups: list[dict[str, Any]] = []
        anchor_w0: dict[nn.Parameter, torch.Tensor] = {}
        ema_shadow: dict[str, torch.Tensor] = {}

        for i in range(LAYERS):
            lr_i = peak_lr * (llrd_gamma ** (LAYERS - 1 - i))
            layer_params = list(student.layers[i].parameters())
            param_groups.append({"params": layer_params, "lr": lr_i, "base_lr": lr_i, "weight_decay": 0.0})
            for p in layer_params:
                anchor_w0[p] = p.detach().clone()

        head_enc_params = [student.joint_enc_w, student.joint_enc_b]
        param_groups.append({"params": head_enc_params, "lr": peak_lr, "base_lr": peak_lr, "weight_decay": 0.0})
        for p in head_enc_params:
            anchor_w0[p] = p.detach().clone()

        for name, p in student.named_parameters():
            ema_shadow[name] = p.detach().clone()

        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)
        warmup_steps = max(40, int(0.08 * total_steps))

        def set_step_lr(step_idx: int) -> float:
            if step_idx < warmup_steps:
                mult = 0.05 + 0.95 * (step_idx / float(max(warmup_steps, 1)))
            else:
                prog = (step_idx - warmup_steps) / float(max(total_steps - warmup_steps, 1))
                mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * mult
            return mult

        lang_weights_map = {
            "en": 0.18,
            "it": 0.21,
            "de+en": 0.16,
            "de": 0.11,
            "fr": 0.12,
            "es": 0.11,
            "nl": 0.11,
        }
        avail_langs = [lg for lg in lang_weights_map if by_lang_indices.get(lg)]
        lang_probs = np.array([lang_weights_map[lg] for lg in avail_langs], dtype=np.float64)
        lang_probs /= lang_probs.sum()

        lang_q_idx: dict[str, list[int]] = {}
        lang_s_idx: dict[str, list[int]] = {}
        for lg in avail_langs:
            lang_q_idx[lg] = [i for i in by_lang_indices[lg] if train_records[i]["is_q"]]
            lang_s_idx[lg] = [i for i in by_lang_indices[lg] if not train_records[i]["is_q"]]

        best_score = float(val0["composite_score"])
        best_step = 0
        best_state: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in ema_shadow.items()}
        history: list[dict[str, Any]] = [val0]

        rng = np.random.default_rng(20261208)
        ema_decay = 0.996
        kl_temp = 1.5
        must_toks_gpu = torch.tensor(
            [BLANK_ID, TOK_QUESTION, TOK_DOT, TOK_COMMA, TOK_EXCLAM], device=device, dtype=torch.int64
        )
        top_k = 64
        top_k_rem = top_k - int(must_toks_gpu.numel())
        free_mask_gpu = torch.ones((VOCAB + 1,), device=device, dtype=torch.bool)
        free_mask_gpu[must_toks_gpu] = False
        free_vocab_ids_gpu = torch.nonzero(free_mask_gpu, as_tuple=False).squeeze(-1)

        @torch.no_grad()
        def extract_batch_supervision(chosen_indices: list[int], include_nonspeech: bool) -> dict[str, Any]:
            student_mels: list[np.ndarray] = []
            teacher_mels: list[np.ndarray] = []
            sup_frames_list: list[int | None] = []
            is_frontier_list: list[bool] = []
            is_nonspeech_list: list[bool] = []
            y_gt_list: list[np.ndarray] = []

            for r_idx in chosen_indices:
                rec = train_records[r_idx]
                s_wav, t_wav, sup_f = augment_speech_pair(rng, rec["audio"], babble_pool, float(rng.random()))
                s_mel = compute_mel_np(s_wav, fb_np, win_np)
                t_mel = compute_mel_np(t_wav, fb_np, win_np)
                student_mels.append(s_mel)
                teacher_mels.append(t_mel)
                sup_frames_list.append(sup_f)
                is_frontier_list.append(sup_f is not None)
                is_nonspeech_list.append(False)
                y_gt_list.append(rec["y_gt"])

            if include_nonspeech:
                ns_wav = synthesize_nonspeech_clip(rng, babble_pool, int(rng.integers(0, 100000)))
                ns_mel = compute_mel_np(ns_wav, fb_np, win_np)
                student_mels.append(ns_mel)
                teacher_mels.append(ns_mel)
                sup_frames_list.append(None)
                is_frontier_list.append(False)
                is_nonspeech_list.append(True)
                y_gt_list.append(empty_y)

            b_sz = len(student_mels)
            s_subs: list[torch.Tensor] = []
            t_subs: list[torch.Tensor] = []
            s_tlens: list[int] = []
            t_tlens: list[int] = []
            for b_i in range(b_sz):
                sm_t = torch.from_numpy(student_mels[b_i][None, :, :]).to(device)
                s_sub = teacher.stem(sm_t)[0]
                s_subs.append(s_sub)
                s_tlens.append(int(s_sub.shape[0]))
                if teacher_mels[b_i] is student_mels[b_i]:
                    t_subs.append(s_sub)
                    t_tlens.append(int(s_sub.shape[0]))
                else:
                    tm_t = torch.from_numpy(teacher_mels[b_i][None, :, :]).to(device)
                    t_sub = teacher.stem(tm_t)[0]
                    t_subs.append(t_sub)
                    t_tlens.append(int(t_sub.shape[0]))

            max_st = ((max(s_tlens) + 15) // 16) * 16
            max_tt = ((max(t_tlens) + 15) // 16) * 16
            sub_dim = int(s_subs[0].shape[-1])

            s_sub_pad = torch.zeros((b_sz, max_st, sub_dim), device=device, dtype=torch.float32)
            s_vm = torch.zeros((b_sz, max_st), device=device, dtype=torch.float32)
            s_am = torch.full((b_sz, 1, 1, max_st), -1e4, device=device, dtype=torch.float32)

            t_sub_pad = torch.zeros((b_sz, max_tt, sub_dim), device=device, dtype=torch.float32)
            t_vm = torch.zeros((b_sz, max_tt), device=device, dtype=torch.float32)
            t_am = torch.full((b_sz, 1, 1, max_tt), -1e4, device=device, dtype=torch.float32)

            for b_i in range(b_sz):
                sl = s_tlens[b_i]
                tl = t_tlens[b_i]
                s_sub_pad[b_i, :sl] = s_subs[b_i]
                s_vm[b_i, :sl] = 1.0
                s_am[b_i, 0, 0, :sl] = 0.0
                t_sub_pad[b_i, :tl] = t_subs[b_i]
                t_vm[b_i, :tl] = 1.0
                t_am[b_i, 0, 0, :tl] = 0.0

            t_enc_batch, t_h23_batch = teacher.forward_from_sub(t_sub_pad, valid_mask=t_vm, attn_mask=t_am)
            t_enc_cpu = t_enc_batch.cpu().numpy()

            h23_target = torch.zeros((b_sz, max_st, D_MODEL), device=device, dtype=torch.float32)
            h23_mask = torch.zeros((b_sz, max_st), device=device, dtype=torch.float32)

            step_t_all: list[np.ndarray] = []
            t_pvs_all: list[np.ndarray] = []
            s_pvs_all: list[np.ndarray] = []
            step_w_all: list[np.ndarray] = []
            lattice_specs: list[tuple[int, int, np.ndarray, torch.Tensor]] = []

            for b_i in range(b_sz):
                sl = s_tlens[b_i]
                tl = t_tlens[b_i]
                if is_nonspeech_list[b_i]:
                    lattice_specs.append((b_i, sl, empty_y, bos_pred_state_gpu))
                    step_t_all.append(np.zeros((1,), dtype=np.int64))
                    t_pvs_all.append(np.zeros((1, JOINT_DIM), dtype=np.float32))
                    s_pvs_all.append(np.zeros((1, JOINT_DIM), dtype=np.float32))
                    step_w_all.append(np.zeros((1,), dtype=np.float32))
                    continue

                sup_t = min(sl, tl) if sup_frames_list[b_i] is None else max(1, min(sl, tl, int(sup_frames_list[b_i])))
                h23_target[b_i, :sup_t] = t_h23_batch[b_i, :sup_t]
                h23_mask[b_i, :sup_t] = 1.0
                if is_frontier_list[b_i]:
                    f_lo = max(0, sup_t - 3)
                    h23_mask[b_i, f_lo:sup_t] = 3.0

                # Fast OpenMP C++ greedy teacher trajectory + gauge-aligned student pred_vecs!
                st_arr_i32, st_tok_i32, t_pvs, t_greedy_toks = greedy_tdt_trajectory_cpp(
                    t_enc_cpu[b_i, :sup_t], teacher_head
                )
                s_pred_table = compute_pred_states_for_tokens(student_head, np.asarray(t_greedy_toks, dtype=np.int32))
                # Map each greedy decoding step to its current emitted-token prefix count 'u_pos'!
                u_pos = np.zeros((st_tok_i32.size,), dtype=np.int64)
                cur_u = 0
                for k_s in range(st_tok_i32.size):
                    u_pos[k_s] = cur_u
                    if int(st_tok_i32[k_s]) != BLANK_ID:
                        cur_u += 1
                s_pvs = s_pred_table[u_pos]

                st_arr = st_arr_i32.astype(np.int64)
                sw = np.ones((st_arr.size,), dtype=np.float32)
                if is_frontier_list[b_i]:
                    f_lo = max(0, sup_t - 3)
                    sw = np.where(st_arr >= f_lo, np.float32(3.0), np.float32(1.0))
                else:
                    y_gt = y_gt_list[b_i]
                    # Terminal-punctuation conflict masking: never fight ground-truth human '?' / '.' / '!'
                    gt_term = next((int(tk) for tk in reversed(y_gt.tolist()) if int(tk) in TERMINAL_PUNCT_TOKS), None)
                    if gt_term is not None:
                        for k_s in range(st_tok_i32.size):
                            tk_s = int(st_tok_i32[k_s])
                            if tk_s in TERMINAL_PUNCT_TOKS and tk_s != gt_term:
                                sw[k_s] = 0.0

                    max_len = max(len(y_gt), len(t_greedy_toks), 1)
                    if edit_distance_seq(y_gt.tolist(), t_greedy_toks) <= int(math.ceil(0.45 * max_len)) + 2:
                        if sl >= max(2, int(y_gt.size) // 3):
                            ps_np = compute_pred_states_for_tokens(student_head, y_gt)
                            lattice_specs.append((b_i, sl, y_gt, torch.from_numpy(ps_np).to(device)))

                step_t_all.append(st_arr)
                t_pvs_all.append(t_pvs)
                s_pvs_all.append(s_pvs)
                step_w_all.append(sw)

            max_s = max(int(a.size) for a in step_t_all)
            step_t_pad = torch.zeros((b_sz, max_s), device=device, dtype=torch.int64)
            t_pv_pad = torch.zeros((b_sz, max_s, JOINT_DIM), device=device, dtype=torch.float32)
            s_pv_pad = torch.zeros((b_sz, max_s, JOINT_DIM), device=device, dtype=torch.float32)
            step_m_pad = torch.zeros((b_sz, max_s), device=device, dtype=torch.float32)

            for b_i in range(b_sz):
                sn = int(step_t_all[b_i].size)
                step_t_pad[b_i, :sn] = torch.from_numpy(step_t_all[b_i]).to(device)
                t_pv_pad[b_i, :sn] = torch.from_numpy(t_pvs_all[b_i]).to(device)
                s_pv_pad[b_i, :sn] = torch.from_numpy(s_pvs_all[b_i]).to(device)
                step_m_pad[b_i, :sn] = torch.from_numpy(step_w_all[b_i]).to(device)

            # Single batched H100 TensorCore GEMM + GPU top-k across all teacher steps!
            t_gather = step_t_pad.unsqueeze(-1).expand(-1, -1, JOINT_DIM)
            t_frames = torch.gather(t_enc_batch, 1, t_gather)
            t_logits = F.linear(F.relu(t_frames + t_pv_pad), teacher_out_w_gpu, teacher_out_b_gpu)
            t_tok_all = t_logits[:, :, : VOCAB + 1]
            dur_pad = t_logits[:, :, VOCAB + 1 :].contiguous()

            t_tok_free = t_tok_all.index_select(-1, free_vocab_ids_gpu)
            _, rel_top_idx = torch.topk(t_tok_free, k=top_k_rem, dim=-1)
            abs_top_idx = free_vocab_ids_gpu[rel_top_idx]
            must_expanded = must_toks_gpu.view(1, 1, -1).expand(b_sz, max_s, -1)
            topk_i_pad = torch.cat([must_expanded, abs_top_idx], dim=-1).contiguous()
            topk_v_pad = torch.gather(t_tok_all, -1, topk_i_pad).contiguous()

            return {
                "sub_feat": s_sub_pad,
                "valid_mask": s_vm,
                "attn_mask": s_am,
                "h23_target": h23_target,
                "h23_mask": h23_mask,
                "step_t": step_t_pad,
                "pred_vecs": s_pv_pad,
                "topk_idx": topk_i_pad,
                "topk_val": topk_v_pad,
                "dur_val": dur_pad,
                "step_mask": step_m_pad,
                "lattice_specs": lattice_specs,
                "has_frontier": any(is_frontier_list),
            }

        def sample_clip_indices(n_want: int) -> list[int]:
            picked: list[int] = []
            langs_drawn = rng.choice(avail_langs, size=n_want, p=lang_probs)
            for lg in langs_drawn:
                want_q = rng.random() < 0.34
                pool = lang_q_idx[lg] if (want_q and lang_q_idx[lg]) else (lang_s_idx[lg] or by_lang_indices[lg])
                picked.append(int(pool[int(rng.integers(len(pool)))]))
            return picked

        print(
            f"[h100] Beginning {total_steps} optimizer steps (batch_size={batch_size} x grad_accum={grad_accum}, "
            f"peak_lr={peak_lr}, llrd={llrd_gamma}, l2sp={l2sp_weight}, tdt_w={tdt_lattice_weight}) ...",
            flush=True,
        )

        running_loss = 0.0
        running_tdt = 0.0
        running_kl = 0.0
        t_loop = time.time()

        for step in range(1, total_steps + 1):
            student.train()
            if step > 1 and (step % 100 == 1):
                student.refresh_q4_centroids()
            lr_mult = set_step_lr(step - 1)
            optimizer.zero_grad(set_to_none=True)

            step_loss_val = 0.0
            step_tdt_val = 0.0
            step_kl_val = 0.0

            for micro in range(grad_accum):
                indices = sample_clip_indices(batch_size - (1 if micro == 0 else 0))
                batch = extract_batch_supervision(indices, include_nonspeech=(micro == 0))

                rc_roll = float(rng.random())
                if batch["has_frontier"] or rc_roll < 0.50:
                    rc_frames: int | None = 2
                elif rc_roll < 0.65:
                    rc_frames = 1
                else:
                    rc_frames = None

                enc_s, h23_s = student(
                    batch["sub_feat"],
                    valid_mask=batch["valid_mask"],
                    attn_mask=batch["attn_mask"],
                    right_context_frames=rc_frames,
                    use_ste=True,
                )

                hm = batch["h23_mask"]
                hm_sum = torch.clamp(hm.sum(), min=1.0)
                diff = h23_s - batch["h23_target"]
                mse_loss = ((diff * diff).mean(dim=-1) * hm).sum() / hm_sum
                cos_sim = F.cosine_similarity(h23_s, batch["h23_target"], dim=-1, eps=1e-6)
                cos_loss = ((1.0 - cos_sim) * hm).sum() / hm_sum

                gather_idx = batch["step_t"].unsqueeze(-1).expand(-1, -1, JOINT_DIM)
                s_frames = torch.gather(enc_s, 1, gather_idx)
                j_hid = F.relu(s_frames + batch["pred_vecs"])
                s_logits = F.linear(j_hid, joint_out_w_gpu, joint_out_b_gpu)
                s_tok = s_logits[:, :, : VOCAB + 1] / kl_temp
                s_dur = s_logits[:, :, VOCAB + 1 :] / kl_temp

                t_top_scaled = batch["topk_val"] / kl_temp
                t_top_logp = t_top_scaled - torch.logsumexp(t_top_scaled, dim=-1, keepdim=True)
                t_top_p = torch.exp(t_top_logp)
                s_tok_lse = torch.logsumexp(s_tok, dim=-1, keepdim=True)
                s_tok_gath = torch.gather(s_tok, -1, batch["topk_idx"]) - s_tok_lse
                kl_tok_elem = (t_top_p * (t_top_logp - s_tok_gath)).sum(dim=-1) * (kl_temp * kl_temp)

                t_dur_scaled = batch["dur_val"] / kl_temp
                t_dur_logp = t_dur_scaled - torch.logsumexp(t_dur_scaled, dim=-1, keepdim=True)
                s_dur_logp = s_dur - torch.logsumexp(s_dur, dim=-1, keepdim=True)
                kl_dur_elem = (torch.exp(t_dur_logp) * (t_dur_logp - s_dur_logp)).sum(dim=-1) * (kl_temp * kl_temp)

                sm = batch["step_mask"]
                sm_sum = torch.clamp(sm.sum(), min=1.0)
                tok_kl = (kl_tok_elem * sm).sum() / sm_sum
                dur_kl = (kl_dur_elem * sm).sum() / sm_sum

                loss = 1.0 * tok_kl + 0.5 * dur_kl + 2.0 * mse_loss + 1.0 * cos_loss

                tdt_val = 0.0
                if tdt_lattice_weight > 0.0 and batch["lattice_specs"]:
                    lat_terms: list[torch.Tensor] = []
                    for b_i, sl, y_arr, ps_gpu in batch["lattice_specs"]:
                        term = TDTLoss.apply(enc_s[b_i, :sl], ps_gpu, joint_out_w_gpu, joint_out_b_gpu, y_arr, True)
                        w_item = 1.5 if y_arr.size == 0 else 1.0
                        lat_terms.append(term * w_item)
                    lat_mean = torch.stack(lat_terms).mean()
                    loss = loss + tdt_lattice_weight * lat_mean
                    tdt_val = float(lat_mean.detach().item())

                (loss / float(grad_accum)).backward()
                step_loss_val += float(loss.detach().item()) / float(grad_accum)
                step_tdt_val += tdt_val / float(grad_accum)
                step_kl_val += float(tok_kl.detach().item()) / float(grad_accum)

            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                for pg in optimizer.param_groups:
                    lr_pg = float(pg["lr"])
                    decay_sp = lr_pg * l2sp_weight
                    for p in pg["params"]:
                        w0 = anchor_w0.get(p)
                        if w0 is not None:
                            p.add_(w0 - p, alpha=decay_sp)
                for name, p in student.named_parameters():
                    ema_shadow[name].mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)

            running_loss += step_loss_val
            running_tdt += step_tdt_val
            running_kl += step_kl_val

            if step % 50 == 0:
                dt = time.time() - t_loop
                print(
                    f"[h100] step {step:04d}/{total_steps} | loss={running_loss / 50:.4f} "
                    f"(kl={running_kl / 50:.4f}, tdt={running_tdt / 50:.4f}) | lr_mult={lr_mult:.3f} | {dt:.1f}s/50st",
                    flush=True,
                )
                running_loss = 0.0
                running_tdt = 0.0
                running_kl = 0.0
                t_loop = time.time()

            if step % eval_every == 0 or step == total_steps:
                with torch.no_grad():
                    live_backup = {name: p.detach().clone() for name, p in student.named_parameters()}
                    for name, p in student.named_parameters():
                        p.copy_(ema_shadow[name])
                    student.refresh_q4_centroids()
                    v_metrics = evaluate_validation(f"ema_step_{step}")
                    v_metrics["step"] = step
                    history.append(v_metrics)
                    if (
                        v_metrics["nonspeech_hallucinated_tokens"] == 0
                        and float(v_metrics["composite_score"]) < best_score
                    ):
                        best_score = float(v_metrics["composite_score"])
                        best_step = step
                        best_state = {k: v.detach().cpu().clone() for k, v in ema_shadow.items()}
                        print(
                            f"[h100] *** New best EMA checkpoint at step {step} (score={best_score:.4f}) ***",
                            flush=True,
                        )
                    for name, p in student.named_parameters():
                        p.copy_(live_backup[name])
                    student.refresh_q4_centroids()

        with torch.no_grad():
            for name, p in student.named_parameters():
                p.copy_(best_state[name].to(p.device))
            exported_tensors = student.export_to_safetensors_dict(base_weights)

        run_dir = Path(f"/vol/runs/{run_id}")
        run_dir.mkdir(parents=True, exist_ok=True)
        out_st = run_dir / "model.safetensors"
        save_file(
            {k: np.ascontiguousarray(v) for k, v in exported_tensors.items()},
            str(out_st),
            metadata={"run_id": run_id, "best_step": str(best_step), "ln_guard": "all"},
        )
        out_sha = hashlib.sha256(out_st.read_bytes()).hexdigest()
        report = {
            "run_id": run_id,
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_s": round(time.time() - t0, 1),
            "total_steps": total_steps,
            "best_step": best_step,
            "best_composite_score": best_score,
            "init_val": val0,
            "best_val": next((h for h in history if h.get("step") == best_step), val0),
            "history": history,
            "model_remote_path": f"runs/{run_id}/model.safetensors",
            "model_sha256": out_sha,
            "model_bytes": out_st.stat().st_size,
        }
        (run_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        vol.commit()
        print(
            f"[h100] Finished run_id={run_id} in {report['elapsed_s']}s -> best_step={best_step}, sha256={out_sha}",
            flush=True,
        )
        return report


def _build_train_worker_specs(scale: float = 1.0) -> list[dict[str, Any]]:
    fleurs_cfg = {"en": "en_us", "de": "de_de", "fr": "fr_fr", "es": "es_419", "it": "it_it", "nl": "nl_nl"}
    quotas = {
        "en": (int(round(2000 * scale)), int(round(650 * scale)), 90),
        "it": (int(round(2000 * scale)), int(round(600 * scale)), 90),
        "de": (int(round(1200 * scale)), int(round(380 * scale)), 70),
        "fr": (int(round(1200 * scale)), int(round(380 * scale)), 70),
        "es": (int(round(1200 * scale)), int(round(380 * scale)), 70),
        "nl": (int(round(1200 * scale)), int(round(380 * scale)), 70),
    }
    specs: list[dict[str, Any]] = []
    for lang, (tot, q_n, val_n) in quotas.items():
        sources: list[dict[str, Any]] = [
            {"repo": "google/fleurs", "config": fleurs_cfg[lang], "text_col": "raw_transcription", "max_shards": 8},
            {"repo": "fixie-ai/common_voice_17_0", "config": lang, "text_col": "sentence", "max_shards": 28},
            {"repo": "facebook/voxpopuli", "config": lang, "text_col": "raw_text", "max_shards": 14},
            {
                "repo": "fixie-ai/common_voice_17_0",
                "config": lang,
                "text_col": "sentence",
                "max_shards": 65,
                "only_questions": True,
            },
        ]
        if lang == "en":
            sources.insert(
                2,
                {
                    "repo": "distil-whisper/earnings22",
                    "config": "chunked",
                    "text_col": "transcription",
                    "max_shards": 10,
                },
            )
        specs.append(
            {
                "lang": lang,
                "total_clips": tot,
                "interrogative_clips": q_n,
                "val_clips": val_n,
                "sources": sources,
            }
        )

    specs.append(
        {
            "lang": "de+en",
            "total_clips": int(round(1400 * scale)),
            "interrogative_clips": int(round(240 * scale)),
            "val_clips": 80,
            "sources": [
                {"repo": "google/fleurs", "config": "de_de", "text_col": "raw_transcription", "max_shards": 8},
                {"repo": "fixie-ai/common_voice_17_0", "config": "de", "text_col": "sentence", "max_shards": 65},
                {"repo": "facebook/voxpopuli", "config": "de", "text_col": "raw_text", "max_shards": 25},
            ],
        }
    )
    return specs


def _collect_local_disallow_with_locked_eval() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "python"))
    from ane_weights import asr_metrics as am
    from ane_weights.corpus_audit import collect_builtin_splits
    from ane_weights.policy import default_cache_dir

    tr_splits, ev_splits = collect_builtin_splits()
    exact_set: set[tuple[str, ...]] = set()
    ngram_list: list[list[list[str]]] = []
    sha_set: set[str] = set()

    def _add_text(txt: str, lang_hint: str) -> None:
        sc_lang = lang_hint if lang_hint in am.SUPPORTED_NORM_LANGUAGES else "detect"
        for words in (list(am.normalize_asr_words(txt, lang=sc_lang)), _simple_norm_words(txt)):
            if words:
                exact_set.add(tuple(words))
                if len(words) >= 4:
                    ngram_list.append([list(g) for g in sorted(_word_ngrams(words, 4))])

    for group in (tr_splits, ev_splits):
        for entries in group.values():
            for e in entries:
                _add_text(e.text, e.lang)

    locked_manifest = default_cache_dir() / "corpora" / BENCHMARK_NAME / "manifest.json"
    if not locked_manifest.is_file():
        raise FileNotFoundError(f"Locked evaluation manifest required before training: {locked_manifest}")
    mdata = json.loads(locked_manifest.read_text(encoding="utf-8"))
    for clip in mdata["clips"]:
        if clip.get("wav_sha256"):
            sha_set.add(str(clip["wav_sha256"]).lower())
        _add_text(str(clip["ref"]), str(clip.get("lang", "detect")))

    fixture = repo_root / "tests" / "fixtures" / "sample_en.wav"
    if fixture.is_file():
        sha_set.add(hashlib.sha256(fixture.read_bytes()).hexdigest())
    ls_human = default_cache_dir() / "librispeech_human"
    if ls_human.is_dir():
        for wav_p in ls_human.rglob("*.wav"):
            sha_set.add(hashlib.sha256(wav_p.read_bytes()).hexdigest())

    return {
        "exact_norm": [list(x) for x in sorted(exact_set)],
        "ngrams": ngram_list,
        "wav_sha256": sorted(sha_set),
        "locked_eval_clips": len(mdata["clips"]),
    }


def _sync_base_model_to_volume() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "python"))
    from ane_weights.policy import default_cache_dir, default_model_dir

    model_dir = default_model_dir()
    lut_dir = default_cache_dir() / "ane_silicon_vectors"
    ls_proc = subprocess.run(
        ["uvx", "modal", "volume", "ls", VOLUME_NAME, "base_model"],
        capture_output=True,
        text=True,
        check=False,
    )
    existing = ls_proc.stdout if ls_proc.returncode == 0 else ""

    for fname in ("model.safetensors", "tokenizer.model", "tokenizer.vocab", "config.json"):
        src = model_dir / fname
        if not src.is_file():
            if fname == "config.json":
                continue
            raise FileNotFoundError(f"Missing {src}")
        if fname in existing:
            print(f"[modal-sync] base_model/{fname} already present on {VOLUME_NAME}", flush=True)
            continue
        print(
            f"[modal-sync] Uploading {src} ({src.stat().st_size / 1e6:.1f} MB) -> {VOLUME_NAME}:base_model/{fname} ...",
            flush=True,
        )
        subprocess.run(
            ["uvx", "modal", "volume", "put", "--force", VOLUME_NAME, str(src), f"base_model/{fname}"],
            check=True,
        )

    if not lut_dir.is_dir():
        raise FileNotFoundError(f"Missing M4 Max silicon vectors directory: {lut_dir}")
    for lut_file in sorted(lut_dir.glob("*.npz")):
        print(
            f"[modal-sync] Uploading silicon LUT {lut_file.name} -> {VOLUME_NAME}:base_model/luts/{lut_file.name}",
            flush=True,
        )
        subprocess.run(
            [
                "uvx",
                "modal",
                "volume",
                "put",
                "--force",
                VOLUME_NAME,
                str(lut_file),
                f"base_model/luts/{lut_file.name}",
            ],
            check=True,
        )


if modal is not None:

    @app.local_entrypoint()
    def main(
        out_dir: str = "/tmp/ane_retrained_h100_v1",
        run_id: str = "parakeet_h100_ane_qat_v1",
        total_steps: int = 1500,
        batch_size: int = 8,
        grad_accum: int = 2,
        peak_lr: float = 1.4e-5,
        tdt_lattice_weight: float = 0.70,
        corpus_scale: float = 1.0,
    ) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(repo_root / "python"))
        from ane_weights.policy import default_model_dir

        _sync_base_model_to_volume()
        disallow = _collect_local_disallow_with_locked_eval()
        specs = _build_train_worker_specs(scale=corpus_scale)
        print(
            f"[modal-retrain] Launching 7 parallel split='train' human corpus workers "
            f"(blocking {disallow['locked_eval_clips']} locked eval clips, exact={len(disallow['exact_norm'])}, "
            f"ngrams={len(disallow['ngrams'])}) ...",
            flush=True,
        )
        strata_manifests = list(extract_train_stratum_worker.map(specs, kwargs={"disallow": disallow}))
        tot_tr = sum(len(s["train_clips"]) for s in strata_manifests)
        tot_val = sum(len(s["val_clips"]) for s in strata_manifests)
        print(
            f"[modal-retrain] Corpus ready: {tot_tr} train clips + {tot_val} val clips. Launching H100 trainer ...",
            flush=True,
        )

        report = train_parakeet_h100.remote(
            strata_manifests,
            run_id,
            total_steps=total_steps,
            batch_size=batch_size,
            grad_accum=grad_accum,
            peak_lr=peak_lr,
            tdt_lattice_weight=tdt_lattice_weight,
        )
        print(f"[modal-retrain] H100 Training Report:\n{json.dumps(report, indent=2)}", flush=True)

        dst_dir = Path(out_dir).expanduser().resolve()
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_st = dst_dir / "model.safetensors"
        if dst_st.exists():
            dst_st.unlink()
        print(f"[modal-retrain] Downloading {report['model_remote_path']} -> {dst_st} ...", flush=True)
        modal_bin = shutil.which("modal")
        dl_cmd = (
            [modal_bin, "volume", "get", "--force", VOLUME_NAME, report["model_remote_path"], str(dst_st)]
            if modal_bin
            else [
                sys.executable,
                "-m",
                "modal",
                "volume",
                "get",
                "--force",
                VOLUME_NAME,
                report["model_remote_path"],
                str(dst_st),
            ]
        )
        subprocess.run(dl_cmd, check=True)
        dl_sha = hashlib.sha256(dst_st.read_bytes()).hexdigest()
        if dl_sha != report["model_sha256"]:
            raise RuntimeError(f"Downloaded model.safetensors SHA-256 mismatch: {dl_sha} != {report['model_sha256']}")

        src_model_dir = default_model_dir()
        for companion in ("tokenizer.model", "tokenizer.vocab", "config.json"):
            c_src = src_model_dir / companion
            if c_src.is_file():
                shutil.copy2(c_src, dst_dir / companion)
        (dst_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[modal-retrain] Verified checkpoint saved to {dst_dir} (SHA-256 {dl_sha})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Local self-test entrypoint for modal_retrain_parakeet.py")
    ap.add_argument("--self-test", action="store_true", help="Run C++ OpenMP TDT + PyTorch ANE-STE self-tests")
    cli_args = ap.parse_args()
    if cli_args.self_test:
        run_self_tests()
    else:
        print("Run via Modal: uv run --with modal modal run scripts/modal_retrain_parakeet.py")
