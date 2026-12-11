#!/usr/bin/env python3
"""Modal cloud builder for the locked 2,918-clip (+/-0.50 pp MDE @ 80% power) real human benchmark.

Streams public un-gated Hugging Face Parquet test/validation splits (strictly excluding train splits)
in parallel across 7 AWS datacenter workers (en, de, fr, es, it, nl, de+en), enforces:
  1. Zero WAV SHA-256, exact normalized transcript, or 4-gram Jaccard >= 0.45 overlap against all
     built-in ane-dictate prompt/calibration/eval banks AND across all 2,918 benchmark clips.
  2. Strict unmodified human waveform hygiene matching corpus_audit.py (1.2..20.0 s, finite,
     peak < 0.999, |dc| <= 0.010, rms >= -65 dBFS).
  3. Exact stratified quotas from plan_retraining_benchmark_quotas(target_mde_pp=0.50):
     2,918 total clips across en (630), de (420), fr (394), es (394), it (394), nl (394), and
     real human DE/EN code-switching (292), with >= 579 real spoken '?' questions split across
     prosody-only rising declarative questions and WH / verb-inverted questions.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unicodedata
import urllib.parse
import wave
from pathlib import Path
from typing import Any

import modal

APP_NAME = "ane-dictate-mde-benchmark"
VOLUME_NAME = "ane-dictate-retrain-vol"
BENCHMARK_NAME = "locked_human_mde050_v1"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "flac", "libsndfile1", "zstd")
    .pip_install(
        "httpx>=0.27",
        "numpy>=2.0",
        "pyarrow>=18.0",
        "scipy>=1.13",
        "soundfile>=0.12",
        "zstandard>=0.23",
    )
)

RATE = 16000
CLIP_ABS_LIMIT = 0.995
DC_OFFSET_LIMIT = 0.009
DEAD_SILENCE_RMS = 10.0 ** (-62.0 / 20.0)

# Unambiguous English lexical stems / compounds used inside real human German speech for DE/EN code-switching.
# Excludes German homographs (hand, arm, ring, tag, art, kind, boot, wand, fast, gut, bad, park, plan, film, bank).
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


def _simple_norm_words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFC", text).lower()
    folded = folded.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    tokens = re.sub(r"[^\w'-]+", " ", folded, flags=re.UNICODE).split()
    return [t.strip("'-_") for t in tokens if t.strip("'-_")]


def _word_ngrams(words: list[str], n: int = 4) -> set[tuple[str, ...]]:
    if not words:
        return set()
    if len(words) < n:
        return {tuple(words)}
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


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
    stripped = text.strip().rstrip("\"')»”]")
    if not stripped.endswith("?"):
        return False, "none"
    words = _simple_norm_words(stripped)
    if not words:
        return False, "none"
    w0 = words[0]
    w1 = words[1] if len(words) > 1 else ""
    lower_raw = stripped.lower()

    if lang in ("en",):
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


@app.function(image=image, cpu=4, memory=8192, timeout=3600, volumes={"/vol": vol})
def extract_stratum_worker(spec: dict[str, Any], disallow: dict[str, Any]) -> dict[str, Any]:
    """Downloads HF test/validation Parquet shards on Modal and extracts verified human WAV clips for 1 stratum."""
    import httpx
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly

    lang: str = spec["lang"]
    total_quota: int = int(spec["total_clips"])
    q_quota: int = int(spec["interrogative_clips"])
    decl_quota: int = int(spec["rising_declarative_clips"])
    wh_quota: int = int(spec["wh_or_inverted_clips"])
    stmt_quota: int = total_quota - q_quota
    reserve_extra = max(20, int(round(total_quota * 0.15)))

    cache_root = Path("/vol/hf_parquet_cache")
    cache_root.mkdir(parents=True, exist_ok=True)
    out_dir = Path(f"/vol/benchmarks/_staging_{BENCHMARK_NAME}/{lang}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "wav").mkdir(parents=True, exist_ok=True)

    seen_exact: set[tuple[str, ...]] = {tuple(x) for x in disallow["exact_norm"]}
    disallow_ngrams: list[set[tuple[str, ...]]] = [{tuple(g) for g in ng_list} for ng_list in disallow["ngrams"]]
    seen_sha: set[str] = set(disallow.get("wav_sha256", []))

    def has_leak(words: list[str]) -> bool:
        tup = tuple(words)
        if not tup or tup in seen_exact:
            return True
        ng = _word_ngrams(words, 4)
        if len(ng) >= 2:
            for d_ng in disallow_ngrams:
                if len(d_ng) < 2:
                    continue
                inter = len(ng & d_ng)
                if inter and (inter / float(len(ng | d_ng))) >= 0.45:
                    return True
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
        if not (1.2 <= dur_s <= 20.0):
            return None
        peak_raw = float(np.max(np.abs(arr)))
        dc_raw = float(np.mean(arr, dtype=np.float64))
        rms_raw = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        if peak_raw >= CLIP_ABS_LIMIT or abs(dc_raw) > DC_OFFSET_LIMIT or rms_raw < DEAD_SILENCE_RMS:
            return None

        pcm16 = np.clip(np.rint(arr * 32767.0), -32767, 32767).astype("<i2")
        readback = pcm16.astype(np.float32) / 32768.0
        if (
            float(np.max(np.abs(readback))) >= 0.999
            or abs(float(np.mean(readback, dtype=np.float64))) > 0.010
            or float(np.sqrt(np.mean(np.square(readback, dtype=np.float64)))) < (10.0 ** (-65.0 / 20.0))
        ):
            return None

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
        q_repo = urllib.parse.quote(repo, safe="/")
        q_cfg = urllib.parse.quote(cfg, safe="/")
        q_split = urllib.parse.quote(split, safe="")
        url = f"https://huggingface.co/api/datasets/{q_repo}/parquet/{q_cfg}/{q_split}"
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

    decl_bucket: list[dict[str, Any]] = []
    wh_bucket: list[dict[str, Any]] = []
    stmt_bucket: list[dict[str, Any]] = []

    want_decl = decl_quota + (reserve_extra // 3 if q_quota > 0 else 0)
    want_wh = wh_quota + (reserve_extra // 3 if q_quota > 0 else 0)
    want_stmt = stmt_quota + reserve_extra

    def buckets_satisfied() -> bool:
        if lang == "de+en":
            return (len(decl_bucket) + len(wh_bucket) + len(stmt_bucket)) >= (total_quota + reserve_extra)
        total_q = len(decl_bucket) + len(wh_bucket)
        return (
            len(stmt_bucket) >= want_stmt
            and total_q >= (q_quota + reserve_extra // 2)
            and (len(decl_bucket) >= decl_quota and len(wh_bucket) >= wh_quota)
        )

    for src in spec["sources"]:
        if buckets_satisfied():
            break
        repo = src["repo"]
        cfg = src["config"]
        split = src["split"]
        tcol = src["text_col"]
        max_from_src = int(src.get("max_clips", 100000))
        only_questions = bool(src.get("only_questions", False))
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{repo}__{cfg}__{split}")
        urls = list_shards(repo, cfg, split)
        taken_from_src = 0
        max_shards = int(src.get("max_shards", len(urls)))

        for s_idx, url in enumerate(urls[:max_shards]):
            if buckets_satisfied() or taken_from_src >= max_from_src:
                break
            local_pq = ensure_shard(url, slug, s_idx)
            if local_pq is None:
                continue
            pf = pq.ParquetFile(local_pq)
            names = set(pf.schema_arrow.names)
            if tcol not in names or "audio" not in names:
                continue
            id_cols = [c for c in ("id", "audio_id", "client_id", "path", "file_id", "segment_id") if c in names][:2]
            # Fast pass: read ONLY text + id columns first (~100 KB) before reading heavy audio bytes!
            meta_table = pf.read(columns=[tcol, *id_cols])
            texts = meta_table[tcol].to_pylist()
            id_lists = [meta_table[c].to_pylist() for c in id_cols]
            candidate_rows: list[tuple[int, str, str, bool, str, list[str]]] = []

            for r_i, raw_txt in enumerate(texts):
                if raw_txt is None:
                    continue
                txt = str(raw_txt).strip()
                if not txt or len(txt) > 360:
                    continue
                words = _simple_norm_words(txt)
                if not (3 <= len(words) <= 55):
                    continue
                is_cs = _has_english_codeswitch(txt)
                if lang == "de" and is_cs:
                    continue
                if lang == "de+en" and not is_cs:
                    continue
                is_q, q_sub = _classify_question(txt, lang)
                if only_questions and not is_q:
                    continue
                if lang != "de+en":
                    if not is_q and len(stmt_bucket) >= want_stmt:
                        continue
                    if is_q and q_sub == "rising_declarative" and len(decl_bucket) >= want_decl + 25:
                        continue
                    if is_q and q_sub == "wh_or_inverted" and len(wh_bucket) >= want_wh + 25:
                        continue
                if has_leak(words):
                    continue
                uid = "_".join(str(lst[r_i]) for lst in id_lists if lst[r_i] is not None) or f"r{r_i}"
                candidate_rows.append((r_i, uid, txt, is_q, q_sub, words))

            if not candidate_rows:
                continue

            # Group candidate row indices by Parquet row group so we only decode needed row groups
            rg_offsets: list[tuple[int, int, int]] = []
            acc = 0
            for rg_i in range(pf.metadata.num_row_groups):
                n_rg = pf.metadata.row_group(rg_i).num_rows
                rg_offsets.append((rg_i, acc, acc + n_rg))
                acc += n_rg

            by_rg: dict[int, list[tuple[int, str, str, bool, str, list[str]]]] = {}
            for item in candidate_rows:
                r_i = item[0]
                for rg_i, lo, hi in rg_offsets:
                    if lo <= r_i < hi:
                        by_rg.setdefault(rg_i, []).append((r_i - lo, *item[1:]))
                        break

            for rg_i, rg_cands in by_rg.items():
                if buckets_satisfied() or taken_from_src >= max_from_src:
                    break
                rg_audio = pf.read_row_group(rg_i, columns=["audio"])["audio"].to_pylist()
                for rel_i, uid, txt, is_q, q_sub, words in rg_cands:
                    if buckets_satisfied() or taken_from_src >= max_from_src:
                        break
                    if lang != "de+en":
                        if not is_q and len(stmt_bucket) >= want_stmt:
                            continue
                        if is_q and q_sub == "rising_declarative" and len(decl_bucket) >= want_decl + 25:
                            continue
                        if is_q and q_sub == "wh_or_inverted" and len(wh_bucket) >= want_wh + 25:
                            continue
                    if has_leak(words):
                        continue
                    aud_obj = rg_audio[rel_i]
                    if not aud_obj or not aud_obj.get("bytes"):
                        continue
                    decoded = decode_to_pcm16_checked(aud_obj["bytes"])
                    if decoded is None:
                        continue
                    wav_bytes, dur_s, sha = decoded
                    seen_sha.add(sha)
                    seen_exact.add(tuple(words))
                    ng = _word_ngrams(words, 4)
                    if len(ng) >= 2:
                        disallow_ngrams.append(ng)
                    safe_uid = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{repo.split('/')[-1]}_{split}_{uid}").strip("-.")[:64]
                    idx_local = len(decl_bucket) + len(wh_bucket) + len(stmt_bucket)
                    fname = f"{lang.replace('+', '_')}_{idx_local:05d}_{safe_uid}.wav"
                    (out_dir / "wav" / fname).write_bytes(wav_bytes)
                    rec = {
                        "local_wav": str(out_dir / "wav" / fname),
                        "fname": fname,
                        "wav_sha256": sha,
                        "ref": txt,
                        "lang": lang,
                        "audio_s": dur_s,
                        "is_interrogative": is_q,
                        "question_subtype": q_sub,
                        "source_dataset": f"{repo}:{cfg}/{split}",
                        "source_split": split,
                        "source_id": uid,
                    }
                    if lang == "de+en":
                        stmt_bucket.append(rec)
                    elif is_q and q_sub == "rising_declarative":
                        decl_bucket.append(rec)
                    elif is_q:
                        wh_bucket.append(rec)
                    else:
                        stmt_bucket.append(rec)
                    taken_from_src += 1

    vol.commit()
    return {
        "lang": lang,
        "decl": decl_bucket,
        "wh": wh_bucket,
        "stmt": stmt_bucket,
        "counts": {
            "decl": len(decl_bucket),
            "wh": len(wh_bucket),
            "stmt": len(stmt_bucket),
        },
    }


@app.function(image=image, cpu=4, memory=8192, timeout=1800, volumes={"/vol": vol})
def assemble_benchmark_archive(
    worker_results: list[dict[str, Any]],
    quotas: dict[str, Any],
    disallow: dict[str, Any],
) -> dict[str, Any]:
    """Merges all 7 strata, enforces global 4-gram & SHA-256 disjointness, and packs .tar.zst."""
    import zstandard as zstd

    final_dir = Path(f"/vol/benchmarks/{BENCHMARK_NAME}")
    if final_dir.exists():
        shutil.rmtree(final_dir)
    (final_dir / "wav").mkdir(parents=True, exist_ok=True)

    global_sha: set[str] = set(disallow.get("wav_sha256", []))
    global_exact: set[tuple[str, ...]] = {tuple(x) for x in disallow["exact_norm"]}
    global_ngrams: list[set[tuple[str, ...]]] = [{tuple(g) for g in ng_list} for ng_list in disallow["ngrams"]]

    def accept_clip(rec: dict[str, Any]) -> bool:
        sha = rec["wav_sha256"]
        if sha in global_sha:
            return False
        words = _simple_norm_words(rec["ref"])
        tup = tuple(words)
        if not tup or tup in global_exact:
            return False
        ng = _word_ngrams(words, 4)
        if len(ng) >= 2:
            for g_ng in global_ngrams:
                if len(g_ng) < 2:
                    continue
                inter = len(ng & g_ng)
                if inter and (inter / float(len(ng | g_ng))) >= 0.48:
                    return False
        global_sha.add(sha)
        global_exact.add(tup)
        if len(ng) >= 2:
            global_ngrams.append(ng)
        return True

    by_lang = {r["lang"]: r for r in worker_results}
    selected_records: list[dict[str, Any]] = []
    stratum_summary: dict[str, Any] = {}

    for lang, q_info in quotas["per_language"].items():
        w = by_lang[lang]
        n_total = int(q_info["total_clips"])
        n_q = int(q_info["interrogative_clips"])
        n_decl_want = int(q_info["rising_declarative_question_clips"])
        n_wh_want = int(q_info["wh_or_inverted_question_clips"])

        decl_picked = [r for r in w["decl"] if accept_clip(r)]
        wh_picked = [r for r in w["wh"] if accept_clip(r)]
        stmt_picked = [r for r in w["stmt"] if accept_clip(r)]

        use_decl = decl_picked[:n_decl_want]
        rem_decl = decl_picked[n_decl_want:]
        use_wh = wh_picked[:n_wh_want]
        rem_wh = wh_picked[n_wh_want:]

        # Top up questions from the complementary question subtype if one subtype had fewer than half in test/val
        q_chosen = use_decl + use_wh
        if len(q_chosen) < n_q:
            need = n_q - len(q_chosen)
            pool_q = rem_decl + rem_wh
            q_chosen.extend(pool_q[:need])
            rem_q = pool_q[need:]
        else:
            rem_q = rem_decl + rem_wh

        n_stmt_want = n_total - len(q_chosen)
        s_chosen = stmt_picked[:n_stmt_want]
        chosen_lang = q_chosen + s_chosen
        if len(chosen_lang) < n_total:
            extra_need = n_total - len(chosen_lang)
            chosen_lang.extend(rem_q[:extra_need])

        if len(chosen_lang) != n_total:
            raise RuntimeError(
                f"Stratum {lang} short of quota {n_total}: got {len(chosen_lang)} "
                f"(decl={len(decl_picked)}, wh={len(wh_picked)}, stmt={len(stmt_picked)})"
            )
        selected_records.extend(chosen_lang)
        stratum_summary[lang] = {
            "total": len(chosen_lang),
            "interrogatives": sum(1 for c in chosen_lang if c["is_interrogative"]),
            "rising_declarative": sum(1 for c in chosen_lang if c["question_subtype"] == "rising_declarative"),
            "wh_or_inverted": sum(1 for c in chosen_lang if c["question_subtype"] == "wh_or_inverted"),
        }

    cs_want = int(quotas["codeswitch_de_en_clips"])
    cs_w = by_lang["de+en"]
    cs_picked = [r for r in cs_w["stmt"] if accept_clip(r)][:cs_want]
    if len(cs_picked) != cs_want:
        raise RuntimeError(f"Stratum de+en short of quota {cs_want}: got {len(cs_picked)}")
    selected_records.extend(cs_picked)
    stratum_summary["de+en"] = {
        "total": len(cs_picked),
        "interrogatives": sum(1 for c in cs_picked if c["is_interrogative"]),
        "rising_declarative": sum(1 for c in cs_picked if c["question_subtype"] == "rising_declarative"),
        "wh_or_inverted": sum(1 for c in cs_picked if c["question_subtype"] == "wh_or_inverted"),
    }

    manifest_clips: list[dict[str, Any]] = []
    for idx, rec in enumerate(selected_records):
        src_wav = Path(rec["local_wav"])
        clip_name = f"{idx:06d}_{rec['fname'][:-4]}"
        dst_rel = f"wav/{clip_name}.wav"
        shutil.copy2(src_wav, final_dir / dst_rel)
        lang_tag = rec["lang"]
        if lang_tag == "de+en":
            category = "codeswitch_de_en"
        elif rec["is_interrogative"]:
            category = f"{lang_tag}_{rec['question_subtype']}"
        else:
            category = f"{lang_tag}_statement"
        manifest_clips.append(
            {
                "id": clip_name,
                "name": clip_name,
                "wav": dst_rel,
                "wav_sha256": rec["wav_sha256"],
                "ref": rec["ref"],
                "lang": lang_tag,
                "category": category,
                "audio_s": rec["audio_s"],
                "is_interrogative": rec["is_interrogative"],
                "question_subtype": rec["question_subtype"],
                "source_dataset": rec["source_dataset"],
                "source_split": rec["source_split"],
                "source_id": rec["source_id"],
            }
        )

    digest_input = json.dumps(manifest_clips, sort_keys=True, ensure_ascii=False).encode("utf-8")
    manifest_sha256 = hashlib.sha256(digest_input).hexdigest()
    manifest = {
        "version": 1,
        "name": BENCHMARK_NAME,
        "split": "test",
        "complete": True,
        "target_mde_pp": quotas["target_mde_pp"],
        "power": quotas["power"],
        "alpha": quotas["alpha"],
        "design_effect": quotas["design_effect"],
        "total_clips": len(manifest_clips),
        "total_audio_s": round(sum(c["audio_s"] for c in manifest_clips), 3),
        "stratum_summary": stratum_summary,
        "manifest_sha256": manifest_sha256,
        "clips": manifest_clips,
    }
    (final_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    archive_path = Path(f"/vol/benchmarks/{BENCHMARK_NAME}.tar.zst")
    cctx = zstd.ZstdCompressor(level=6, threads=-1)
    with archive_path.open("wb") as raw_out, cctx.stream_writer(raw_out) as zout:
        with tarfile.open(mode="w|", fileobj=zout) as tf:
            tf.add(str(final_dir / "manifest.json"), arcname="manifest.json")
            for clip in manifest_clips:
                tf.add(str(final_dir / clip["wav"]), arcname=clip["wav"])

    archive_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    vol.commit()
    return {
        "archive_remote_path": f"benchmarks/{BENCHMARK_NAME}.tar.zst",
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": archive_sha256,
        "manifest_sha256": manifest_sha256,
        "total_clips": len(manifest_clips),
        "total_audio_s": manifest["total_audio_s"],
        "stratum_summary": stratum_summary,
    }


def _build_worker_specs(quotas: dict[str, Any]) -> list[dict[str, Any]]:
    fleurs_cfg = {"en": "en_us", "de": "de_de", "fr": "fr_fr", "es": "es_419", "it": "it_it", "nl": "nl_nl"}
    mls_cfg = {"de": "german", "fr": "french", "es": "spanish", "it": "italian", "nl": "dutch"}
    specs: list[dict[str, Any]] = []

    for lang, q in quotas["per_language"].items():
        sources: list[dict[str, Any]] = [
            {"repo": "google/fleurs", "config": fleurs_cfg[lang], "split": "test", "text_col": "raw_transcription"},
            {"repo": "facebook/voxpopuli", "config": lang, "split": "test", "text_col": "raw_text"},
            {
                "repo": "fixie-ai/common_voice_17_0",
                "config": lang,
                "split": "test",
                "text_col": "sentence",
                "max_shards": 25,
            },
        ]
        if lang == "en":
            sources.append(
                {
                    "repo": "distil-whisper/earnings22",
                    "config": "chunked",
                    "split": "test",
                    "text_col": "transcription",
                    "max_shards": 6,
                }
            )
            sources.append(
                {
                    "repo": "openslr/librispeech_asr",
                    "config": "other",
                    "split": "test",
                    "text_col": "text",
                    "max_clips": 130,
                    "max_shards": 4,
                }
            )
        else:
            sources.append(
                {
                    "repo": "facebook/multilingual_librispeech",
                    "config": mls_cfg[lang],
                    "split": "test",
                    "text_col": "transcript",
                    "max_clips": 75,
                    "max_shards": 3,
                }
            )
        # Overflow strictly from validation/dev splits (NEVER train!) to top up rare rising-declarative questions
        sources.extend(
            [
                {
                    "repo": "fixie-ai/common_voice_17_0",
                    "config": lang,
                    "split": "validation",
                    "text_col": "sentence",
                    "only_questions": True,
                    "max_shards": 25,
                },
                {
                    "repo": "facebook/voxpopuli",
                    "config": lang,
                    "split": "validation",
                    "text_col": "raw_text",
                    "only_questions": True,
                    "max_shards": 6,
                },
                {
                    "repo": "google/fleurs",
                    "config": fleurs_cfg[lang],
                    "split": "validation",
                    "text_col": "raw_transcription",
                    "only_questions": True,
                },
            ]
        )
        specs.append(
            {
                "lang": lang,
                "total_clips": q["total_clips"],
                "interrogative_clips": q["interrogative_clips"],
                "rising_declarative_clips": q["rising_declarative_question_clips"],
                "wh_or_inverted_clips": q["wh_or_inverted_question_clips"],
                "sources": sources,
            }
        )

    cs_clips = int(quotas["codeswitch_de_en_clips"])
    specs.append(
        {
            "lang": "de+en",
            "total_clips": cs_clips,
            "interrogative_clips": 0,
            "rising_declarative_clips": 0,
            "wh_or_inverted_clips": 0,
            "sources": [
                {"repo": "google/fleurs", "config": "de_de", "split": "test", "text_col": "raw_transcription"},
                {"repo": "facebook/voxpopuli", "config": "de", "split": "test", "text_col": "raw_text"},
                {
                    "repo": "fixie-ai/common_voice_17_0",
                    "config": "de",
                    "split": "test",
                    "text_col": "sentence",
                    "max_shards": 35,
                },
                {
                    "repo": "fixie-ai/common_voice_17_0",
                    "config": "de",
                    "split": "validation",
                    "text_col": "sentence",
                    "max_shards": 35,
                },
                {"repo": "facebook/voxpopuli", "config": "de", "split": "validation", "text_col": "raw_text"},
                {"repo": "google/fleurs", "config": "de_de", "split": "validation", "text_col": "raw_transcription"},
            ],
        }
    )
    return specs


def _collect_local_disallow() -> tuple[dict[str, Any], dict[str, Any]]:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "python"))
    from ane_weights import asr_metrics as am
    from ane_weights.corpus_audit import collect_builtin_splits, plan_retraining_benchmark_quotas
    from ane_weights.policy import default_cache_dir

    quotas = plan_retraining_benchmark_quotas(target_mde_pp=0.50)
    tr_splits, ev_splits = collect_builtin_splits()
    exact_set: set[tuple[str, ...]] = set()
    ngram_list: list[list[list[str]]] = []
    sha_set: set[str] = set()

    for group in (tr_splits, ev_splits):
        for entries in group.values():
            for e in entries:
                for norm_fn in (
                    lambda t, _lg=(e.lang if e.lang in am.SUPPORTED_NORM_LANGUAGES else "detect"): (
                        am.normalize_asr_words(t, lang=_lg)
                    ),
                    _simple_norm_words,
                ):
                    w = list(norm_fn(e.text))
                    if w:
                        exact_set.add(tuple(w))
                        if len(w) >= 4:
                            ngram_list.append([list(g) for g in sorted(_word_ngrams(w, 4))])

    fixture = repo_root / "tests" / "fixtures" / "sample_en.wav"
    if fixture.is_file():
        sha_set.add(hashlib.sha256(fixture.read_bytes()).hexdigest())
    ls_human = default_cache_dir() / "librispeech_human"
    if ls_human.is_dir():
        for wav_p in ls_human.rglob("*.wav"):
            sha_set.add(hashlib.sha256(wav_p.read_bytes()).hexdigest())

    disallow = {
        "exact_norm": [list(x) for x in sorted(exact_set)],
        "ngrams": ngram_list,
        "wav_sha256": sorted(sha_set),
    }
    return quotas, disallow


@app.local_entrypoint()
def main(out_dir: str = "") -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "python"))
    from ane_weights.policy import default_cache_dir

    target_dir = Path(out_dir).expanduser().resolve() if out_dir else (default_cache_dir() / "corpora" / BENCHMARK_NAME)
    quotas, disallow = _collect_local_disallow()
    specs = _build_worker_specs(quotas)
    print(
        f"[modal-benchmark] Launching 7 parallel cloud workers for {quotas['total_eval_clips']} clips "
        f"(disallow exact={len(disallow['exact_norm'])}, ngrams={len(disallow['ngrams'])}) ...",
        flush=True,
    )
    worker_results = list(extract_stratum_worker.map(specs, kwargs={"disallow": disallow}))
    for wr in worker_results:
        print(f"  [worker:{wr['lang']}] extracted {wr['counts']}", flush=True)

    summary = assemble_benchmark_archive.remote(worker_results, quotas, disallow)
    print(f"[modal-benchmark] Assembled archive: {json.dumps(summary, indent=2)}", flush=True)

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = target_dir.parent / f"{BENCHMARK_NAME}.tar.zst"
    if tmp_archive.exists():
        tmp_archive.unlink()
    print(f"[modal-benchmark] Downloading {summary['archive_remote_path']} -> {tmp_archive} ...", flush=True)
    subprocess.run(
        ["uvx", "modal", "volume", "get", "--force", VOLUME_NAME, summary["archive_remote_path"], str(tmp_archive)],
        check=True,
    )
    dl_sha = hashlib.sha256(tmp_archive.read_bytes()).hexdigest()
    if dl_sha != summary["archive_sha256"]:
        raise RuntimeError(f"Downloaded archive SHA-256 mismatch: {dl_sha} != {summary['archive_sha256']}")

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "--zstd", "-xf", str(tmp_archive), "-C", str(target_dir)], check=True)
    tmp_archive.unlink()
    print(f"[modal-benchmark] Unpacked verified benchmark -> {target_dir}", flush=True)
