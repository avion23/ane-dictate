"""Pure-stdlib optimal Levenshtein alignment (Wagner-Fischer, Hirschberg, Myers bit-vector) and word/punct matching."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Sequence
from typing import Any

from ane_weights.asr_text_norm import (
    _TYPED_SPLIT_RE,
    ALL_PUNCT_MARKS,
    normalize_words,
    words_with_terminal_punct,
)

_ALIGN_BITS = 20
_ALIGN_MASK = (1 << _ALIGN_BITS) - 1
_ALIGN_LIMIT = 1 << (_ALIGN_BITS - 1)
_STEP_SUB = (1 << (3 * _ALIGN_BITS)) | (1 << (2 * _ALIGN_BITS))
_STEP_DEL = (1 << (3 * _ALIGN_BITS)) | (1 << _ALIGN_BITS)
_STEP_INS = (1 << (3 * _ALIGN_BITS)) | 1
_HIRSCHBERG_BASE_CELLS = 16_384


def _strip_common_edges(ref: Sequence[Any], hyp: Sequence[Any]) -> tuple[int, int, int]:
    """Returns `(lo, hi_r, hi_h)` trimming exact common prefix and suffix while preserving optimal alignment."""
    n_ref = len(ref)
    n_hyp = len(hyp)
    lo = 0
    lim = n_ref if n_ref < n_hyp else n_hyp
    while lo < lim and ref[lo] == hyp[lo]:
        lo += 1
    hi_r = n_ref
    hi_h = n_hyp
    while hi_r > lo and hi_h > lo and ref[hi_r - 1] == hyp[hi_h - 1]:
        hi_r -= 1
        hi_h -= 1
    return lo, hi_r, hi_h


def _alignment_rows_packed(ref: Sequence[str], hyp: Sequence[str]) -> list[list[int]]:
    """Bit-packed Wagner-Fischer table for canonical `(cost, subs, dels, ins)` lexicographic alignment."""
    n_hyp = len(hyp)
    step_sub = _STEP_SUB
    step_del = _STEP_DEL
    step_ins = _STEP_INS
    prev = [j * step_ins for j in range(n_hyp + 1)]
    rows = [prev]
    for i, ref_word in enumerate(ref, 1):
        cur_val = i * step_del
        curr = [cur_val] * (n_hyp + 1)
        prev_diag = prev[0]
        for j, hyp_word in enumerate(hyp, 1):
            prev_j = prev[j]
            diag = prev_diag if ref_word == hyp_word else prev_diag + step_sub
            delete = prev_j + step_del
            insert = cur_val + step_ins
            best = diag if diag <= delete else delete
            if insert < best:
                best = insert
            curr[j] = best
            cur_val = best
            prev_diag = prev_j
        rows.append(curr)
        prev = curr
    return rows


def _alignment_rows(ref: Sequence[str], hyp: Sequence[str]) -> Iterable[list[tuple[int, int, int, int]]]:
    """Rows of the Wagner-Fischer table of the canonical optimal alignment: row i aligns ref[:i] with hyp[:j].

    Each cell is (cost, subs, dels, ins); tuple order is the lexicographic objective, and it is additive along a
    path, so the usual prefix-optimality argument of the recurrence holds for it.
    """
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    yield prev
    for i, ref_word in enumerate(ref, 1):
        curr = [(i, 0, i, 0)]
        for j, hyp_word in enumerate(hyp, 1):
            cost, subs, dels, ins = prev[j - 1]
            diag = (cost, subs, dels, ins) if ref_word == hyp_word else (cost + 1, subs + 1, dels, ins)
            cost, subs, dels, ins = prev[j]
            delete = (cost + 1, subs, dels + 1, ins)
            cost, subs, dels, ins = curr[j - 1]
            insert = (cost + 1, subs, dels, ins + 1)
            curr.append(min(diag, delete, insert))
        yield curr
        prev = curr


def edit_ops(ref: Sequence[str], hyp: Sequence[str]) -> tuple[int, int, int]:
    """Returns (substitutions, deletions, insertions) of the canonical optimal Levenshtein alignment.

    S + D + I is the edit distance and I - D == len(hyp) - len(ref), so an empty reference yields only
    insertions and an empty hypothesis only deletions. Optimal alignments can split the same distance
    differently (3 S or 1 S + 1 D + 1 I); the one with the fewest substitutions is returned, which is the one
    with the most matched words (hits = len(ref) - S - D and S + 2 D is fixed by the distance) and is unique.
    Only the newest row is kept: O(len(hyp)) memory.
    """
    n_ref = len(ref)
    n_hyp = len(hyp)
    if n_ref == 0:
        return 0, 0, n_hyp
    if n_hyp == 0:
        return 0, n_ref, 0
    lo, hi_r, hi_h = _strip_common_edges(ref, hyp)
    if lo == hi_r:
        return 0, 0, hi_h - lo
    if lo == hi_h:
        return 0, hi_r - lo, 0
    ref = ref[lo:hi_r]
    hyp = hyp[lo:hi_h]
    n_ref = len(ref)
    n_hyp = len(hyp)
    if n_ref + n_hyp < _ALIGN_LIMIT:
        step_sub = _STEP_SUB
        step_del = _STEP_DEL
        step_ins = _STEP_INS
        prev = [j * step_ins for j in range(n_hyp + 1)]
        for i, ref_word in enumerate(ref, 1):
            cur_val = i * step_del
            prev_diag = prev[0]
            prev[0] = cur_val
            for j, hyp_word in enumerate(hyp, 1):
                prev_j = prev[j]
                diag = prev_diag if ref_word == hyp_word else prev_diag + step_sub
                delete = prev_j + step_del
                insert = cur_val + step_ins
                best = diag if diag <= delete else delete
                if insert < best:
                    best = insert
                prev[j] = best
                cur_val = best
                prev_diag = prev_j
        cell = prev[-1]
        mask = _ALIGN_MASK
        return (cell >> (2 * _ALIGN_BITS)) & mask, (cell >> _ALIGN_BITS) & mask, cell & mask
    (last,) = deque(_alignment_rows(ref, hyp), maxlen=1)
    _, subs, dels, ins = last[-1]
    return subs, dels, ins


def hyp_word_hits(ref: Sequence[str], hyp: Sequence[str]) -> list[bool]:
    """Which hypothesis words an alignment with the counts of `edit_ops` matches to an equal reference word.

    There are len(ref) - S - D of them. Where several alignments share those counts, the one traced back from
    the end of both texts with the diagonal step preferred is taken.
    """
    n_ref = len(ref)
    n_hyp = len(hyp)
    hits = [False] * n_hyp
    if n_ref == 0 or n_hyp == 0:
        return hits
    lo, hi_r, hi_h = _strip_common_edges(ref, hyp)
    for k in range(lo):
        hits[k] = True
    for k in range(hi_h, n_hyp):
        hits[k] = True
    if lo == hi_r or lo == hi_h:
        return hits
    mid_ref = ref[lo:hi_r]
    mid_hyp = hyp[lo:hi_h]
    m_ref = len(mid_ref)
    m_hyp = len(mid_hyp)
    if m_ref + m_hyp < _ALIGN_LIMIT:
        table = _alignment_rows_packed(mid_ref, mid_hyp)
        step_sub = _STEP_SUB
        step_del = _STEP_DEL
        i, j = m_ref, m_hyp
        while i > 0 and j > 0:
            cell = table[i][j]
            same = mid_ref[i - 1] == mid_hyp[j - 1]
            if table[i - 1][j - 1] == (cell if same else cell - step_sub):
                hits[lo + j - 1] = same
                i -= 1
                j -= 1
            elif table[i - 1][j] == cell - step_del:
                i -= 1
            else:
                j -= 1
        return hits
    table_t = list(_alignment_rows(mid_ref, mid_hyp))
    i, j = m_ref, m_hyp
    while i > 0 and j > 0:
        cost, subs, dels, ins = table_t[i][j]
        same = mid_ref[i - 1] == mid_hyp[j - 1]
        if table_t[i - 1][j - 1] == (cost - (not same), subs - (not same), dels, ins):
            hits[lo + j - 1] = same
            i, j = i - 1, j - 1
        elif table_t[i - 1][j] == (cost - 1, subs, dels - 1, ins):
            i -= 1
        else:
            j -= 1
    return hits


def char_distance(ref: str, hyp: str) -> int:
    """Exact Levenshtein distance between two strings, in characters.

    Myers' bit-vector algorithm in Hyyro's formulation: the column of the dynamic-programming table is held as
    the vertical +1 / -1 deltas in two integers, so one character of `hyp` costs a constant number of big-integer
    operations instead of len(ref) cell updates: O(len(hyp) * ceil(len(ref) / w)) for word size w.
    """
    if ref == hyp:
        return 0
    if not ref or not hyp:
        return len(ref) + len(hyp)
    lo, hi_r, hi_h = _strip_common_edges(ref, hyp)
    ref = ref[lo:hi_r]
    hyp = hyp[lo:hi_h]
    if not ref or not hyp:
        return len(ref) + len(hyp)
    positions: dict[str, int] = {}
    for i, ch in enumerate(ref):
        positions[ch] = positions.get(ch, 0) | (1 << i)
    mask = (1 << len(ref)) - 1
    last = 1 << (len(ref) - 1)
    plus, minus, distance = mask, 0, len(ref)
    for ch in hyp:
        eq = positions.get(ch, 0)
        diag_zero = (((eq & plus) + plus) ^ plus) | eq | minus
        horiz_plus = (minus | ~(diag_zero | plus)) & mask
        horiz_minus = plus & diag_zero
        if horiz_plus & last:
            distance += 1
        elif horiz_minus & last:
            distance -= 1
        horiz_plus = ((horiz_plus << 1) | 1) & mask
        horiz_minus = (horiz_minus << 1) & mask
        plus = (horiz_minus | ~(diag_zero | horiz_plus)) & mask
        minus = horiz_plus & diag_zero
    return distance


def _align_last_row_packed(ref: Sequence[str], hyp: Sequence[str]) -> list[int]:
    """Final DP row of bit-packed `(cost, subs, dels, ins)` alignment in `O(len(hyp))` memory."""
    step_sub = _STEP_SUB
    step_del = _STEP_DEL
    step_ins = _STEP_INS
    prev = [j * step_ins for j in range(len(hyp) + 1)]
    for i, ref_word in enumerate(ref, 1):
        cur_val = i * step_del
        prev_diag = prev[0]
        prev[0] = cur_val
        for j, hyp_word in enumerate(hyp, 1):
            prev_j = prev[j]
            diag = prev_diag if ref_word == hyp_word else prev_diag + step_sub
            delete = prev_j + step_del
            insert = cur_val + step_ins
            best = diag if diag <= delete else delete
            if insert < best:
                best = insert
            prev[j] = best
            cur_val = best
            prev_diag = prev_j
    return prev


def _align_last_row_tuples(
    ref: Sequence[str], hyp: Sequence[str]
) -> list[tuple[int, int, int, int]]:
    """Final DP row of tuple `(cost, subs, dels, ins)` alignment in `O(len(hyp))` memory."""
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, ref_word in enumerate(ref, 1):
        cur_val = (i, 0, i, 0)
        prev_diag = prev[0]
        prev[0] = cur_val
        for j, hyp_word in enumerate(hyp, 1):
            prev_j = prev[j]
            c, s, d, ins = prev_diag
            diag = (c, s, d, ins) if ref_word == hyp_word else (c + 1, s + 1, d, ins)
            c, s, d, ins = prev_j
            delete = (c + 1, s, d + 1, ins)
            c, s, d, ins = cur_val
            insert = (c + 1, s, d, ins + 1)
            best = diag if diag <= delete else delete
            if insert < best:
                best = insert
            prev[j] = best
            cur_val = best
            prev_diag = prev_j
    return prev


def _hirschberg_aligned_pairs(
    r_off: int,
    ref: Sequence[str],
    h_off: int,
    hyp: Sequence[str],
    out: list[tuple[int, int]],
    *,
    packed: bool,
) -> None:
    """Exact linear-space Hirschberg alignment emitting diagonal `(ref_idx, hyp_idx)` pairs."""
    nr = len(ref)
    nh = len(hyp)
    if nr == 0 or nh == 0:
        return
    if nr == 1:
        rw = ref[0]
        for j in range(nh - 1, -1, -1):
            if hyp[j] == rw:
                out.append((r_off, h_off + j))
                return
        out.append((r_off, h_off + nh - 1))
        return
    if nr * nh <= _HIRSCHBERG_BASE_CELLS:
        if packed:
            table_p = _alignment_rows_packed(ref, hyp)
            step_sub = _STEP_SUB
            step_del = _STEP_DEL
            i, j = nr, nh
            local: list[tuple[int, int]] = []
            while i > 0 and j > 0:
                cell = table_p[i][j]
                same = ref[i - 1] == hyp[j - 1]
                if table_p[i - 1][j - 1] == (cell if same else cell - step_sub):
                    local.append((r_off + i - 1, h_off + j - 1))
                    i -= 1
                    j -= 1
                elif table_p[i - 1][j] == cell - step_del:
                    i -= 1
                else:
                    j -= 1
        else:
            table = list(_alignment_rows(ref, hyp))
            i, j = nr, nh
            local = []
            while i > 0 and j > 0:
                cost, subs, dels, ins = table[i][j]
                same = ref[i - 1] == hyp[j - 1]
                if table[i - 1][j - 1] == (cost - (not same), subs - (not same), dels, ins):
                    local.append((r_off + i - 1, h_off + j - 1))
                    i -= 1
                    j -= 1
                elif table[i - 1][j] == (cost - 1, subs, dels - 1, ins):
                    i -= 1
                else:
                    j -= 1
        local.reverse()
        out.extend(local)
        return

    mid = nr // 2
    if packed:
        fwd = _align_last_row_packed(ref[:mid], hyp)
        bwd = _align_last_row_packed(ref[mid:][::-1], hyp[::-1])
        split = 0
        best_cost = fwd[0] + bwd[nh]
        for j in range(1, nh + 1):
            cand = fwd[j] + bwd[nh - j]
            if cand <= best_cost:
                best_cost = cand
                split = j
    else:
        fwd_t = _align_last_row_tuples(ref[:mid], hyp)
        bwd_t = _align_last_row_tuples(ref[mid:][::-1], hyp[::-1])
        split = 0
        fa, ba = fwd_t[0], bwd_t[nh]
        best_t = (fa[0] + ba[0], fa[1] + ba[1], fa[2] + ba[2], fa[3] + ba[3])
        for j in range(1, nh + 1):
            fa, ba = fwd_t[j], bwd_t[nh - j]
            cand_t = (fa[0] + ba[0], fa[1] + ba[1], fa[2] + ba[2], fa[3] + ba[3])
            if cand_t <= best_t:
                best_t = cand_t
                split = j
    _hirschberg_aligned_pairs(r_off, ref[:mid], h_off, hyp[:split], out, packed=packed)
    _hirschberg_aligned_pairs(r_off + mid, ref[mid:], h_off + split, hyp[split:], out, packed=packed)


def aligned_punct_counts(
    ref_text: str,
    hyp_text: str,
    *,
    lang: str = "en",
) -> dict[str, tuple[int, int, int]]:
    """Positionally word-aligned (tp, ref_count, hyp_count) for each mark in ('.', ',', '?', '!') and 'all'."""
    ref_wp = words_with_terminal_punct(ref_text, lang=lang)
    hyp_wp = words_with_terminal_punct(hyp_text, lang=lang)
    ref_words = [w for w, _ in ref_wp]
    hyp_words = [w for w, _ in hyp_wp]

    lo, hi_r, hi_h = _strip_common_edges(ref_words, hyp_words)
    aligned_pairs: list[tuple[int, int]] = [(k, k) for k in range(lo)]
    mid_r = ref_words[lo:hi_r]
    mid_h = hyp_words[lo:hi_h]
    _hirschberg_aligned_pairs(
        lo,
        mid_r,
        lo,
        mid_h,
        aligned_pairs,
        packed=(len(mid_r) + len(mid_h) < _ALIGN_LIMIT),
    )
    tail_len = len(ref_words) - hi_r
    for k in range(tail_len):
        aligned_pairs.append((hi_r + k, hi_h + k))

    tp_by_mark: Counter[str] = Counter()
    for ri, hj in aligned_pairs:
        rm, hm = ref_wp[ri][1], hyp_wp[hj][1]
        if rm and rm == hm:
            tp_by_mark[rm] += 1

    ref_by_mark = Counter(m for _, m in ref_wp if m)
    hyp_by_mark = Counter(m for _, m in hyp_wp if m)
    out: dict[str, tuple[int, int, int]] = {}
    for m in ALL_PUNCT_MARKS:
        out[m] = (tp_by_mark[m], ref_by_mark[m], hyp_by_mark[m])
    out["all"] = (
        sum(tp_by_mark.values()),
        sum(ref_by_mark.values()),
        sum(hyp_by_mark.values()),
    )
    return out


def word_correctness(ref_text: str, hyp_text: str) -> list[bool | None]:
    """Per hypothesis word, split as eval-stream splits: whether the raw-word alignment matches all of it.

    A word can normalize to several tokens (``$28.75`` is ``28 75``), all of which must match; one without any
    token (a lone dash) is ``None``. Correctness is judged on raw words, so a written-out number counts as wrong.
    """
    words = [normalize_words(word) for word in _TYPED_SPLIT_RE.split(hyp_text) if word]
    hits = iter(hyp_word_hits(normalize_words(ref_text), [tok for word in words for tok in word]))
    out: list[bool | None] = []
    for word in words:
        matched = [next(hits) for _ in word]
        out.append(all(matched) if matched else None)
    return out
