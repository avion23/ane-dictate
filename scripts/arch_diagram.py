#!/usr/bin/env python3
"""Live Bedrock-style Multi-Graph Architectural Diagram Exporter for ane-dictate.

Introspects CMakeLists.txt targets, C/C++17/ObjC++ src/ headers & sub-layers, and python/ane_weights
AST imports to export interactive Bedrock HTML, static vector SVG, and JSON.
"""

from __future__ import annotations

import argparse
import ast
import html
import json
import posixpath
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

LAYER_PALETTE: tuple[str, ...] = (
    "#2563eb",
    "#d97706",
    "#059669",
    "#ca8a04",
    "#db2777",
    "#7c3aed",
    "#0891b2",
    "#ea580c",
    "#4f46e5",
    "#16a34a",
)

CMAKE_TARGET_LAYERS: dict[str, tuple[int, str]] = {
    "dictate_core": (0, "portable_core"),
    "dictate_ane_io": (0, "portable_ane"),
    "dictate_int8": (0, "portable_neon"),
    "dictate_config": (1, "desktop_only"),
    "dictate_asr": (1, "portable_asr"),
    "dictate_platform": (1, "desktop_only"),
    "dictate_cohere_core": (2, "portable_asr"),
    "dictate_cohere_coreml": (3, "portable_coreml"),
    "dictate_ffi": (4, "ios_ffi_boundary"),
    "dictate_daemon": (4, "desktop_only"),
    "eval-stream": (4, "eval_cli"),
    "ane-dictate": (5, "desktop_cli"),
    "e2e-ui-harness": (5, "desktop_test_cli"),
}

CMAKE_LAYER_LABELS: dict[int, str] = {
    0: "Portable leaf libraries (dictate_core, dictate_ane_io, dictate_int8)",
    1: "ASR facade & macOS platform/config adapters",
    2: "Portable Cohere 2.0 C++ decoder & DSP frontend (dictate_cohere_core)",
    3: "IOSurface CoreML ANE encoder & E5RT vault adapter (dictate_cohere_coreml)",
    4: "Hourglass C99 iOS FFI boundary, kqueue daemon & eval-stream",
    5: "Desktop CLI composition root (ane-dictate) & UI harness",
}

CPP_SUBLAYER_INFO: dict[str, tuple[int, str]] = {
    "core": (0, "portable_core"),
    "ane": (1, "portable_ane"),
    "asr/gemv": (1, "portable_neon"),
    "asr/facade": (2, "portable_asr"),
    "asr/cohere_align": (2, "portable_asr"),
    "asr/cohere_cpu": (3, "portable_asr"),
    "asr/cohere_coreml": (4, "portable_coreml"),
    "ffi": (5, "ios_ffi_boundary"),
    "platform": (2, "desktop_only"),
    "daemon": (5, "desktop_only"),
    "cli": (6, "desktop_cli"),
}

CPP_LAYER_LABELS: dict[int, str] = {
    0: "src/core — Lock-free SPSC, LocalAgreement-2 stream & UTF-8 primitives",
    1: "src/ane & src/asr/{int8,q4_b64} — Binary16 safetensors & NEON SDOT kernels",
    2: "src/asr facade, cohere_align & macOS platform adapters",
    3: "src/asr/cohere CPU — Accelerate mel frontend, GQA Q4_b64 decoder & BPE vocab",
    4: "src/asr/cohere CoreML — 3-stage IOSurface ANE runner & E5RT cache",
    5: "src/ffi (iOS C99 Hourglass boundary) & src/daemon (Unix kqueue reactor)",
    6: "src/cli — Desktop CLI composition root & model downloader",
}

PYTHON_STRATA_LABELS: dict[int, str] = {
    0: (
        "Pure leaves (policy, asr_text_norm, mil_audit, latency, "
        "vocab_learn, cohere.spec/model/compute_plan, interp.protocol)"
    ),
    1: "Core value types, audio/safetensors I/O, BPE alignment & Jacobian/solver primitives",
    2: "Acoustics, ASR bootstrap metrics, HF bundle & MIL encoder builders",
    3: "GPTQ Hessian math, statistics, eval runner, Cohere reference & audit",
    4: "Kokoro/Say TTS corpus, disturbed-speech quality/multilingual eval & Cohere adapters",
    5: "Closed-loop & health-gate benchmarks, Moment-GPTQ encoder & Jacobian trace",
    6: "CoreML Q4 exporter, corpus audit & mechanistic trace CLI",
    7: "Cohere end-to-end pipeline orchestrator",
    8: "Unified ane-weights CLI & standalone export entrypoint",
}


def compute_graph_analytics(
    nodes_meta: dict[str, dict[str, Any]],
    raw_edges: list[dict[str, Any]],
    layer_labels: dict[int, str],
) -> dict[str, Any]:
    node_ids = sorted(nodes_meta.keys())
    normal_adj: dict[str, set[str]] = {n: set() for n in node_ids}
    all_adj: dict[str, set[str]] = {n: set() for n in node_ids}
    rev_normal: dict[str, set[str]] = {n: set() for n in node_ids}
    dedup: dict[tuple[str, str], set[str]] = defaultdict(set)

    for e in raw_edges:
        s, t, k = str(e["source"]), str(e["target"]), str(e.get("kind", "normal"))
        if s in nodes_meta and t in nodes_meta and s != t:
            dedup[(s, t)].add(k)
            all_adj[s].add(t)
            if k == "normal":
                normal_adj[s].add(t)
                rev_normal[t].add(s)

    def reach(start: str, g: dict[str, set[str]]) -> set[str]:
        seen: set[str] = set()
        stack = list(g[start])
        while stack:
            c = stack.pop()
            if c not in seen:
                seen.add(c)
                stack.extend(g[c] - seen)
        return seen

    cones_n = {n: reach(n, normal_adj) for n in node_ids}
    cones_a = {n: reach(n, all_adj) for n in node_ids}
    blast_n = {n: reach(n, rev_normal) for n in node_ids}
    struct_n = {
        (u, v) for u in node_ids for v in normal_adj[u] if not any(v in cones_n[w] for w in (normal_adj[u] - {v}))
    }
    struct_a = {
        (u, v) for u in node_ids for v in all_adj[u] if not any(v in cones_a[w] for w in (all_adj[u] - {v}))
    }

    memo: dict[str, int] = {}

    def depth(n: str, vis: frozenset[str] = frozenset()) -> int:
        if n in memo:
            return memo[n]
        if n in vis or not normal_adj[n]:
            return 0
        d = 1 + max(depth(c, vis | {n}) for c in normal_adj[n])
        memo[n] = d
        return d

    for n in node_ids:
        depth(n)

    present_layers = sorted({int(nodes_meta[n]["layer"]) for n in node_ids})
    by_layer: dict[int, list[str]] = defaultdict(list)
    for n in node_ids:
        by_layer[int(nodes_meta[n]["layer"])].append(n)
    for ly in present_layers:
        by_layer[ly].sort(key=lambda x: (-len(rev_normal[x]), -len(normal_adj[x]), x))

    pos_x = {n: float(i) for ly in present_layers for i, n in enumerate(by_layer[ly])}
    for _ in range(4):
        for ly in present_layers:
            if len(by_layer[ly]) <= 1:
                continue
            scored = []
            for n in by_layer[ly]:
                nbrs = [w for w in (normal_adj[n] | rev_normal[n]) if int(nodes_meta[w]["layer"]) != ly]
                bary = sum(pos_x[w] for w in nbrs) / len(nbrs) if nbrs else pos_x[n]
                scored.append((bary, -len(rev_normal[n]), n))
            scored.sort()
            by_layer[ly] = [n for _, _, n in scored]
            for i, n in enumerate(by_layer[ly]):
                pos_x[n] = float(i)

    matrix: dict[str, dict[str, int]] = {str(r): {str(c): 0 for c in present_layers} for r in present_layers}
    edges_out: list[dict[str, Any]] = []
    for (s, t), kinds in sorted(dedup.items()):
        opt = "normal" not in kinds
        k_lbl = "normal" if not opt else sorted(kinds)[0]
        is_st = (s, t) in (struct_a if opt else struct_n)
        edges_out.append(
            {
                "source": s,
                "target": t,
                "kind": k_lbl,
                "optional": opt,
                "structural": is_st,
                "structural_all": (s, t) in struct_a,
            }
        )
        if not opt:
            sl, dl = str(nodes_meta[s]["layer"]), str(nodes_meta[t]["layer"])
            matrix[sl][dl] = matrix[sl].get(dl, 0) + 1

    nodes_out: list[dict[str, Any]] = []
    for ly in present_layers:
        for idx, n in enumerate(by_layer[ly]):
            m = nodes_meta[n]
            td = memo.get(n, 0)
            nodes_out.append(
                {
                    "id": n,
                    "label": str(m.get("label", n)),
                    "layer": int(m["layer"]),
                    "order": idx,
                    "true_depth": td,
                    "rank_slack": int(m["layer"]) - td,
                    "role": str(m.get("role", "module")),
                    "loc": int(m.get("loc", 0)),
                    "fan_in": len(rev_normal[n]),
                    "fan_out": len(normal_adj[n]),
                    "blast_radius": len(blast_n[n]),
                    "cone_size": len(cones_n[n]),
                    "structural_deps": sorted(v for v in normal_adj[n] if (n, v) in struct_n),
                    "shortcut_deps": sorted(v for v in normal_adj[n] if (n, v) not in struct_n),
                    "dependents": sorted(rev_normal[n]),
                }
            )

    layers_out = [
        {
            "id": ly,
            "title": layer_labels.get(ly, f"Layer {ly}"),
            "color": LAYER_PALETTE[ly % len(LAYER_PALETTE)],
            "count": len(by_layer[ly]),
        }
        for ly in present_layers
    ]
    normal_cnt = sum(1 for e in edges_out if not e["optional"])
    struct_cnt = sum(1 for e in edges_out if not e["optional"] and e["structural"])
    return {
        "package_count": len(nodes_out),
        "direct_deps": normal_cnt,
        "all_deps": len(edges_out),
        "structural_deps": struct_cnt,
        "layers": layers_out,
        "nodes": nodes_out,
        "edges": edges_out,
        "matrix": matrix,
        "rankings": {
            "fan_in": [
                {"id": x["id"], "value": x["fan_in"]}
                for x in sorted(nodes_out, key=lambda z: (-z["fan_in"], -z["blast_radius"], z["id"]))[:8]
                if x["fan_in"] > 0
            ],
            "blast_radius": [
                {"id": x["id"], "value": x["blast_radius"]}
                for x in sorted(nodes_out, key=lambda z: (-z["blast_radius"], -z["fan_in"], z["id"]))[:8]
                if x["blast_radius"] > 0
            ],
            "cone_size": [
                {"id": x["id"], "value": x["cone_size"]}
                for x in sorted(nodes_out, key=lambda z: (-z["cone_size"], -z["fan_out"], z["id"]))[:8]
                if x["cone_size"] > 0
            ],
        },
    }


def parse_cmake_target_dag(
    cmake_text: str, repo_root: Path
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    for m in re.finditer(r"\badd_(?:library|executable)\s*\(\s*([A-Za-z0-9_-]+)\b([^)]*)\)", cmake_text, re.S):
        tgt = m.group(1)
        if tgt.startswith("$") or tgt not in CMAKE_TARGET_LAYERS:
            continue
        body_tokens = m.group(2).split()
        loc = 0
        for tok in body_tokens:
            if tok in ("STATIC", "SHARED", "OBJECT", "INTERFACE"):
                continue
            p = repo_root / tok
            if p.is_file():
                loc += sum(1 for _ in p.open("rb"))
        ly, role = CMAKE_TARGET_LAYERS[tgt]
        nodes[tgt] = {"label": tgt, "layer": ly, "role": role, "loc": loc}

    for m in re.finditer(r"\btarget_link_libraries\s*\(\s*([A-Za-z0-9_-]+)\b([^)]*)\)", cmake_text, re.S):
        src = m.group(1)
        if src not in nodes:
            continue
        for tok in m.group(2).replace('"', " ").split():
            if tok in nodes and tok != src:
                edges.append({"source": src, "target": tok, "kind": "normal"})
    return nodes, edges


def classify_cpp_sublayer(rel_to_src: str) -> str:
    parts = rel_to_src.split("/")
    top = parts[0]
    if top != "asr":
        return top
    if len(parts) == 2:
        fname = parts[1]
        if fname.startswith(("int8_gemv", "q4_b64_gemv", "gemv_internal", "lane_team")):
            return "asr/gemv"
        return "asr/facade"
    if parts[1] == "cohere":
        fname = parts[2]
        if fname.startswith("cohere_align"):
            return "asr/cohere_align"
        if fname.endswith(".mm") or fname.startswith(("cohere_coreml", "e5rt_")):
            return "asr/cohere_coreml"
        return "asr/cohere_cpu"
    return "asr/facade"


def collect_cpp_sublayer_dag(repo_root: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    src_root = repo_root / "src"
    loc_by_sub: dict[str, int] = defaultdict(int)
    edges: list[dict[str, Any]] = []
    inc_re = re.compile(r'^\s*#\s*(?:include|import)\s*"([^"]+)"', re.M)

    for p in sorted(src_root.rglob("*")):
        if not p.is_file() or p.suffix not in {".h", ".hpp", ".c", ".cpp", ".m", ".mm"}:
            continue
        rel = p.relative_to(src_root).as_posix()
        sub = classify_cpp_sublayer(rel)
        loc_by_sub[sub] += sum(1 for _ in p.open("rb"))
        parent_posix = p.relative_to(src_root).parent.as_posix()
        for inc in inc_re.findall(p.read_text(encoding="utf-8", errors="replace")):
            norm = (
                posixpath.normpath(posixpath.join(parent_posix, inc))
                if inc.startswith(".")
                else posixpath.normpath(inc)
            )
            if (src_root / norm).is_file():
                dst_sub = classify_cpp_sublayer(norm)
                if dst_sub != sub:
                    edges.append({"source": sub, "target": dst_sub, "kind": "normal"})

    nodes = {
        sub: {"label": f"src/{sub}", "layer": info[0], "role": info[1], "loc": loc_by_sub[sub]}
        for sub, info in CPP_SUBLAYER_INFO.items()
        if loc_by_sub[sub] > 0
    }
    return nodes, edges


def collect_python_ane_weights_dag(
    repo_root: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[list[str]]]:
    """Collect full 49-module Python AST import graph (top-level + lazy) and compute SCC cycles & true strata."""
    pkg_root = repo_root / "python" / "ane_weights"
    mod_files: dict[str, Path] = {}
    for py in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        rel = py.relative_to(pkg_root.parent).with_suffix("").as_posix().replace("/", ".")
        mod_name = rel[:-9] if rel.endswith(".__init__") else rel
        mod_files[mod_name] = py
    exp_py = repo_root / "export" / "cohere_coreml.py"
    if exp_py.is_file():
        mod_files["export.cohere_coreml"] = exp_py

    def resolve_mod(raw_mod: str) -> str | None:
        cur = raw_mod
        while cur:
            if cur in mod_files:
                return cur
            if "." not in cur:
                break
            cur = cur.rsplit(".", 1)[0]
        return None

    edges: list[dict[str, Any]] = []
    all_adj: dict[str, set[str]] = {m: set() for m in mod_files}
    for mod, py_path in sorted(mod_files.items()):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        top_body_ids = {id(stmt) for stmt in tree.body}

        def walk_imports(
            node: ast.AST,
            is_lazy: bool,
            cur_mod: str = mod,
            top_ids: set[int] = top_body_ids,
        ) -> None:
            for child in ast.iter_child_nodes(node):
                child_lazy = is_lazy or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                if isinstance(child, ast.Import):
                    for alias in child.names:
                        if alias.name.startswith("ane_weights"):
                            t = resolve_mod(alias.name)
                            if t and t != cur_mod:
                                edges.append(
                                    {"source": cur_mod, "target": t, "kind": "lazy" if child_lazy else "normal"}
                                )
                                all_adj[cur_mod].add(t)
                elif isinstance(child, ast.ImportFrom) and child.module and child.module.startswith("ane_weights"):
                    base_t = resolve_mod(child.module)
                    if base_t and base_t != cur_mod:
                        edges.append(
                            {"source": cur_mod, "target": base_t, "kind": "lazy" if child_lazy else "normal"}
                        )
                        all_adj[cur_mod].add(base_t)
                    for alias in child.names:
                        sub_cand = resolve_mod(f"{child.module}.{alias.name}")
                        if sub_cand and sub_cand != cur_mod and sub_cand != base_t:
                            edges.append(
                                {"source": cur_mod, "target": sub_cand, "kind": "lazy" if child_lazy else "normal"}
                            )
                            all_adj[cur_mod].add(sub_cand)
                walk_imports(child, child_lazy and id(child) not in top_ids)

        walk_imports(tree, False)

    # Implicit Python parent-package initialization: importing ane_weights.sub.x loads ane_weights.sub (__init__.py)
    for mod in list(mod_files):
        for dst in list(all_adj[mod]):
            if "." in dst:
                parent = dst.rsplit(".", 1)[0]
                if parent in mod_files and parent != mod and parent != "ane_weights":
                    if not mod.startswith(parent + ".") and mod != parent:
                        all_adj[mod].add(parent)

    # Tarjan SCC cycle detection over full (normal + lazy) graph
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(all_adj[v]):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:
                cycles.append(sorted(scc))

    for m in sorted(mod_files):
        if m not in indices:
            strongconnect(m)

    # Compute exact topological stratum over full (top-level + lazy) DAG
    memo: dict[str, int] = {}

    def depth(m: str, vis: frozenset[str] = frozenset()) -> int:
        if m in memo:
            return memo[m]
        if m in vis or not all_adj[m]:
            return 0
        d = 1 + max(depth(c, vis | {m}) for c in all_adj[m])
        memo[m] = d
        return d

    for m in sorted(mod_files):
        depth(m)

    nodes: dict[str, dict[str, Any]] = {}
    for mod, py_path in sorted(mod_files.items()):
        short = mod.removeprefix("ane_weights.")
        if mod == "ane_weights":
            short = "ane_weights.__init__"
        role = (
            "cohere"
            if ".cohere" in mod
            else ("eval" if ".eval" in mod else ("interp" if ".interp" in mod else "foundation"))
        )
        nodes[mod] = {
            "label": short,
            "layer": min(8, memo.get(mod, 0)),
            "role": role,
            "loc": sum(1 for _ in py_path.open("rb")),
        }
    return nodes, edges, cycles


def build_ane_dictate_atlas(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    cmake_nodes, cmake_edges = parse_cmake_target_dag(
        (repo_root / "CMakeLists.txt").read_text(encoding="utf-8"), repo_root
    )
    cmake_view = compute_graph_analytics(cmake_nodes, cmake_edges, CMAKE_LAYER_LABELS)

    cpp_nodes, cpp_edges = collect_cpp_sublayer_dag(repo_root)
    cpp_view = compute_graph_analytics(cpp_nodes, cpp_edges, CPP_LAYER_LABELS)

    py_nodes, py_edges, py_cycles = collect_python_ane_weights_dag(repo_root)
    # Treat lazy edges as optional in Bedrock UI so user can toggle lazy edges on/off, while cycle check covers ALL
    # edges!
    py_view = compute_graph_analytics(py_nodes, py_edges, PYTHON_STRATA_LABELS)

    return {
        "project": "ane-dictate",
        "subtitle": "macOS/iOS Cohere Transcribe 2.0 CoreML ANE + NEON SDOT Speech Engine",
        "default_view": "cmake_targets",
        "python_cycles": py_cycles,
        "views": {
            "cmake_targets": {"title": "CMake Static Libraries & Executables (L0..L5)", **cmake_view},
            "cpp_sublayers": {"title": "C/C++17/ObjC++ Physical Sub-Layers (L0..L6)", **cpp_view},
            "python_ane_weights": {"title": "Python ane_weights & CoreML Exporter (S0..S8)", **py_view},
        },
    }


def render_bedrock_svg(view: dict[str, Any], title: str) -> str:
    layers = list(reversed(view["layers"]))
    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for n in view["nodes"]:
        by_layer[int(n["layer"])].append(n)
    for arr in by_layer.values():
        arr.sort(key=lambda x: int(x["order"]))

    card_w, card_h, gap_x, cols, hdr_h, band_gap = 184, 38, 15, 6, 30, 30
    max_cols = max((min(len(by_layer[int(ly["id"])]), cols) for ly in layers), default=1)
    canvas_w = max(960, max_cols * card_w + max(0, max_cols - 1) * gap_x + 112)
    coords: dict[str, tuple[float, float]] = {}
    bands: list[str] = []
    cards: list[str] = []
    y = 72.0
    colors = {int(ly["id"]): str(ly["color"]) for ly in layers}

    for ly in layers:
        lid = int(ly["id"])
        arr = by_layer[lid]
        if not arr:
            continue
        rows = (len(arr) + cols - 1) // cols
        bh = hdr_h + rows * card_h + (rows - 1) * 12 + 18
        bw = canvas_w - 64
        bands.append(
            f'<rect x="32" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="12" fill="#f1f2ee" stroke="#e3e4de"/>'
        )
        hdr = html.escape(f"LAYER {lid} — {str(ly['title']).upper()} · {len(arr)}")
        bands.append(
            f'<text x="50" y="{y + 20:.1f}" font-size="10.5" '
            f'font-weight="700" letter-spacing="0.06em" fill="#6b7280">{hdr}</text>'
        )
        for idx, n in enumerate(arr):
            r, c = idx // cols, idx % cols
            rc = min(cols, len(arr) - r * cols)
            rw = rc * card_w + (rc - 1) * gap_x
            nx = 32.0 + (bw - rw) / 2.0 + c * (card_w + gap_x)
            ny = y + hdr_h + r * (card_h + 12)
            coords[str(n["id"])] = (nx + card_w / 2.0, ny + card_h / 2.0)
            lbl = str(n["label"])[:23]
            cards.append(
                f'<g><rect x="{nx:.1f}" y="{ny:.1f}" width="{card_w}" height="{card_h}" rx="8" fill="#ffffff" '
                f'stroke="{colors[lid]}" stroke-width="2"/><text x="{nx + 12:.1f}" y="{ny + 23:.1f}" '
                f'font-size="12" font-weight="600" fill="#111827">{html.escape(lbl)}</text></g>'
            )
        y += bh + band_gap

    paths: list[str] = []
    for e in view["edges"]:
        if e["optional"] or not e["structural"]:
            continue
        s, t = coords.get(str(e["source"])), coords.get(str(e["target"]))
        if not s or not t:
            continue
        sy, ty = s[1] + card_h / 2.0, t[1] - card_h / 2.0
        dy = max(22.0, (ty - sy) * 0.45)
        paths.append(
            f'<path d="M {s[0]:.1f} {sy:.1f} '
            f'C {s[0]:.1f} {sy + dy:.1f}, {t[0]:.1f} {ty - dy:.1f}, {t[0]:.1f} {ty:.1f}" '
            'fill="none" stroke="#9ca3af" stroke-opacity="0.55" stroke-width="1.35"/>'
        )
    sub = (
        f"{view['package_count']} units · {view['direct_deps']} direct deps · {view['structural_deps']} structural"
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {canvas_w:.0f} {y + 24:.0f}" '
        f'width="{canvas_w:.0f}" height="{y + 24:.0f}" '
        "style=\"font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;background:#f8f8f6\">"
        '<rect width="100%" height="100%" fill="#f8f8f6"/>'
        f'<text x="32" y="34" font-size="16" font-weight="700" fill="#111827">{html.escape(title)}</text>'
        f'<text x="32" y="52" font-size="12" fill="#6b7280">{html.escape(sub)}</text>'
        + "".join(bands)
        + "".join(paths)
        + "".join(cards)
        + "</svg>\n"
    )


def render_bedrock_html(atlas: dict[str, Any]) -> str:
    payload = json.dumps(atlas, separators=(",", ":")).replace("</", "<\\/")
    title = html.escape(f"{atlas['project']} — Bedrock Architecture Explorer")
    js_lines = [
        "const A=" + payload + ";",
        "let S={v:A.default_view,q:'',em:'structural',opt:false,fm:'both',sel:null,tx:20,ty:16,sc:0.95};",
        "const vs=document.getElementById('vs');",
        (
            "Object.entries(A.views).forEach(function(kv){const o=document.createElement('option');o.value=kv[0"
            "];o.textContent=kv[1].title;vs.appendChild(o);});"
        ),
        "function V(){return A.views[S.v];}",
        "function cones(v,r){const d=new Set(),u=new Set();if(!r)return{d:d,u:u};const f=new Map(),b=new Map();",
        (
            "v.edges.forEach(function(e){if(!S.opt&&e.optional)return;if(!f.has(e.source))f.set(e.source,[]);if"
            "(!b.has(e.target))b.set(e.target,[]);f.get(e.source).push(e.target);b.get(e.target).push(e.source)"
            ";});"
        ),
        (
            "function bfs(s,g,o){const q=(g.get(s)||[]).slice();while(q.length){const c=q.shift();if(!o.has(c))"
            "{o.add(c);(g.get(c)||[]).forEach(function(n){q.push(n);});}}}"
        ),
        "bfs(r,f,d);bfs(r,b,u);return{d:d,u:u};}",
        "function draw(){const v=V();document.getElementById('ttl').textContent=A.project+' · '+v.title;",
        (
            "document.getElementById('st').textContent=v.package_count+' units · '+v.direct_deps+' deps · '+v.s"
            "tructural_deps+' structural';"
        ),
        (
            "document.getElementById('leg').innerHTML=v.layers.map(function(l){return '<span style=\"white-space"
            ":nowrap\"><span class=\"dot\" style=\"background:'+l.color+'\"></span> <strong>L'+l.id+' — '+l.title+'<"
            "/strong> '+l.count+'</span>';}).join('');"
        ),
        (
            "const ls=v.layers.slice().reverse(),by=new Map(ls.map(function(l){return [l.id,[]];}));v.nodes.for"
            "Each(function(n){if(by.has(n.layer))by.get(n.layer).push(n);});"
        ),
        "by.forEach(function(a){a.sort(function(x,y){return x.order-y.order;});});",
        (
            "const cw=182,ch=38,gx=14,cols=6,hh=28,bg=28;let mc=1;ls.forEach(function(l){mc=Math.max(mc,Math.mi"
            "n(cols,(by.get(l.id)||[]).length));});"
        ),
        "const bw=Math.max(820,mc*cw+(mc-1)*gx+56),xy=new Map(),bs=[],ns=[];let y=24;",
        (
            "const cn=cones(v,S.sel),act=new Set();if(S.sel){act.add(S.sel);if(S.fm!=='blast')cn.d.forEach(func"
            "tion(x){act.add(x);});if(S.fm!=='deps')cn.u.forEach(function(x){act.add(x);});}"
        ),
        (
            "ls.forEach(function(l){const a=by.get(l.id)||[];if(!a.length)return;const rs=Math.ceil(a.length/co"
            "ls),bh=hh+rs*ch+(rs-1)*12+16;"
        ),
        (
            'bs.push(\'<rect x="24" y="\'+y+\'" width="\'+bw+\'" height="\'+bh+\'" rx="12" fill="var(--band)" stroke="'
            'var(--band-b)"/><text x="40" y="\'+(y+19)+\'" font-size="10.5" font-weight="700" fill="var(--muted)"'
            ">LAYER '+l.id+' — '+l.title.toUpperCase()+' · '+a.length+'</text>');"
        ),
        (
            "a.forEach(function(n,i){const r=Math.floor(i/cols),c=i%cols,rc=Math.min(cols,a.length-r*cols),rw=r"
            "c*cw+(rc-1)*gx,nx=24+(bw-rw)/2+c*(cw+gx),ny=y+hh+r*(ch+12);"
        ),
        (
            "xy.set(n.id,{x:nx+cw/2,y:ny+ch/2});const ok=(!S.q||n.id.toLowerCase().indexOf(S.q)>=0)&&(!S.sel||a"
            "ct.has(n.id));"
        ),
        (
            'ns.push(\'<g class="nd" data-id="\'+n.id+\'" style="cursor:pointer;opacity:\'+(ok?1:0.16)+\'"><rect x="'
            '\'+nx+\'" y="\'+ny+\'" width="\'+cw+\'" height="\'+ch+\'"'
            ' rx="8" fill="var(--card)" stroke="\'+l.color+\'" s'
            'troke-width="\'+(S.sel===n.id?3.2:2)+\'"/><text x="\'+(nx+11)+\'" y="\'+(ny+23)+\'" font-size="12" font-'
            'weight="600" fill="var(--text)">\'+n.label.slice(0,22)+\'</text></g>\');});y+=bh+bg;});'
        ),
        (
            "const es=[];v.edges.forEach(function(e){if(!S.opt&&e.optional)return;const st=S.opt?e.structural_a"
            "ll:e.structural,tch=S.sel&&(e.source===S.sel||e.target===S.sel);if(S.em==='structural'&&!st&&!tch)"
            "return;"
        ),
        (
            "const s=xy.get(e.source),t=xy.get(e.target);if(!s||!t)return;const inf=!S.sel||(act.has(e.source)&"
            "&act.has(e.target)),sy=s.y+ch/2,ty=t.y-ch/2,dy=Math.max(22,Math.abs(ty-sy)*0.44);"
        ),
        (
            "es.push('<path d=\"M '+s.x+' '+sy+' C '+s.x+' '+(sy+dy)+', '+t.x+' '+(ty-dy)+', '+t.x+' '+ty+'\" fil"
            'l="none" stroke="var(--edge)" stroke-width="\'+(tch?2:1.3)+\'" stroke-opacity="\'+(inf?(S.sel?0.85:0.'
            "52):0.06)+'\" '+(e.optional?'stroke-dasharray=\"4 3\"':'')+'/>');});"
        ),
        (
            "const svg=document.getElementById('svg');svg.innerHTML='<g id=\"vp\" transform=\"translate('+S.tx+','"
            "+S.ty+') scale('+S.sc+')\">'+bs.join('')+es.join('')+ns.join('')+'</g>';"
        ),
        (
            "svg.querySelectorAll('.nd').forEach(function(el){el.onclick=function(ev){ev.stopPropagation();cons"
            "t id=el.getAttribute('data-id');S.sel=S.sel===id?null:id;draw();};});"
        ),
        "const sb=document.getElementById('side');if(S.sel){const n=v.nodes.find(function(x){return x.id===S.sel;});",
        (
            "sb.innerHTML='<h2>'+n.label+'</h2><div style=\"color:var(--muted)\">L'+n.layer+' · True depth '+n.tr"
            "ue_depth+' · '+n.role+' · '+n.loc.toLocaleString()+' LOC<br>Fan-in '+n.fan_in+' · Blast '+n.blast_"
            "radius+' · Cone '+n.cone_size+'</div><h3>Structural Deps</h3><div>'+(n.structural_deps.map(functio"
            "n(x){return '<span class=\"chip\" data-j=\"'+x+'\">'+x+'</span>';}).join('')||'None')+'</div><h3>Depen"
            "dents</h3><div>'+(n.dependents.map(function(x){return '<span class=\"chip\" data-j=\"'+x+'\">'+x+'</sp"
            "an>';}).join('')||'None')+'</div>';"
        ),
        "}else{const hc=v.layers.map(function(l){return '<th>'+l.id+'</th>';}).join('');",
        (
            "const rs=v.layers.map(function(r){return '<tr><td>L'+r.id+' '+r.title+'</td>'+v.layers.map(functio"
            "n(c){return c.id>=r.id?'<td>·</td>':'<td>'+(((v.matrix[String(r.id)]||{})[String(c.id)])||'·')+'</"
            "td>';}).join('')+'</tr>';}).join('');"
        ),
        (
            "function rl(a){return '<ol class=\"rk\">'+a.map(function(x,i){return '<li data-j=\"'+x.id+'\"><span>'+"
            "(i+1)+'. '+x.id+'</span><strong>'+x.value+'</strong></li>';}).join('')+'</ol>';}"
        ),
        (
            'sb.innerHTML=\'<h2>Workspace overview</h2><h3>Cross-Layer Dependencies</h3><table class="m"><thead>'
            "<tr><th>Layer</th>'+hc+'</tr></thead><tbody>'+rs+'</tbody></table><h3>Most Depended Upon (Fan-In)<"
            "/h3>'+rl(v.rankings.fan_in)+'<h3>Widest Blast Radius</h3>'+rl(v.rankings.blast_radius)+'<h3>Larges"
            "t Dependency Cone</h3>'+rl(v.rankings.cone_size);}"
        ),
        (
            "sb.querySelectorAll('[data-j]').forEach(function(el){el.onclick=function(){S.sel=el.getAttribute('"
            "data-j');draw();};});}"
        ),
        (
            "vs.onchange=function(){S.v=vs.value;S.sel=null;draw();};document.getElementById('flt').oninput=fun"
            "ction(e){S.q=e.target.value.trim().toLowerCase();draw();};"
        ),
        (
            "document.getElementById('em').onchange=function(e){S.em=e.target.value;draw();};document.getElemen"
            "tById('fm').onchange=function(e){S.fm=e.target.value;draw();};"
        ),
        (
            "document.getElementById('ob').onclick=function(e){S.opt=!S.opt;e.target.classList.toggle('active',"
            "S.opt);draw();};document.getElementById('th').onclick=function(){document.body.classList.toggle('d"
            "ark');};"
        ),
        (
            "let dr=null;const wp=document.getElementById('wrap');wp.onmousedown=function(e){if(!e.target.close"
            "st('.nd'))dr={x:e.clientX-S.tx,y:e.clientY-S.ty};};"
        ),
        (
            "window.onmousemove=function(e){if(!dr)return;S.tx=e.clientX-dr.x;S.ty=e.clientY-dr.y;const vp=docu"
            "ment.getElementById('vp');if(vp)vp.setAttribute('transform','translate('+S.tx+','+S.ty+') scale('+"
            "S.sc+')');};"
        ),
        (
            "window.onmouseup=function(){dr=null;};wp.onwheel=function(e){e.preventDefault();S.sc=Math.min(2.4,"
            "Math.max(0.25,S.sc*(e.deltaY<0?1.08:0.92)));const vp=document.getElementById('vp');if(vp)vp.setAtt"
            "ribute('transform','translate('+S.tx+','+S.ty+') scale('+S.sc+')');};draw();"
        ),
    ]
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{title}</title>"
        "<style>"
        ":root{--bg:#f8f8f6;--panel:#fff;--band:#efefeb;--band-b:#e2e2dc;--border:#e4e4df;--text:#18181b;--"
        "muted:#71717a;--edge:#a1a1aa;--card:#fff;--acc:#2563eb}"
        "body.dark{--bg:#0c0e14;--panel:#131722;--band:#171c29;--band-b:#252d40;--border:#262e42;--text:#f1"
        "f5f9;--muted:#94a3b8;--edge:#64748b;--card:#111520;--acc:#60a5fa}"
        "*{box-sizing:border-box}body{margin:0;font:13px/1.45 -apple-system,BlinkMacSystemFont,'Inter',sans"
        "-serif;background:var(--bg);color:var(--text);height:100vh;display:flex;flex-direction:column;over"
        "flow:hidden}"
        ".top{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:9px 16px;backg"
        "round:var(--panel);border-bottom:1px solid var(--border);flex-wrap:wrap}"
        ".ctrls{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.ctrl{display:inline-flex;align-item"
        "s:center;gap:5px;background:var(--bg);border:1px solid var(--border);border-radius:7px;padding:4px"
        " 8px;font-size:12px}"
        ".ctrl label{color:var(--muted);font-size:10.5px;font-weight:700;text-transform:uppercase}select,in"
        "put{background:transparent;border:none;color:var(--text);font:inherit;outline:none}"
        ".btn{background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:7px;paddi"
        "ng:5px 10px;font:600 12px/1 inherit;cursor:pointer}.btn.active{background:var(--acc);color:#fff;bo"
        "rder-color:var(--acc)}"
        ".leg{display:flex;align-items:center;gap:12px;padding:7px 16px;background:var(--panel);border-bott"
        "om:1px solid var(--border);overflow-x:auto;font-size:11.5px}"
        ".dot{width:8px;height:8px;border-radius:99px;display:inline-block}.main{flex:1;display:grid;grid-t"
        "emplate-columns:1fr 340px;min-height:0}"
        ".wrap{position:relative;overflow:hidden;background:var(--bg);cursor:grab}#svg{width:100%;height:10"
        "0%;display:block}"
        ".side{background:var(--panel);border-left:1px solid var(--border);overflow-y:auto;padding:14px 16px}"
        ".side h3{margin:15px 0 6px;font-size:10.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}"
        "table.m{width:100%;border-collapse:collapse;font-size:11px}table.m th,table.m td{padding:3px 4px;t"
        "ext-align:right;border-bottom:1px solid var(--border)}table.m td:first-child,table.m th:first-chil"
        "d{text-align:left;max-width:140px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}"
        ".rk{list-style:none;padding:0;margin:0}.rk li{display:flex;justify-content:space-between;padding:3"
        "px 0;cursor:pointer}.chip{display:inline-block;padding:2px 6px;margin:2px 3px 2px 0;border-radius:"
        "5px;background:var(--bg);border:1px solid var(--border);font-size:11px;cursor:pointer}"
        "</style></head><body>"
        "<div class='top'><div><strong id='ttl'></strong> <span id='st' style='color:var(--muted);margin-le"
        "ft:8px'></span></div>"
        "<div class='ctrls'><div class='ctrl'><label>View</label><select id='vs'></select></div>"
        "<div class='ctrl'><input id='flt' type='search' placeholder='Filter units (/)'></div>"
        "<div class='ctrl'><label>Edges</label><select id='em'><option value='structural'>Structural</optio"
        "n><option value='all'>All Direct</option></select></div>"
        "<button class='btn' id='ob' type='button'>Lazy Imports</button>"
        "<div class='ctrl'><label>Focus</label><select id='fm'><option value='both'>Both cones</option><opt"
        "ion value='deps'>Deps cone</option><option value='blast'>Blast radius</option></select></div>"
        "<button class='btn' id='th' type='button'>◐</button></div></div>"
        "<div class='leg' id='leg'></div>"
        "<div class='main'><div class='wrap' id='wrap'><svg id='svg' xmlns='http://www.w3.org/2000/svg'></s"
        "vg></div><aside class='side' id='side'></aside></div>"
        "<script>" + "\n".join(js_lines) + "</script></body></html>\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-html", type=Path, default=None)
    parser.add_argument("--export-json", type=Path, default=None)
    parser.add_argument("--export-svg", type=Path, default=None)
    args = parser.parse_args()
    atlas = build_ane_dictate_atlas(REPO_ROOT)
    if args.export_json:
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(json.dumps(atlas, indent=2) + "\n", encoding="utf-8")
    if args.export_svg:
        args.export_svg.parent.mkdir(parents=True, exist_ok=True)
        args.export_svg.write_text(
            render_bedrock_svg(atlas["views"]["cmake_targets"], "ane-dictate · CMake Target Architecture"),
            encoding="utf-8",
        )
    if args.export_html:
        args.export_html.parent.mkdir(parents=True, exist_ok=True)
        args.export_html.write_text(render_bedrock_html(atlas), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
