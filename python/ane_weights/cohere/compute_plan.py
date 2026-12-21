"""CoreML `MLComputePlan` inspection helpers for single- and multi-function `.mlmodelc` bundles."""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path


def _build_swift_compute_plan_script(
    targets: Sequence[tuple[Path, str | None]],
    *,
    include_index: bool,
) -> str:
    """Generates a Swift script that walks `MLComputePlan` operations recursively and prints placement stats."""
    walker_body = (
        "var total = 0, ane = 0, cpu = 0, gpu = 0\n"
        "var nonAne: [(String, String)] = []\n"
        "func walk(_ block: MLModelStructure.Program.Block) {\n"
        "  for op in block.operations {\n"
        "    let name = op.operatorName\n"
        '    let kind = name.split(separator: ".").last.map(String.init) ?? name\n'
        "    let u = plan.deviceUsage(for: op)\n"
        '    if u == nil && kind != "const" && !kind.hasPrefix("constexpr_") {\n'
        '      fputs("Missing compute placement for \\(name)\\n", stderr)\n'
        "      exit(1)\n"
        "    }\n"
        "    if let u = u {\n"
        "      total += 1\n"
        "      switch u.preferred {\n"
        "      case .neuralEngine: ane += 1\n"
        "      case .cpu:\n"
        "        cpu += 1\n"
        '        nonAne.append(("CPU", name))\n'
        "      case .gpu:\n"
        "        gpu += 1\n"
        '        nonAne.append(("GPU", name))\n'
        "      @unknown default:\n"
        '        fputs("Unknown compute placement for \\(name)\\n", stderr)\n'
        "        exit(1)\n"
        "      }\n"
        "    }\n"
        "    for sub in op.blocks {\n"
        "      walk(sub)\n"
        "    }\n"
        "  }\n"
        "}\n"
        "walk(fn.block)\n"
    )
    if not include_index:
        mlmodelc_dir, function_name = targets[0]
        fn_key = function_name if function_name is not None else "main"
        return (
            "import CoreML\nimport Foundation\n"
            f"let url = URL(fileURLWithPath: {json.dumps(str(mlmodelc_dir))})\n"
            "let cfg = MLModelConfiguration()\n"
            "cfg.computeUnits = .cpuAndNeuralEngine\n"
            + (f"cfg.functionName = {json.dumps(function_name)}\n" if function_name is not None else "")
            + "let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)\n"
            "guard case let .program(prog) = plan.modelStructure,\n"
            f"      let fn = prog.functions[{json.dumps(fn_key)}] else {{\n"
            '  fputs("Missing function in compiled model\\n", stderr)\n'
            "  exit(1)\n"
            "}\n"
            + walker_body
            + "for (dev, opName) in nonAne {\n"
            '  print("NON_ANE\\t\\(dev)\\t\\(opName)")\n'
            "}\n"
            'print("TOTAL\\t\\(total)\\t\\(ane)\\t\\(cpu)\\t\\(gpu)")\n'
        )

    entries_swift = ",\n".join(
        f"  ({json.dumps(str(path))}, {json.dumps(fn_name) if fn_name is not None else 'nil'})"
        for path, fn_name in targets
    )
    indented_walker = "\n".join("  " + line for line in walker_body.splitlines()) + "\n"
    return (
        "import CoreML\nimport Foundation\n"
        f"let targets: [(String, String?)] = [\n{entries_swift}\n]\n"
        "for (idx, item) in targets.enumerated() {\n"
        "  let url = URL(fileURLWithPath: item.0)\n"
        "  let cfg = MLModelConfiguration()\n"
        "  cfg.computeUnits = .cpuAndNeuralEngine\n"
        "  if let fnName = item.1 { cfg.functionName = fnName }\n"
        "  let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)\n"
        '  let fnKey = item.1 ?? "main"\n'
        "  guard case let .program(prog) = plan.modelStructure,\n"
        "        let fn = prog.functions[fnKey] else {\n"
        '    fputs("Missing function \\(fnKey) in \\(item.0)\\n", stderr)\n'
        "    exit(1)\n"
        "  }\n"
        + indented_walker
        + "  for (dev, opName) in nonAne {\n"
        '    print("NON_ANE\\t\\(idx)\\t\\(dev)\\t\\(opName)")\n'
        "  }\n"
        '  print("TOTAL\\t\\(idx)\\t\\(total)\\t\\(ane)\\t\\(cpu)\\t\\(gpu)")\n'
        "}\n"
    )


def inspect_compute_plan(mlmodelc_dir: Path, *, function_name: str | None = None) -> dict[str, object]:
    """Inspects ANE/CPU/GPU compute placement for one compiled `.mlmodelc` (or one function inside it)."""
    # CoreML Python MLComputePlan exposes functions by name on multi-function models when loaded with default config,
    # and we verify exact function placement via Swift/CoreML MLModelConfiguration.functionName when specified.
    if function_name is not None:
        swift_src = _build_swift_compute_plan_script([(mlmodelc_dir, function_name)], include_index=False)
        with tempfile.TemporaryDirectory(prefix="cohere_mf_plan_") as td:
            sf = Path(td) / "plan.swift"
            sf.write_text(swift_src, encoding="utf-8")
            proc = subprocess.run(["swift", str(sf)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"MultiFunction compute placement failed for {function_name}: {detail}")
        total = ane = cpu = gpu = 0
        non_ane_ops: list[dict[str, str]] = []
        found_total = False
        for line in proc.stdout.strip().splitlines():
            cols = line.split("\t")
            if cols[0] == "NON_ANE" and len(cols) >= 3:
                non_ane_ops.append({"op": cols[2], "device": cols[1]})
            elif cols[0] == "TOTAL" and len(cols) == 5:
                total, ane, cpu, gpu = (int(x) for x in cols[1:5])
                found_total = True
        if not found_total or not total:
            raise RuntimeError(f"No compute placement evidence for compiled model function {function_name}")
        return {"total_ops": total, "ane_ops": ane, "cpu_ops": cpu, "gpu_ops": gpu, "non_ane_ops": non_ane_ops}

    import coremltools as ct

    plan = ct.models.compute_plan.MLComputePlan.load_from_path(
        str(mlmodelc_dir),
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    program = plan.model_structure.program
    stats: dict[str, object] = {"total_ops": 0, "ane_ops": 0, "cpu_ops": 0, "gpu_ops": 0, "non_ane_ops": []}

    def walk(block) -> None:
        for op in block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            kind = op.operator_name.rsplit(".", 1)[-1]
            if usage is None and kind != "const" and not kind.startswith("constexpr_"):
                raise RuntimeError(f"Missing compute placement for {op.operator_name}")
            if usage is not None:
                stats["total_ops"] = int(stats["total_ops"]) + 1
                dev = type(usage.preferred_compute_device).__name__
                if dev == "MLNeuralEngineComputeDevice":
                    stats["ane_ops"] = int(stats["ane_ops"]) + 1
                elif dev == "MLCPUComputeDevice":
                    stats["cpu_ops"] = int(stats["cpu_ops"]) + 1
                    stats["non_ane_ops"].append({"op": op.operator_name, "device": "CPU"})
                elif dev == "MLGPUComputeDevice":
                    stats["gpu_ops"] = int(stats["gpu_ops"]) + 1
                    stats["non_ane_ops"].append({"op": op.operator_name, "device": "GPU"})
                else:
                    raise RuntimeError(f"Unknown compute placement for {op.operator_name}: {dev}")
            for sub in getattr(op, "blocks", ()):
                walk(sub)

    walk(program.functions["main"].block)
    if not stats["total_ops"]:
        raise RuntimeError("No compute placement evidence for compiled model")
    return stats


def inspect_compute_plans_batch(targets: Sequence[tuple[Path, str | None]]) -> list[dict[str, object]]:
    """Checks MLComputePlan placement for multiple targets, batching multifunction checks into one `swift` run."""
    if not targets:
        return []
    if len(targets) == 1 or all(fn_name is None for _, fn_name in targets):
        return [inspect_compute_plan(path, function_name=fn_name) for path, fn_name in targets]

    swift_src = _build_swift_compute_plan_script(targets, include_index=True)
    with tempfile.TemporaryDirectory(prefix="cohere_mf_plan_batch_") as td:
        sf = Path(td) / "plan_batch.swift"
        sf.write_text(swift_src, encoding="utf-8")
        proc = subprocess.run(["swift", str(sf)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"Batched MultiFunction compute placement failed: {detail}")

    results: list[dict[str, object] | None] = [None] * len(targets)
    non_ane_by_idx: list[list[dict[str, str]]] = [[] for _ in targets]
    for line in proc.stdout.strip().splitlines():
        cols = line.split("\t")
        if cols[0] == "NON_ANE" and len(cols) >= 4:
            non_ane_by_idx[int(cols[1])].append({"op": cols[3], "device": cols[2]})
        elif cols[0] == "TOTAL" and len(cols) == 6:
            idx = int(cols[1])
            total, ane, cpu, gpu = (int(x) for x in cols[2:6])
            if not total:
                raise RuntimeError(f"No compute placement evidence for {targets[idx]}")
            results[idx] = {
                "total_ops": total,
                "ane_ops": ane,
                "cpu_ops": cpu,
                "gpu_ops": gpu,
                "non_ane_ops": non_ane_by_idx[idx],
            }
    if any(r is None for r in results):
        missing = [i for i, r in enumerate(results) if r is None]
        raise RuntimeError(f"Missing batched MLComputePlan output for target indices {missing}")
    return [r for r in results if r is not None]
