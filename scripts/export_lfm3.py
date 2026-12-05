#!/usr/bin/env python3
"""Offline CPU-only SM120 AOT exporter and resource census for LFM3 programs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile


def cuda_images(data: bytes) -> list[tuple[int, int, bytes]]:
    """Extract embedded little-endian ELF64 CUDA images ``(offset, flags, cubin)``."""
    images: list[tuple[int, int, bytes]] = []
    offset = 0
    while (offset := data.find(b"\x7fELF", offset)) >= 0:
        start = offset
        offset += 4
        if len(data) - start < 64:
            continue
        blob = memoryview(data)[start:]
        if bytes(blob[:6]) != b"\x7fELF\x02\x01":
            continue
        if struct.unpack_from("<H", blob, 18)[0] != 190:
            continue
        flags = struct.unpack_from("<I", blob, 48)[0]
        phoff, shoff = struct.unpack_from("<QQ", blob, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", blob, 54)
        if phsize != 56 or shsize != 64 or not shcount:
            raise ValueError(f"unsupported CUDA ELF tables at {start}")
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        if end > len(blob):
            raise ValueError(f"truncated CUDA ELF tables at {start}")
        for i in range(shcount):
            entry = shoff + i * shsize
            kind = struct.unpack_from("<I", blob, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", blob, entry + 24)
            if kind != 8:  # SHT_NOBITS has no file payload.
                end = max(end, pos + size)
        for i in range(phcount):
            entry = phoff + i * phsize
            pos = struct.unpack_from("<Q", blob, entry + 8)[0]
            size = struct.unpack_from("<Q", blob, entry + 32)[0]
            end = max(end, pos + size)
        if end > len(blob):
            raise ValueError(f"truncated CUDA ELF payload at {start}")
        images.append((start, flags, bytes(blob[:end])))
        offset = start + end
    return images


def cuda_elf_flags(blob: bytes) -> list[int]:
    """Return ELF header flags for every embedded little-endian ELF64 CUDA image."""
    return [flags for _, flags, _ in cuda_images(blob)]


def parse_resource_usage(obj_path: Path, cuobjdump: str = "cuobjdump") -> list[dict[str, object]]:
    """Extract embedded cubins from ``obj_path`` and parse ``cuobjdump --dump-resource-usage``."""
    data = obj_path.read_bytes()
    images = cuda_images(data)
    if not images:
        raise RuntimeError(f"{obj_path}: no embedded CUDA ELF images found")
    records: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, (_, flags, cubin) in enumerate(images):
            cubin_path = Path(tmpdir) / f"{obj_path.stem}.{idx}.cubin"
            cubin_path.write_bytes(cubin)
            out = subprocess.check_output(
                [cuobjdump, "--dump-resource-usage", str(cubin_path)],
                text=True,
                stderr=subprocess.STDOUT,
            )
            current: dict[str, object] | None = None
            for line in out.splitlines():
                func_match = re.search(r"Function\s+([^:]+):", line)
                if func_match:
                    if current is not None:
                        records.append(current)
                    current = {
                        "function": func_match.group(1).strip(),
                        "image_index": idx,
                        "elf_flags": hex(flags),
                    }
                if current is not None:
                    for field in ("REG", "STACK", "SHARED", "LOCAL", "TEXTURE", "SURFACE", "SAMPLER"):
                        m = re.search(rf"\b{field}:(\d+)", line)
                        if m:
                            current[field.lower()] = int(m.group(1))
                    cm = re.search(r"\bCONSTANT\[0\]:(\d+)", line)
                    if cm:
                        current["constant0"] = int(cm.group(1))
            if current is not None:
                records.append(current)
    if not records:
        raise RuntimeError(f"{obj_path}: cuobjdump returned no kernel resource records")
    return records


def baseline_specs(capacity: int) -> list[tuple[str, str, dict[str, object]]]:
    """The 60 baseline LFM3 SM120 program specs (preserved unchanged)."""
    specs: list[tuple[str, str, dict[str, object]]] = [
        ("rope_tables", "rope.compile_rope_tables_aot", {"rotary_span": 128}),
        (
            "rms",
            "pointwise.compile_affine_norm_aot",
            {
                "width": 2048,
                "eps": 1e-5,
                "input_dtype": "bfloat16",
                "parameter_dtype": "bfloat16",
                "round_normalized_before_weight": True,
            },
        ),
        ("residual", "media.compile_bf16_residual_add_aot", {"width": 2048}),
    ]
    projections: set[tuple[int, int]] = set()
    head_norms: set[int] = set()
    for world in (1, 2):
        kv_heads, heads = 4 // world, 16 // world
        channels, kv_width = 2048 // world, kv_heads * 128
        projections.update(
            (
                (2048, 3 * channels),
                (channels, 2048),
                (2048, channels),
                (2048, kv_width),
                (2048, heads),
                (2048, 128000 // world),
            )
        )
        specs.append((f"tp{world}_embed", "lfm3.compile_embedding", {"vocab": 128000 // world}))
        specs.append(
            (f"tp{world}_conv", "lfm3.compile_short_conv", {"channels": channels, "max_rows": capacity})
        )
        specs.append((f"tp{world}_gate", "pointwise.compile_head_gate_aot", {"heads": heads, "dim": 128}))
        specs.append(
            (f"tp{world}_ffn", "fp8_moe.lfm3_dense_nvfp4", {"world": world, "max_rows": capacity})
        )
        head_norms.update((heads, kv_heads))
        for fmt in ("bf16", "fp8", "i8", "i8:i4", "i4"):
            tag = fmt.replace(":", "_")
            specs.append((f"tp{world}_pack_{tag}", "lfm3.compile_kv_pack", {"kv_heads": kv_heads, "fmt": fmt}))
            specs.append(
                (
                    f"tp{world}_full_{tag}",
                    "lfm3.compile_gqa",
                    {"kv_heads": kv_heads, "fmt": fmt, "max_rows": capacity},
                )
            )
            if fmt in ("bf16", "fp8", "i8"):
                specs.append(
                    (
                        f"tp{world}_swa_{tag}",
                        "lfm3.compile_gqa",
                        {"kv_heads": kv_heads, "fmt": fmt, "max_rows": capacity, "sliding": True},
                    )
                )
    for heads in sorted(head_norms):
        specs.append(
            (
                f"norm_h{heads}",
                "pointwise.compile_affine_norm_aot",
                {
                    "width": 128,
                    "heads": heads,
                    "eps": 1e-5,
                    "input_dtype": "bfloat16",
                    "parameter_dtype": "bfloat16",
                    "round_normalized_before_weight": True,
                },
            )
        )
        for pairs in (32, 64):
            specs.append(
                (f"rope_h{heads}_p{pairs}", "lfm3.compile_rotary", {"heads": heads, "active_pairs": pairs})
            )
    for width, outputs in sorted(projections):
        specs.append(
            (
                f"linear_{width}_{outputs}",
                "pointwise.compile_bf16_projection_aot",
                {"width": width, "outputs": outputs},
            )
        )
    return specs


def fused_specs(capacity: int, *, include_qkv_only: bool = False) -> list[tuple[str, str, dict[str, object]]]:
    """Additive fused LFM3 SM120 program specs."""
    specs: list[tuple[str, str, dict[str, object]]] = [
        ("rms_norm", "lfm3.compile_rms_norm", {"width": 2048, "eps": 1e-5}),
        ("post_norm_residual", "lfm3.compile_post_norm_residual", {"width": 2048, "eps": 1e-5}),
        (
            "post_norm_residual_pre_norm",
            "lfm3.compile_post_norm_residual_pre_norm",
            {"width": 2048, "eps": 1e-5},
        ),
        ("linear_2048_3088", "pointwise.compile_bf16_projection_aot", {"width": 2048, "outputs": 3088}),
        ("linear_2048_1544", "pointwise.compile_bf16_projection_aot", {"width": 2048, "outputs": 1544}),
    ]
    if include_qkv_only:
        specs.append(
            ("linear_2048_1536", "pointwise.compile_bf16_projection_aot", {"width": 2048, "outputs": 1536})
        )
    for world in (1, 2):
        kv_heads = 4 // world
        for fmt in ("bf16", "fp8", "i8", "i8:i4", "i4"):
            tag = fmt.replace(":", "_")
            specs.append(
                (
                    f"tp{world}_qkvg_post_full_{tag}",
                    "lfm3.compile_qkv_post",
                    {"kv_heads": kv_heads, "fmt": fmt, "active_pairs": 32, "with_gate": True},
                )
            )
            if include_qkv_only:
                specs.append(
                    (
                        f"tp{world}_qkv_post_full_{tag}",
                        "lfm3.compile_qkv_post",
                        {"kv_heads": kv_heads, "fmt": fmt, "active_pairs": 32, "with_gate": False},
                    )
                )
            specs.append(
                (
                    f"tp{world}_full_gated_{tag}",
                    "lfm3.compile_gqa_gated",
                    {"kv_heads": kv_heads, "fmt": fmt, "max_rows": capacity, "sliding": False},
                )
            )
            if fmt in ("bf16", "fp8", "i8"):
                specs.append(
                    (
                        f"tp{world}_qkvg_post_swa_{tag}",
                        "lfm3.compile_qkv_post",
                        {"kv_heads": kv_heads, "fmt": fmt, "active_pairs": 64, "with_gate": True},
                    )
                )
                if include_qkv_only:
                    specs.append(
                        (
                            f"tp{world}_qkv_post_swa_{tag}",
                            "lfm3.compile_qkv_post",
                            {"kv_heads": kv_heads, "fmt": fmt, "active_pairs": 64, "with_gate": False},
                        )
                    )
                specs.append(
                    (
                        f"tp{world}_swa_gated_{tag}",
                        "lfm3.compile_gqa_gated",
                        {"kv_heads": kv_heads, "fmt": fmt, "max_rows": capacity, "sliding": True},
                    )
                )
    return specs


def _resolve_and_compile(factory_name: str, kwargs: dict[str, object]):
    import torch
    from b12x.integration.cuteafd import lfm3, media, pointwise, rope
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, compile_fp8_moe_aot

    kw = dict(kwargs)
    for dtype_key in ("input_dtype", "parameter_dtype"):
        if kw.get(dtype_key) == "bfloat16":
            kw[dtype_key] = torch.bfloat16
    if factory_name == "fp8_moe.lfm3_dense_nvfp4":
        return compile_fp8_moe_aot(
            g=GEOMETRIES["lfm3_dense_nvfp4"].with_tp(int(kw["world"])),
            route="stream",
            max_rows=int(kw["max_rows"]),
            wire=False,
        )
    mod_name, fn_name = factory_name.split(".", 1)
    module = {"lfm3": lfm3, "media": media, "pointwise": pointwise, "rope": rope}[mod_name]
    return getattr(module, fn_name)(**kw)


def _worker_init(arch: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
    os.environ["B12X_COMPILE_MEMORY_CACHE"] = "0"
    from b12x._lib.aot_target import describe_target

    describe_target(arch)


def _export_one(
    label: str,
    group: str,
    factory_name: str,
    kwargs: dict[str, object],
    output_dir: str,
    arch: int,
    rows: int,
    check_resources: bool,
    cuobjdump: str,
) -> dict[str, object]:
    import torch
    from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header

    out = Path(output_dir)
    stem = f"lfm3_{label}"
    with exportable_compilation():
        program = _resolve_and_compile(factory_name, kwargs)
        program.export_to_c(str(out), stem, f"cuteafd_{stem}")
    checked = validate_exported_header(program, out / f"{stem}.h", f"cuteafd_{stem}")
    blob = (out / f"{stem}.o").read_bytes()
    flags = cuda_elf_flags(blob)
    if not flags or any((f >> 8) & 0xFF != arch for f in flags):
        raise RuntimeError(f"{stem}: unexpected embedded CUDA ELF flags {[hex(f) for f in flags]}")
    resources = parse_resource_usage(out / f"{stem}.o", cuobjdump) if check_resources else []
    if torch.cuda.is_initialized():
        raise RuntimeError(f"{stem}: offline AOT export initialized CUDA")
    return {
        "label": label,
        "stem": stem,
        "group": group,
        "program_name": program.name,
        "factory": factory_name,
        "abi": program.abi,
        "geometry": dict(program.geometry),
        "scratch_bytes_at_capacity": program.scratch_bytes(rows),
        **checked,
        "cuda_elf_flags": [hex(f) for f in flags],
        "object_sha256": hashlib.sha256(blob).hexdigest(),
        "resources": resources,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=(120,), type=int, default=120)
    parser.add_argument("--scope", choices=("baseline", "fused", "all"), default="all")
    parser.add_argument("--include-qkv-only", action="store_true")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--check-resources", action="store_true")
    parser.add_argument("--cuobjdump", default="cuobjdump")
    args = parser.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("CUDA_VISIBLE_DEVICES must be empty for CPU-only AOT export")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
    os.environ["B12X_COMPILE_MEMORY_CACHE"] = "0"

    import torch
    from b12x.integration.cuteafd import lfm3 as lfm3_mod

    args.output.mkdir(parents=True, exist_ok=True)
    work: list[tuple[str, str, str, dict[str, object]]] = []
    if args.scope in ("baseline", "all"):
        for label, factory_name, kw in baseline_specs(args.rows):
            work.append((label, "baseline", factory_name, kw))
    if args.scope in ("fused", "all"):
        for label, factory_name, kw in fused_specs(args.rows, include_qkv_only=args.include_qkv_only):
            work.append((label, "fused", factory_name, kw))

    results: dict[str, dict[str, object]] = {}
    if args.workers <= 1 or len(work) <= 1:
        _worker_init(args.arch)
        for label, group, factory_name, kw in work:
            rec = _export_one(
                label, group, factory_name, kw, str(args.output),
                args.arch, args.rows, args.check_resources, args.cuobjdump,
            )
            results[label] = rec
            print(f"[{group}] exported {rec['stem']} ({rec['object_sha256'][:12]})", flush=True)
    else:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(args.arch,),
        ) as pool:
            futures = {
                pool.submit(
                    _export_one,
                    label,
                    group,
                    factory_name,
                    kw,
                    str(args.output),
                    args.arch,
                    args.rows,
                    args.check_resources,
                    args.cuobjdump,
                ): (label, group)
                for label, group, factory_name, kw in work
            }
            for fut in as_completed(futures):
                label, group = futures[fut]
                rec = fut.result()
                results[label] = rec
                print(f"[{group}] exported {rec['stem']} ({rec['object_sha256'][:12]})", flush=True)

    ordered = [results[label] for label, _, _, _ in work]
    if args.check_resources:
        violations: list[str] = []
        for rec in ordered:
            if rec["group"] != "fused":
                continue
            for fn in rec["resources"]:
                func_name = str(fn["function"])
                stack = int(fn.get("stack", 0))
                local = int(fn.get("local", 0))
                is_shared_mimo_attn = "_mimo_kernelsMimoGqaAttention" in func_name
                if local != 0 or (not is_shared_mimo_attn and stack != 0):
                    violations.append(
                        f"{rec['stem']}::{func_name} STACK={stack} LOCAL={local}"
                    )
        if violations:
            raise RuntimeError("Fused kernel resource violations:\n" + "\n".join(violations))

    receipt = {
        "arch": args.arch,
        "scope": args.scope,
        "rows": args.rows,
        "lfm3_source_sha256": hashlib.sha256(Path(lfm3_mod.__file__).read_bytes()).hexdigest(),
        "cutlass_version": importlib.metadata.version("nvidia-cutlass-dsl"),
        "torch_version": torch.__version__,
        "program_count": len(ordered),
        "programs": ordered,
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if torch.cuda.is_initialized():
        raise RuntimeError("offline LFM3 AOT export initialized CUDA")
    print(f"wrote {len(ordered)} programs to {args.output / 'receipt.json'}", flush=True)


if __name__ == "__main__":
    main()
