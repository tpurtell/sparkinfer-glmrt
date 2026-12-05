#!/usr/bin/env python3
"""Pure-CPU offline AOT exporter and cubin resource auditor for Kimi EXLR8-v4 PMUL1x-F16 K1.5.

Compiles all Kimi PMUL1x K1.5 programs for SM120 (coordinator / F32 partials)
or SM121 (spark / BF16 compact replies) with ``CUDA_VISIBLE_DEVICES=""``,
validates every exported C header and manifest entry against ``pmul_contract``,
and asserts ``STACK=0`` and ``LOCAL=0`` for every kernel via ``cuobjdump``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile


def _cuda_images(data: bytes) -> list[tuple[int, int, bytes]]:
    """Extract embedded little-endian ELF64 CUDA cubins ``(offset, flags, cubin)``."""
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
            if kind != 8:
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


def audit_object_resources(
    obj_path: Path, cuobjdump: str = "cuobjdump"
) -> tuple[list[dict[str, object]], int, list[str]]:
    """Extract embedded cubins from ``obj_path``, audit resources, and return
    ``(records, total_cubin_bytes, cubin_sha256s)``."""
    images = _cuda_images(obj_path.read_bytes())
    if not images:
        raise RuntimeError(f"{obj_path}: no embedded CUDA ELF images found")
    records: list[dict[str, object]] = []
    total_cubin_bytes = 0
    cubin_sha256s: list[str] = []
    with tempfile.TemporaryDirectory(prefix="pmul_res_") as tmp:
        for idx, (_, flags, cubin) in enumerate(images):
            total_cubin_bytes += len(cubin)
            cubin_sha256s.append(hashlib.sha256(cubin).hexdigest())
            cubin_path = Path(tmp) / f"{obj_path.stem}.{idx}.cubin"
            cubin_path.write_bytes(cubin)
            out = subprocess.check_output(
                [cuobjdump, "--dump-resource-usage", str(cubin_path)],
                text=True,
                stderr=subprocess.STDOUT,
            )
            image_records: list[dict[str, object]] = []
            current: dict[str, object] | None = None
            for line in out.splitlines():
                m_fn = re.search(r"Function\s+([^:]+):", line)
                if m_fn:
                    if current is not None:
                        image_records.append(current)
                    current = {
                        "function": m_fn.group(1).strip(),
                        "image_index": idx,
                        "elf_flags": hex(flags),
                        "cubin_bytes": len(cubin),
                    }
                if current is not None:
                    for field in ("REG", "STACK", "SHARED", "LOCAL"):
                        m = re.search(rf"\b{field}:(\d+)", line)
                        if m:
                            current[field.lower()] = int(m.group(1))
                    cm = re.search(r"\bCONSTANT\[0\]:(\d+)", line)
                    if cm:
                        current["const0"] = int(cm.group(1))
            if current is not None:
                image_records.append(current)
            if not image_records:
                raise RuntimeError(
                    f"{obj_path}: cuobjdump returned no kernel resource records for cubin image {idx}"
                )
            for rec in image_records:
                missing = [f for f in ("reg", "stack", "shared", "local") if f not in rec]
                if missing:
                    raise RuntimeError(
                        f"{obj_path}: cubin image {idx} function {rec['function']!r} missing resource fields {missing}"
                    )
            records.extend(image_records)
    return records, total_cubin_bytes, cubin_sha256s


def _git_head(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=("120", "121"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cuobjdump", default="cuobjdump")
    args = parser.parse_args()

    import cutlass
    import torch
    from b12x._lib.aot_target import describe_target
    from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
    from b12x.integration.cuteafd.pmul import pmul_export_programs
    from b12x.integration.cuteafd.pmul_contract import Role, validate_manifest_entry

    role = Role.RTX if args.arch == "120" else Role.SPARK
    describe_target(int(args.arch))
    args.output.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]
    programs_list: list[dict[str, object]] = []
    total_cubin = 0
    total_obj = 0

    for name, op, params, factory in pmul_export_programs(role):
        print(f"Exporting {name} ({op}, sm{args.arch}) ...", flush=True)
        with exportable_compilation():
            program = factory()
            program.export_to_c(str(args.output), name, name)
        header = args.output / f"{name}.h"
        obj = args.output / f"{name}.o"
        hdr_info = validate_exported_header(program, header, name)
        cap_rows = int(program.geometry["max_rows"])
        obj_bytes = obj.read_bytes()
        hdr_bytes = header.read_bytes()
        resources, cubin_bytes, cubin_sha256s = audit_object_resources(obj, args.cuobjdump)
        for rec in resources:
            if rec["stack"] != 0 or rec["local"] != 0:
                raise RuntimeError(
                    f"{name} ({rec['function']}): forbidden spill STACK={rec['stack']} LOCAL={rec['local']}"
                )
        entry = {
            "name": name,
            "family": "kimi_pmul1x_k1p5",
            "op": op,
            "params": params,
            "capacity_rows": cap_rows,
            "geometry": program.geometry,
            "pointers": [
                {"name": o.name, "dtype": str(o.dtype).removeprefix("torch."), "shape": o.shape, "role": o.role}
                for o in program.operands
            ],
            "scalars": [{"name": s.name, "type": s.ctype} for s in program.scalars],
            "scratch_bytes_at_capacity": program.scratch_bytes(cap_rows),
            "entry": hdr_info["symbol"],
            "header": hdr_info,
            "object_bytes": len(obj_bytes),
            "header_bytes": len(hdr_bytes),
            "cubin_bytes": cubin_bytes,
            "object_sha256": hashlib.sha256(obj_bytes).hexdigest(),
            "header_sha256": hashlib.sha256(hdr_bytes).hexdigest(),
            "cubin_sha256s": cubin_sha256s,
            "resources": resources,
        }
        validate_manifest_entry(entry)
        programs_list.append(entry)
        total_cubin += cubin_bytes
        total_obj += len(obj_bytes)
        if torch.cuda.is_initialized():
            raise RuntimeError(f"{name}: unexpected live CUDA initialization")
        print(
            f"  OK {name}: cubin={cubin_bytes}B obj={len(obj_bytes)}B "
            + ", ".join(
                f"{r['function']}(REG={r['reg']} STACK={r['stack']} SMEM={r['shared']} LOCAL={r['local']})"
                for r in resources
            ),
            flush=True,
        )

    manifest = {
        "schema_version": 1,
        "arch": f"sm{args.arch}",
        "role": role.value,
        "source_commit": _git_head(repo_root),
        "cutlass_version": str(getattr(cutlass, "__version__", "unknown")),
        "total_cubin_bytes": total_cubin,
        "total_object_bytes": total_obj,
        "programs": programs_list,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"ALL {len(programs_list)} sm{args.arch} programs exported & verified clean "
        f"(total_cubin_bytes={total_cubin}, total_object_bytes={total_obj}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
