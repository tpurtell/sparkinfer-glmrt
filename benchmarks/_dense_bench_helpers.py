"""Shared dense benchmark helpers for reference weights and cubin spill inspection."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import re
import subprocess

import torch


def reference_weight(fmt, k, n, side, payload, scales):
    q = (
        payload.reshape(n, -1)
        if side == 1
        else payload.reshape(k // 128, n, -1).permute(1, 0, 2).reshape(n, -1)
    )
    if fmt == "int4_g32":
        values = torch.stack((q & 15, q >> 4), -1).reshape(n, k).float() - 8
    else:
        values = q.contiguous().view(torch.float8_e4m3fn).float()
    if fmt == "fp8_row":
        return values * scales[:, None]
    scale = (
        scales.reshape(n, k // 32)
        if side == 1
        else scales.reshape(k // 128, n, 4).permute(1, 0, 2).reshape(n, k // 32)
    )
    if fmt == "mxfp8":
        scale = torch.exp2(scale.float() - 127)
    return values * scale.float().repeat_interleave(32, 1)


def spill_check(program, directory):
    """Inspect the exact exported program's embedded cubins, not a profiled run."""
    directory.mkdir(parents=True, exist_ok=True)
    program.export_to_c(str(directory), "native", "bench_native")
    root = Path("/workspace/cuteafd")
    path = root / "scripts/qualify/deepseek_v41/inspect-cute-object.py"
    spec = importlib.util.spec_from_file_location("dense_cuda_images", path)
    inspector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inspector)
    images = list(inspector.cuda_images((directory / "native.o").read_bytes()))
    if not images:
        raise RuntimeError("native AOT export contains no cubins")
    records = []
    for index, (_, blob) in enumerate(images):
        cubin = directory / f"native-{index}.cubin"
        cubin.write_bytes(blob)
        resources = subprocess.check_output(
            ["/usr/local/cuda/bin/cuobjdump", "--dump-resource-usage", str(cubin)],
            text=True,
        )
        local = re.findall(r"LOCAL:(\d+)", resources)
        if not local:
            raise RuntimeError("cuobjdump returned no local-memory records")
        sass = subprocess.check_output(
            ["/usr/local/cuda/bin/cuobjdump", "--dump-sass", str(cubin)],
            text=True,
        )
        records.append(
            dict(
                sha256=hashlib.sha256(blob).hexdigest(),
                resources=resources,
                local_bytes=list(map(int, local)),
                stack_bytes=list(map(int, re.findall(r"STACK:(\d+)", resources))),
                local_load_store_instructions=len(re.findall(r"\b(?:LDL|STL)(?:\.|\s)", sass)),
            )
        )
    return records
