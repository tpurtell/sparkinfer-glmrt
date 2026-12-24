"""Offline SM120/SM121 export of the GLM 5.4 loop programs: valid headers, no spills."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

_SCRIPT = r"""
import re, subprocess, sys
from pathlib import Path
from b12x._lib.aot_target import describe_target
arch, out = sys.argv[1], Path(sys.argv[2])
describe_target(arch)
from b12x.integration.cuteafd._common import GLM54, GLM54_LOOP, exportable_compilation, validate_exported_header
from b12x.integration.cuteafd.context_split import compile_sparse_mla_partial_aot
from b12x.integration.cuteafd.glm54 import (compile_glm54_loop_boundary_aot, compile_glm54_loop_indices_aot,
                                            compile_glm54_mrope_rows_aot)
from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot
from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot
cases = {
    "mrope": compile_glm54_mrope_rows_aot,
    "boundary": compile_glm54_loop_boundary_aot,
    "boundary_split": lambda **k: compile_glm54_loop_boundary_aot(head_split=True, **k),
    "indices": compile_glm54_loop_indices_aot,
    "index_post": lambda **k: compile_glm_attention_stage_aot(GLM54, stage="index_post", max_rows=64, **k),
    "decode": lambda **k: compile_glm_sparse_mla_aot(GLM54_LOOP, route="decode", max_rows=64, **k),
    "partial": lambda **k: compile_sparse_mla_partial_aot(GLM54_LOOP, max_rows=64, head_count=32, num_splits=12, **k),
}
for name, build in cases.items():
    for live in (False, True):
        stem = name + ("_live" if live else "")
        with exportable_compilation():
            program = build(live_rows=live)
        assert (program.operands[-1].name == "live_rows_ptr") is live
        assert program.geometry.get("index_hadamard") is (True if name == "index_post" else None), stem
        if name == "indices":
            for scalars, refused in {(4, 5, 0): "", (4, 5, 5): "", (4, 5, 8): "", (4, 0, 0): "table_width", (4, -1, 0): "table_width",
                                     (4, 5, 4): "table_stride", (4, 5, -5): "table_stride"}.items():
                try:
                    program.validate_scalars(scalars)
                    reason = ""
                except ValueError as error:
                    reason = str(error)
                assert refused in reason and bool(refused) == bool(reason), (scalars, reason)
        program.export_to_c(str(out), stem, stem)
        validate_exported_header(program, out / f"{stem}.h", stem)
        blob = (out / f"{stem}.o").read_bytes()
        start = blob.index(b"\x7fELF", 4)
        while int.from_bytes(blob[start + 18:start + 20], "little") != 190:
            start = blob.index(b"\x7fELF", start + 4)
        (out / f"{stem}.cubin").write_bytes(blob[start:])
        usage = subprocess.check_output(["cuobjdump", "-res-usage", str(out / f"{stem}.cubin")], text=True)
        stacks = [int(x) for x in re.findall(r"\bSTACK:(\d+)", usage)]
        assert stacks and not any(stacks), (stem, usage)
        print("ok", arch, stem, len(stacks))
"""


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_loop_programs_export_without_spills(tmp_path, arch):
    done = subprocess.run([sys.executable, "-c", _SCRIPT, arch, str(tmp_path)], capture_output=True, text=True,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert done.returncode == 0, done.stderr[-4000:]
    assert done.stdout.count("ok ") == 14
