"""Wide dense decode contracts at the CuTe tracing boundary."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")


def test_wide_dense_cpu_aot(tmp_path):
    # Force fresh tracing even when the parent suite has warmed the program cache.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void",
               PYTHONPATH=str(Path(__file__).resolve().parents[2]), TMPDIR=str(tmp_path))
    subprocess.run([sys.executable, __file__], cwd=tmp_path, env=env, check=True, timeout=900)


def _trace():
    import torch
    from b12x._lib.aot_target import describe_target
    from b12x.integration.cuteafd import exportable_compilation
    from b12x.integration.cuteafd import qwen_dense as dense, qwen_dense_fp8 as fp8
    from b12x.integration.cuteafd._common import QWEN38_27B as g
    from b12x.integration.cuteafd.qwen4_gdn import gdn_replay_layout

    describe_target(120)
    # Header operands alone cannot tell whether the wrapper forwarded the pointer.
    launches = []

    def observe(cls):
        launch = cls._launch

        def checked(self, *args, **kwargs):
            launches.append((cls, kwargs.get("live_rows_ptr")))
            return launch(self, *args, **kwargs)

        cls._launch = checked

    for cls in (dense.MimoGqaAttention, dense.MimoSplitMerge, dense.MimoRowSplitMerge):
        observe(cls)

    crossovers = []
    project = fp8.Fp8Projection.__call__

    def checked_projection(self, x, w, scale, out, rows, fp8_rows, *args, **kwargs):
        crossovers.append(min(self.max_gemv_rows, int(fp8_rows)))
        return project(self, x, w, scale, out, rows, fp8_rows, *args, **kwargs)

    fp8.Fp8Projection.__call__ = checked_projection

    with exportable_compilation():
        for fmt, chunk, merge in (("fp8", 0, dense.MimoSplitMerge), ("i8", 512, dense.MimoRowSplitMerge)):
            launches.clear()
            program = dense.compile_qwen_dense_full_gqa_aot(
                g, max_rows=128, max_splits=32 if chunk else 1, split_chunk=chunk,
                kv_format=fmt, decode=True, live_rows=True)
            assert program.operands[-1].name == "live_rows_ptr"
            assert [cls for cls, ptr in launches] == [dense.MimoGqaAttention, merge], launches
            assert launches[0][1] is not None and launches[0][1] is launches[1][1], launches

        gdn = dense.compile_qwen_dense_gdn_aot(g, max_rows=128, norm_dtype=torch.bfloat16, decode=True)
        commit = dense.compile_qwen_dense_gdn_commit_aot(g, replay_rows=128)
        assert [s.name for s in gdn.scalars] == ["rows", "spec"]
        expected = gdn_replay_layout(g.gdn_key_heads, g.gdn_value_heads, g.gdn_conv_width, 128)
        for program in (gdn, commit):
            assert program.geometry["replay_rows"] == 128
            assert program.geometry["replay_bytes"] == expected["bytes"]
            assert "replay" in [op.name for op in program.operands]

        for compile_fn, count in ((fp8.compile_qwen_dense_projection_fp8_aot, 1),
                                  (fp8.compile_qwen_dense_ffn_fp8_aot, 2),
                                  (fp8.compile_qwen_dense_gdn_fp8_aot, 2)):
            crossovers.clear()
            compile_fn(g, max_rows=128, decode=True)
            assert len(crossovers) == count and min(crossovers) >= 128, crossovers
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    _trace()
