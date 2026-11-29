"""Export the representative K3 attention programs for offline SM120 inspection."""
import argparse
import os
from functools import partial
from pathlib import Path


def cases(controls):
    from b12x.integration.cuteafd._common import INKLING2_MINI, INKLING2_SMALL, MIMO_V26_PRO
    from b12x.integration.cuteafd._muse_attention import compile_attention_aot as muse
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot as ink
    from b12x.integration.cuteafd.mimo_attention import compile_mimo_attention_aot
    from b12x.integration.cuteafd.minimax_attention import compile_minimax_attention_aot as minimax
    from b12x.integration.cuteafd.qwen4_attention import compile_qwen4_sparse_gqa_aot as qwen
    from b12x.integration.cuteafd.region_attention import compile_selected_gqa_aot

    mimo = partial(compile_mimo_attention_aot, MIMO_V26_PRO)
    step = partial(compile_selected_gqa_aot, query_heads=64, kv_heads=4)
    decode = dict(route="decode", max_rows=32)
    prefill = dict(route="prefill", max_rows=2048)

    if controls:
        for fmt in ("bf16", "fp8"):
            yield f"mimo_{fmt}", mimo(kind="full", kv=fmt, **decode)
            yield f"muse_{fmt}", muse(kind="full", kv_cache=fmt, **decode)
            yield f"ink_{fmt}", ink(INKLING2_MINI, kind="global", kv_format=fmt, **prefill)
            yield f"qwen_{fmt}", qwen(kv_format=fmt, **decode)
            yield f"step_{fmt}", step(kv_format=fmt)
        yield "minimax_fp8", minimax(max_rows=32, max_batch=32, kv_format="fp8")
        return

    yield "mimo", mimo(kind="full", kv="i8:i4", **decode)
    yield "mimo_pre", mimo(kind="full", kv="i4", **prefill)
    yield "mimo_swa", mimo(kind="swa", kv="i8", **prefill)
    yield "muse", muse(kind="full", kv_cache="i8:i4", **decode)
    yield "muse_swa", muse(kind="swa", kv_cache="i8", **prefill)
    yield "ink", ink(INKLING2_SMALL, kind="global", kv_format="i8:i4", **decode)
    yield "ink_pre", ink(INKLING2_MINI, kind="global", kv_format="i4", **prefill)
    yield "ink_local", ink(INKLING2_SMALL, kind="local", kv_format="i8", **prefill)
    yield "qwen", qwen(kv_format="i8:i4", **decode)
    yield "qwen_pre", qwen(kv_format="i4", **prefill)
    yield "step", step(kv_format="i8:i4")
    yield "step_swa", compile_selected_gqa_aot(query_heads=32, kv_heads=2, selection_groups=1,
                                              selection_width=512, kv_format="i8")
    yield "minimax", minimax(max_rows=32, max_batch=32, kv_format="i8:i4")
    yield "minimax_ext", minimax(max_rows=2048, max_batch=32, mode="extend", kv_format="i8:i4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--controls", action="store_true", help="export the native BF16/FP8 comparison cases")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from b12x._lib.aot_target import describe_target
    describe_target("sm120")
    from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header

    args.output.mkdir(exist_ok=True, parents=True)
    with exportable_compilation():
        for name, program in cases(args.controls):
            program.export_to_c(args.output, name, name)
            validate_exported_header(program, args.output / f"{name}.h", name)
            print(name, flush=True)


if __name__ == "__main__":
    main()
