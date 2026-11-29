"""Offline target-only K4 CuTe compilation + generated C ABI validation.

Run from the repository root with CUDA_VISIBLE_DEVICES="" and PYTHONPATH=.
Output is local working data; never launch the generated objects.
"""
import argparse
import json
from pathlib import Path

from b12x._lib.aot_target import describe_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("sm120", "sm121"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--writers-only", action="store_true",
                        help="qualify existing K2 target TP2 rank writers instead of partials/gathers")
    args = parser.parse_args()
    target = describe_target(args.arch)
    import cutlass
    import torch
    from b12x.integration.cuteafd import (
        GLM53, GLM53_FLASH, context_split as cs, kimi_dsa, kimi_mla,
        hy4_mla, mistral_large4 as ml4, exportable_compilation,
        validate_exported_header, glm_attention, glmf_split, kimi_split,
    )
    from b12x.attention._shared.kv_int_quant import mla_kv_cache_tag

    args.out.mkdir(parents=True, exist_ok=True)
    rope = ("bf16", "fp8", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8")
    nope = ("bf16", "fp8", "i8", "i4")
    cases = []
    for tag, g in (("glm", GLM53), ("glmf", GLM53_FLASH),
                   ("ml4", ml4.rope_attention()), ("ml4nope", ml4.nope_attention())):
        for fmt in rope if g.qk_rope_dim else nope:
            suffix = mla_kv_cache_tag(fmt, rope_dim=g.qk_rope_dim)
            cases.append((f"{tag}_{suffix}", lambda g=g, fmt=fmt:
                cs.compile_sparse_mla_partial_aot(g, max_rows=64, head_count=32,
                                                  num_splits=4, kv_cache=fmt)))
    for rope_dim, fmts in ((64, rope), (0, nope)):
        for fmt in fmts:
            cases.append((f"gather_r{rope_dim}_{mla_kv_cache_tag(fmt, rope_dim=rope_dim)}",
                          lambda fmt=fmt, rope_dim=rope_dim:
                          cs.compile_mla_paged_staging_gather_aot(kv_cache=fmt, rope_dim=rope_dim)))
    # Hy4 ships on SM120 only; Kimi sparse context also uses the SM120 target.
    if args.arch == "sm120":
        for fmt in rope:
            suffix = mla_kv_cache_tag(fmt)
            g = kimi_mla.KimiMlaGeometry(name="kimi_k31_mla", norm_eps=1e-5, kv_cache=fmt)
            cases.append((f"kimi_{suffix}", lambda g=g:
                kimi_dsa.compile_kimi_sparse_mla_partial_aot(g, max_rows=128,
                    head_begin=48, row_chunk_size=64)))
            for heads in (32, 64):
                g = hy4_mla.Hy4MlaGeometry(heads=heads, window_size=None,
                                         q_lora_rank=1024 if heads == 32 else 2048, kv_cache=fmt)
                cases.append((f"hy4_h{heads}_{suffix}", lambda g=g:
                    hy4_mla.compile_hy4_mla_dsa_partial_aot(g, max_rows=128,
                        head_begin=g.heads // 2, head_count=g.heads // 2)))
    if args.writers_only:
        from dataclasses import replace

        cases = []
        for fmt in rope:
            suffix = mla_kv_cache_tag(fmt)
            cases += [
                (f"glm_tp2_writer_{suffix}", lambda fmt=fmt:
                 glm_attention.compile_glm_attention_stage_aot(
                    replace(GLM53, heads=32), stage="rank_pack", max_rows=64, kv_cache=fmt)),
                (f"ml4_tp2_writer_{suffix}", lambda fmt=fmt:
                 ml4.compile_rank_pack_aot(ml4.ML4_TP2, rope=True, max_rows=64, kv_cache=fmt)),
            ]
            if args.arch == "sm120":
                g = kimi_mla.KimiMlaGeometry(heads=48, kv_cache=fmt)
                cases.append((f"kimi_tp2_writer_{suffix}", lambda g=g:
                              kimi_split.compile_kimi_mla_rank_norm_aot(g, max_rows=64)))
                for heads in (16, 32):
                    g = hy4_mla.Hy4MlaGeometry(heads=heads, window_size=None,
                        q_lora_rank=1024 if heads == 16 else 2048, kv_cache=fmt)
                    cases.append((f"hy4_h{heads}_tp2_writer_{suffix}", lambda g=g:
                                  hy4_mla.compile_hy4_mla_rank_norm_pack_aot(g)))
        for fmt in nope:
            cases += [
                (f"glmf_tp2_writer_{fmt}", lambda fmt=fmt:
                 glmf_split.compile_glmf_stage_aot(replace(GLM53_FLASH, heads=32),
                                                   stage="rank_norm", max_rows=64, kv_cache=fmt)),
                (f"ml4nope_tp2_writer_{fmt}", lambda fmt=fmt:
                 ml4.compile_rank_pack_aot(ml4.ML4_TP2, rope=False, max_rows=64, kv_cache=fmt)),
            ]
    results = []
    for name, make in cases:
        with exportable_compilation():
            p = make()
        stem = f"k4_{name}"
        p.export_to_c(str(args.out), stem, stem)
        header = validate_exported_header(p, args.out / f"{stem}.h", stem)
        results.append({"case": name, "abi": p.abi, "geometry": dict(p.geometry), **header})
        assert not torch.cuda.is_initialized()
        print(f"PASS {name}", flush=True)
    report = {"target": target.arch, "torch": torch.__version__,
              "cutlass": cutlass.__version__, "cuda_initialized": torch.cuda.is_initialized(),
              "cases": results}
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"{len(results)} offline exports and headers passed", flush=True)


if __name__ == "__main__":
    main()
