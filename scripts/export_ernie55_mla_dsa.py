"""Offline standalone ERNIE target component receipt (no shared exporter edits)."""
import argparse
import hashlib
import json
import os
import importlib.metadata
import struct
from pathlib import Path

def cuda_elf_flags(blob):
    """Find embedded little-endian ELF64 CUDA device objects in the host ELF."""
    flags = []
    offset = 0
    while (offset := blob.find(b"\x7fELF", offset)) != -1:
        if (blob[offset+4:offset+7] == b"\x02\x01\x01"
                and len(blob)-offset >= 64
                and struct.unpack_from("<H", blob, offset+18)[0] == 190):
            flags.append(struct.unpack_from("<I", blob, offset+48)[0])
        offset += 4
    return flags


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=(120,121), type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--context", type=int, default=4096)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--context-only", action="store_true", help="export only TP2 Context programs")
    group.add_argument("--selector-only", action="store_true", help="export only the ERNIE selector")
    a = p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("CUDA_VISIBLE_DEVICES must be empty")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from b12x._lib.aot_target import describe_target
    from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
    from b12x.integration.cuteafd import ernie55_mla_dsa as m
    describe_target(a.arch)
    a.output.mkdir(parents=True, exist_ok=True)
    factories = [
        (m.compile_ernie55_mla_rank_pack_aot, {"kind": k, "kv_a_stride": stride})
        for stride in (576,640) for k in m.MLA_KV_CACHES
    ] + [
        (m.compile_ernie55_mla_phase_aot, {}),
        (m.compile_ernie55_mla_q_absorb_aot, {}),
        (m.compile_ernie55_index_project_aot, {}),
        (m.compile_ernie55_index_post_aot, {}),
        (m.compile_ernie55_index_select_aot, {"max_rows": a.rows,"max_context": a.context}),
        *((m.compile_ernie55_mla_attention_aot, {"kind": k}) for k in m.MLA_KV_CACHES),
        (m.compile_ernie55_mla_uv_aot, {}),
        (m.compile_ernie55_hca_query_aot, {"heads":64}),
        (m.compile_ernie55_hca_query_aot, {"heads":32}),
    ]
    if a.selector_only:
        factories = [(m.compile_ernie55_index_select_aot, {"max_rows": a.rows, "max_context": a.context})]
    if a.context_only:
        from b12x.integration.cuteafd import ernie55_context as ctx
        factories = [(factory, {}) for factory in (
            ctx.compile_ernie55_context_score_aot, ctx.compile_ernie55_context_fold_aot,
            ctx.compile_ernie55_context_dense_partition_aot, ctx.compile_ernie55_context_partition_aot,
            ctx.compile_ernie55_context_scatter_aot,
            ctx.compile_ernie55_context_gather_aot, ctx.compile_ernie55_context_combine_aot,
        )] + [(ctx.compile_ernie55_context_partial_aot, {"kind": k}) for k in m.MLA_KV_CACHES]
    receipt = {"arch":a.arch,"rows":a.rows,"context":a.context,
        "source_sha256":hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),
        "cutlass_version":importlib.metadata.version("nvidia-cutlass-dsl"),
        "torch_version":torch.__version__,"programs":[]}
    if a.context_only:
        from b12x.integration.cuteafd import _ernie55_attn_common, context_split
        receipt["source_hashes"] = {
            mod.__name__: hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
            for mod in (ctx, m, _ernie55_attn_common, context_split)
        }
    for factory, kw in factories:
        print(factory.__name__, kw, flush=True)
        with exportable_compilation():
            program = factory(**kw)
            name = program.name
            program.export_to_c(str(a.output),name,name)
        checked = validate_exported_header(program,a.output/f"{name}.h",name)
        blob = (a.output/f"{name}.o").read_bytes()
        flags = cuda_elf_flags(blob)
        if not flags or any((f >> 8) & 0xff != a.arch for f in flags):
            raise RuntimeError(f"{name}: unexpected embedded CUDA ELF flags {flags}")
        receipt["programs"].append({"name":name,"abi":program.abi,"geometry":program.geometry,
            "scratch_bytes_at_capacity":program.scratch_bytes(a.rows),**checked,
            "cuda_elf_flags": [hex(f) for f in flags],
            "object_sha256":hashlib.sha256(blob).hexdigest()})
        (a.output/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    assert not torch.cuda.is_initialized()
if __name__ == "__main__":
    main()
