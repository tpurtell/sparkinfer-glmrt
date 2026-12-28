"""Compile the FITQ 2.0 slot programs of the Hy4-flash, GLM-5.3-Flash, Ling-3.3, GLM, Qwen4 MoE and NemoChonk expert shapes
offline and audit the binaries.

No GPU is needed (``CUDA_VISIBLE_DEVICES=""``, ``cuobjdump`` in PATH). The shapes are the slot exports CuteAFD's
packager makes for one or two RTX cards (SM120) and for its Spark ranks (SM121), plus GLM-5.3-Flash at width 256.
``glm`` is the expert shape of GLM-5.3 and GLM-5.4 (unclamped SwiGLU, INT8 programs only); three Sparks take width 768.

    # every class X program of one chip: registers, STACK, LOCAL, LDL / STL, code hashes
    python scripts/fitq2_slot_programs.py audit --arch sm_121a --classes X --workers 8 --out x_sm121.json

    # the same classes on two trees, then the comparison (exit 1 if a program differs)
    PYTHONPATH=<base tree> python scripts/fitq2_slot_programs.py audit --arch sm_121a --classes M --out base.json
    PYTHONPATH=<new tree>  python scripts/fitq2_slot_programs.py audit --arch sm_121a --classes M --out new.json
    python scripts/fitq2_slot_programs.py diff base.json new.json

The C6 and INT8 decode programs are listed with ``--other``. ``tests/moe/test_fitq2_slots_x_resources.py`` runs the
audit for class X, INT8 decode included.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

DECODE_CAPS = (1, 16, 80, 128)
PREFILL_CAPS = (256, 1024, 2048, 2752, 4096)
# family: (hidden, experts, top-k), RTX expert widths, Spark expert widths, Spark 16-bit prefill capacities with
# dynamic tile claims, SwiGLU clamp, whether it runs the 16-bit programs.
FAMILIES = {
    "hy4f": ((1536, 512, 16), (1536, 768), (1536, 768, 384), (), 10.0, True),
    "glmf": ((4096, 288, 8), (2048, 1024), (1024, 512, 256), (2048, 2752), 10.0, True),
    "glm": ((6144, 256, 8), (2048, 1024), (1024, 768, 512, 256), (), None, False),
    "qwen4moe": ((2048, 256, 8), (512, 256), (256, 128), (), None, True),
}
# NemoChonk Nano and Flash (ungated, clamped at 16): hidden, RTX expert widths, Spark expert widths.
NEMOCHONK = {"nemochonk_nano": (768, (4096, 2048), (2048, 1024)), "nemochonk_flash": (1536, (7168, 3584), (3584, 1792))}
SMS = {"sm_120a": 188, "sm_121a": 48}
PATHS = ("a16_decode", "a16_prefill", "a8_prefill")
_RES = re.compile(r"Function (\S+):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)")
_INS = re.compile(r"^\s+/\*[0-9a-f]{4,}\*/\s+(.*?);", re.M)


def _shapes(arch: str):
    spark = arch == "sm_121a"
    for family, ((hidden, experts, top_k), rtx, sparks, dynamic, limit, a16) in FAMILIES.items():
        for width in sparks if spark else rtx:
            yield dict(family=family, arch=arch, hidden=hidden, width=width, experts=experts, top_k=top_k,
                       swiglu_limit=limit), dynamic, a16
    # Ling-3.3 uses unclamped SiLU through layer 63, then clamps *after* SiLU.
    # TP5 (width 256) is audited on both chips ahead of placement support.
    shards = [(512, w) for w in (1280, 640, 256)]
    if spark:
        shards.append((256, 640))  # EP2 x TP2
    for experts, width in shards:
        for activation, limit in (("silu", None), ("silu_post_clamp", 10.0)):
            shape = dict(family="ling33", arch=arch, hidden=4096, width=width, experts=experts,
                         top_k=8, activation=activation, swiglu_limit=limit)
            yield shape, (2048, 2752), True
    for family, (hidden, rtx, sparks) in NEMOCHONK.items():
        for width in sparks if spark else rtx:
            yield dict(family=family, arch=arch, hidden=hidden, width=width, experts=512, top_k=10,
                       activation="clamped_relu2", swiglu_limit=16.0), (), True


def programs(arch: str) -> list[dict]:
    """Every slot program shape of ``arch``."""
    out = []
    for shape, dynamic, a16 in _shapes(arch):
        if a16:
            out += [dict(shape, path="a16_decode", cap=c) for c in DECODE_CAPS]
        for cap in PREFILL_CAPS:
            if a16:
                out.append(dict(shape, path="a16_prefill", cap=cap, dynamic=arch == "sm_120a" or cap in dynamic))
            out.append(dict(shape, path="a8_prefill", cap=cap, dynamic=True))
    return out


def other_programs(arch: str) -> list[dict]:
    """The other decode programs of the same shapes: the SM120 C6 (which has no class X) and the INT8 decode (exact and
    live rows)."""
    shapes = list(_shapes(arch))
    c6 = [dict(s, path="c6_decode", cap=c) for s, _, a16 in shapes if a16
          for c in (1, 16, 80)] if arch == "sm_120a" else []
    return c6 + [dict(s, path=path, cap=c) for s, _, _ in shapes for path in ("a8_decode", "a8_decode_live")
                 for c in (1, 16, 64)]


def name(p: dict) -> str:
    variant = f" e{p['experts']} {p['activation']}" if "activation" in p else ""
    return f"{p['arch']} {p['family']}{variant} {p['hidden']}x{p['width']} {p['path']} cap={p['cap']} class {p['cls']}"


def work(arch: str, classes, match: str = "", other: bool = False) -> list[dict]:
    """The programs of ``classes`` whose name holds the regular expression ``match``; ``other``: those of
    :func:`other_programs`."""
    source = other_programs(arch) if other else programs(arch)
    return [q for c in classes for p in source
            if re.search(match, name(q := dict(p, cls=c)))]


def compile_program(p: dict, slot_class: str, target):
    """The packager's compile call of one slot program."""
    import torch

    from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
    from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
    from b12x.moe.fused_moe._impl import _projection_mixed_tile_config

    spark, prefill, a8 = p["arch"] == "sm_121a", p["path"].endswith("prefill"), p["path"].startswith("a8")
    cap, experts, top_k = p["cap"], p["experts"], p["top_k"]
    block, sms = 64 if prefill else 8, SMS[p["arch"]]
    slots = route_pack_capacity(cap * top_k, block, experts, topk=top_k)[1]
    tile_n = 256 if p["width"] % 256 == 0 else 128
    tile = _projection_mixed_tile_config(
        None if prefill else (64, tile_n, 64, tile_n), hidden_size=p["hidden"], intermediate_size=p["width"],
        token_count=cap, direct_topk_routes=False)
    form = dict(activations="a8" if a8 else "a16", a8_decode=p["path"].startswith("a8_decode"),
                live_rows=p["path"] == "a8_decode_live")
    if prefill:
        form.update(warp_specialized=True, ws_dynamic_tiles=p["dynamic"])
        if a8:
            # The shared FC1 rotation takes the gate's input signs for both projections: gated layers only.
            form.update(a8_schedule="fused", broadcast_suh=True,
                        ws_shared_fc1_rotation=spark and p.get("activation") != "clamped_relu2")
    form.update(slot_class=slot_class)
    if not prefill and not a8:
        form.update(slot_kernel="c6" if p["path"] == "c6_decode" else "generic")
    return fs.compile_fitq2_slots(
        size_m=cap, hidden_size=p["hidden"], intermediate_size=p["width"], top_k=top_k, route_num_experts=experts,
        max_m_blocks=(slots + block - 1) // block, sms=sms, workspace_sms=sms,
        max_shared_mem=target.shared_memory_per_block_optin, force_tile_config=tile,
        trellis_codebook="fitq", tile_order="input_major", swiglu_limit=p["swiglu_limit"], activation=p.get("activation", "silu"),
        moe_block_size=block, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16" if spark else "fp32",
        route_ids_dtype=torch.int32, **form)


def _audit_cubins(dump: str) -> list[dict]:
    """Resources and code hashes of every function compiled since the last call. A process compiles each top-k sum
    helper once, so a helper is listed with the program that needed it first: which one depends on the number of
    workers and on the programs chosen (:func:`differences` compares the helpers apart from their programs)."""
    out = []
    for cubin in sorted(glob.glob(os.path.join(dump, "**", "*.cubin"), recursive=True)):
        res, sass = (subprocess.run(["cuobjdump", flag, cubin], capture_output=True, text=True, check=True).stdout
                     for flag in ("-res-usage", "-sass"))
        text = {b.split("\n", 1)[0].strip(): b for b in re.split(r"\n\s+Function : ", sass)[1:]}
        digest = hashlib.sha256(Path(cubin).read_bytes()).hexdigest()
        for fn, reg, stack, _, local in _RES.findall(res):
            code = _INS.findall(text[fn])
            assert code, f"no SASS for {fn}"
            out.append(dict(fn=fn, reg=int(reg), stack=int(stack), local=int(local), instructions=len(code),
                            ldl=len(re.findall(r"\bLDL\b", text[fn])), stl=len(re.findall(r"\bSTL\b", text[fn])),
                            traps=len(re.findall(r"\bBPT\.TRAP\b", text[fn])),
                            sass=hashlib.sha256("\n".join(code).encode()).hexdigest(), cubin=digest))
        os.unlink(cubin)
    return out


def _worker(arch: str, classes: list[str], match: str, other: bool, index: int, count: int,
            out: str) -> None:
    from b12x._lib.aot_target import describe_target

    target = describe_target(arch)
    from b12x.moe._shared.kernels.w4a16 import fitq2_slots, fitq2_slots_ws_a8_host, fitq2_slots_ws_a16_host

    records = []
    for p in work(arch, classes, match, other)[index::count]:
        for module in (fitq2_slots, fitq2_slots_ws_a8_host, fitq2_slots_ws_a16_host):
            module._CACHE.clear()
        start = time.time()
        try:
            launch = compile_program(p, p["cls"], target)
            p.update(menu=len(getattr(launch, "code_menu", ())), shared_bytes=int(launch.shared_memory_bytes),
                     functions=_audit_cubins(os.environ["CUTE_DSL_DUMP_DIR"]))
        except Exception as e:
            traceback.print_exc()
            p["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        records.append(p)
        print(name(p), p.get("error") or [(f["reg"], f["stack"], f["ldl"] + f["stl"]) for f in p["functions"]],
              f"{time.time() - start:.0f} s", flush=True)
    Path(out).write_text(json.dumps(records))


def audit(arch: str, classes, workers: int, match: str = "", other: bool = False) -> list[dict]:
    """The audited programs of ``classes`` on ``arch``, compiled in ``workers`` processes from the tree on
    ``sys.path``."""
    import b12x

    tree = str(Path(b12x.__file__).resolve().parents[1])
    with tempfile.TemporaryDirectory(prefix="fitq2_slot_programs_") as tmp:
        running = []
        for i in range(workers):
            dump = os.path.join(tmp, f"dump{i}")
            os.makedirs(dump)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTE_DSL_KEEP="cubin", CUTE_DSL_DUMP_DIR=dump,
                       B12X_COMPILE_DISK_CACHE="0", B12X_COMPILE_MEMORY_CACHE="0", PYTHONDONTWRITEBYTECODE="1",
                       OMP_NUM_THREADS="1", PYTHONPATH=tree)
            running.append(subprocess.Popen(
                [sys.executable, __file__, "worker", arch, ",".join(classes), match, str(int(other)),
                 str(i), str(workers), os.path.join(tmp, f"{i}.json")], env=env, cwd=tree))
        codes = [p.wait() for p in running]
        assert not any(codes), f"audit workers failed: {codes}"
        records = [r for i in range(workers) for r in json.loads(Path(tmp, f"{i}.json").read_text())]
    want = {name(p) for p in work(arch, classes, match, other)}
    assert {name(r) for r in records} == want and len(records) == len(want)
    return sorted(records, key=name)


def spills(records) -> list[str]:
    """What is wrong with each program: a compile error, no function, a stack, local memory or LDL / STL."""
    bad = [f"{name(r)}: {r.get('error') or 'no function'}" for r in records if not r.get("functions")]
    return bad + [f"{name(r)}: {f['fn'][-40:]} REG {f['reg']} STACK {f['stack']} LOCAL {f['local']} LDL {f['ldl']} "
                  f"STL {f['stl']}" for r in records for f in r.get("functions", ())
                  if f["stack"] or f["local"] or f["ldl"] or f["stl"]]


# The only slot programs that do not exist: the C6 decode has no class X, and no program for a layer outside its
# geometry (the ungated families: NemoChonk).
_NO_PROGRAM = "ValueError: c6 A16 decode slots: unknown class 'X'"
_NO_C6_GEOMETRY = "ValueError: the C6 slot kernel needs SM120 and C6's decode geometry (gated, <= 80 rows, block 8)"


def _no_program(r) -> bool:
    if r["path"] != "c6_decode":
        return False
    return (r["cls"] == "X" and r.get("error") == _NO_PROGRAM) or r.get("error") == _NO_C6_GEOMETRY


def refused(base, new) -> list[str]:
    """Programs that do not exist on either side, with the same message on both (``_NO_PROGRAM``,
    ``_NO_C6_GEOMETRY``). Any other error counts as a difference, even the same one on both sides, so a mistyped
    class or a broken audit never passes."""
    a, b = ({name(r): r.get("error") for r in records if _no_program(r)} for records in (base, new))
    return sorted(n for n in a.keys() & b.keys() if a[n] == b[n])


def _helper(f) -> bool:
    return "TopKSum" in f["fn"]


def differences(base, new) -> list[str]:
    """Programs of ``base`` whose functions, instructions or binaries are not exactly those of ``new``. Those both
    sides refuse (:func:`refused`) do not count. The top-k sum helpers are compared once per chip, as a set: which
    program lists a helper says nothing about the program (:func:`_audit_cubins`)."""
    def code(f):
        return re.sub(r"[0-9a-f]{16,}|\d{6,}", "#", f["fn"]), f["sass"], f["cubin"]

    def key(r):
        own = sorted(code(f) for f in r.get("functions") or () if not _helper(f))
        return own and (r["shared_bytes"], own)  # a program with no kernel of its own is never equal to another

    def helpers(records, arch):
        return {code(f) for r in records if r["arch"] == arch for f in r.get("functions") or () if _helper(f)}

    a, b = ({name(r): r for r in records} for records in (base, new))
    bad = [f"{n}: only on one side" for n in sorted(set(a) ^ set(b))]
    both = sorted((set(a) & set(b)) - set(refused(base, new)))
    bad += [f"{n}: differs" for n in both if not key(a[n]) or key(a[n]) != key(b[n])]
    for arch in sorted({r["arch"] for r in base + new}):
        ha, hb = helpers(base, arch), helpers(new, arch)
        for side, only in (("only in the base", ha - hb), ("only in the new table", hb - ha)):
            bad += [f"{arch} top-k sum helper {fn}: {side}" for fn, _, _ in sorted(only)]
    return bad


def main() -> int:
    if sys.argv[1:2] == ["worker"]:
        arch, classes, match, other, index, count, out = sys.argv[2:]
        _worker(arch, classes.split(","), match, bool(int(other)), int(index), int(count), out)
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--arch", required=True, choices=sorted(SMS))
    a.add_argument("--classes", required=True, help="comma-separated slot classes")
    a.add_argument("--match", default="", help="only programs whose name holds this regular expression")
    a.add_argument("--other", action="store_true", help="the C6 and INT8 decode programs instead")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--out", required=True)
    d = sub.add_parser("diff")
    d.add_argument("base")
    d.add_argument("new")
    args = parser.parse_args()
    if args.command == "audit":
        records = audit(args.arch, args.classes.split(","), args.workers, args.match, args.other)
        Path(args.out).write_text(json.dumps(records, indent=1))
        bad = spills(records)
        print(f"{len(records)} programs, {len(bad)} with a stack, local memory or LDL / STL", *bad, sep="\n")
        return int(any("error" in r for r in records))
    base, new = (json.loads(Path(p).read_text()) for p in (args.base, args.new))
    bad = differences(base, new)
    none = refused(base, new)
    print(f"{len(base) - len(none)} programs, {len(bad)} different, {len(none)} refused by both", *bad, sep="\n")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
