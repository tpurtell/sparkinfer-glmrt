"""Export and audit the SM120 Kimi K2 shared projections without a CUDA device."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from export_kimi_pmul_k1p5_aot import audit_object_resources


def export(output: Path):
    import torch
    from b12x._lib.aot_target import describe_target
    from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
    from b12x.integration.cuteafd.pmul_k2 import shared_k2_export_programs

    describe_target(120)
    repo = Path(__file__).resolve().parents[1]
    git = ["git", "-C", str(repo)]
    if subprocess.check_output([*git, "status", "--porcelain"]):
        raise RuntimeError("export requires an exact clean native source")
    source = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    output.mkdir(parents=True, exist_ok=True)
    programs = []
    for name, op, geometry, factory in shared_k2_export_programs():
        print(f"Exporting {name}", flush=True)
        with exportable_compilation():
            p = factory()
            p.export_to_c(str(output), name, name)
        header, obj = output / (name + ".h"), output / (name + ".o")
        signature = validate_exported_header(p, header, name)
        resources, cubin_bytes, images = audit_object_resources(obj)
        if any(r["local"] or r["stack"] for r in resources):
            raise RuntimeError(f"{name}: spilled local/stack memory {resources}")
        programs.append(dict(name=name, op=op, geometry=geometry, header=signature,
                             pointers=[dict(name=o.name,dtype=str(o.dtype).removeprefix("torch."),
                                            shape=o.shape,role=o.role,align=o.align) for o in p.operands],
                             scalars=[dict(name=s.name,type=s.ctype) for s in p.scalars],
                             entry=signature["symbol"], resources=resources, cubin_sha256s=images,
                             cubin_bytes=cubin_bytes, object_bytes=obj.stat().st_size,
                             object_sha256=hashlib.sha256(obj.read_bytes()).hexdigest(),
                             header_sha256=hashlib.sha256(header.read_bytes()).hexdigest()))
        if torch.cuda.is_initialized():
            raise RuntimeError("unexpected CUDA initialization during offline export")
    result = dict(schema_version=1, source_commit=source, arch="sm120", role="coordinator",programs=programs)
    (output / "manifest.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    export(parser.parse_args().output)
