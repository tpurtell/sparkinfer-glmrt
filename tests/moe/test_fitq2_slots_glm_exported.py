"""``test_fitq2_slots_glm.py`` runs the programs the exporter builds: every slot program of the GLM expert shape in
``scripts/fitq2_slot_programs.py`` (the options of CuteAFD's packager) is requested there with the same options, at the
model's 256 experts, and nothing else is. No GPU is needed.

Most of the GLM tests use layers of 16 experts. The expert count is a runtime argument of the kernels."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CLASSES = {"H": "about-4-bits", "M": "fq3"}


class _Requested(Exception):
    pass


def _requests(arch):
    """``(the exporter's, the tests')`` ``{(class, width, path, rows): options of the compile call}``."""
    from b12x._lib.aot_target import describe_target
    target = describe_target(arch)
    sys.path.insert(0, str(ROOT / "scripts"))
    import fitq2_slot_programs as fsp

    from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
    from tests.moe import test_fitq2_slots_glm as glm

    signature = inspect.signature(fs.compile_fitq2_slots)
    seen = []

    def compile_fitq2_slots(**options):
        bound = signature.bind(**options)
        bound.apply_defaults()
        flat = dict(bound.arguments)
        flat.update(flat.pop("options"))
        flat["workspace_sms"] = flat["workspace_sms"] or flat["sms"]  # None means that
        assert flat.pop("direct_topk_routes", False) is False
        seen.append({k: str(v) for k, v in flat.items()})
        raise _Requested

    fs.compile_fitq2_slots = glm.a8t.compile_fitq2_slots = compile_fitq2_slots

    def request(call, *args, **kwargs):
        with pytest.raises(_Requested):
            call(*args, **kwargs)
        return seen.pop()

    exported, tested = {}, {}
    for cls, layer in CLASSES.items():
        for p in fsp.programs(arch) + fsp.other_programs(arch):
            if p["family"] == "glm":
                exported[f"{cls} {p['width']} {p['path']} {p['cap']}"] = request(fsp.compile_program, p, cls, target)
        glm._patch(setattr, layer)
        for shape, (hidden, width, _, top_k) in list(glm.SHAPES.items()):
            glm.SHAPES[shape] = (hidden, width, 256, top_k)
            for cap in glm.CAPS:
                for live in (False, True):
                    tested[f"{cls} {width} a8_decode{'_live' * live} {cap}"] = request(glm._decode, shape, cap, live, name=layer)
            for cap in glm.slots.PREFILL_CAPS:
                tested[f"{cls} {width} a8_prefill {cap}"] = request(glm.slots._launch, shape, "a8_prefill", cap)
    return exported, tested


@pytest.mark.parametrize("arch,programs", (("sm_120a", 44), ("sm_121a", 88)))
def test_the_tests_request_the_exported_programs(arch, programs):
    done = subprocess.run([sys.executable, "-m", __name__, arch], capture_output=True, text=True, timeout=600, cwd=ROOT,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert done.returncode == 0, done.stderr[-3000:]
    exported, tested = json.loads(done.stdout.splitlines()[-1])
    assert exported.keys() == tested.keys() and len(exported) == programs
    wrong = {name: {k: (options.get(k), tested[name].get(k)) for k in options.keys() | tested[name].keys()
                    if options.get(k) != tested[name].get(k)} for name, options in exported.items()}
    assert not any(wrong.values()), {name: keys for name, keys in wrong.items() if keys}


if __name__ == "__main__":
    print(json.dumps(_requests(sys.argv[1])))
