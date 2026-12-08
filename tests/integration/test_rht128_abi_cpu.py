"""Private rotated GQA AOT contracts: cache identity, scratch and launch bounds."""
from types import SimpleNamespace

import pytest

from b12x.attention._shared.rht128 import RHT_LAYOUT_VERSION
from b12x.integration.cuteafd import gqa_bms_rht128_post as shared, qwen4_rht128 as qwen


def _capture(launch, **kw):
    return SimpleNamespace(launch=launch, **kw)


@pytest.mark.parametrize("dim", [128,256])
@pytest.mark.parametrize("fmt", ["i4mr","i8:i4mr"])
def test_shared_aot_contract(monkeypatch, dim, fmt):
    monkeypatch.setattr(shared, "compile_program", _capture)
    post=shared.compile_gqa_rht128_post_aot(heads=4,kv_heads=2,dim=dim,kv_format=fmt,max_rows=65536)
    inverse=shared.compile_gqa_rht128_inverse_aot(heads=4,dim=dim,max_rows=65536)
    assert post.geometry["base_layout"]==fmt[:-1]
    for p in (post,inverse):
        assert p.geometry["rht_layout_version"]==RHT_LAYOUT_VERSION
        assert p.key[-1]==RHT_LAYOUT_VERSION
    for rows in (0,65536):
        inverse.validate_scalars((rows,))
    for rows in (-1,65537):
        with pytest.raises(ValueError):
            inverse.validate_scalars((rows,))
    with pytest.raises(ValueError):
        shared.compile_gqa_rht128_inverse_aot(heads=65536,dim=dim,max_rows=64)
    with pytest.raises(ValueError):
        shared.compile_gqa_rht128_post_aot(heads=65536,kv_heads=2,dim=dim,kv_format=fmt,max_rows=64)


@pytest.mark.parametrize("width",[2112,2113])
def test_selected_contract(monkeypatch,width):
    monkeypatch.setattr(qwen,"compile_program",_capture)
    # Width need not match a checkpoint for this ABI-only test.
    args=dict(heads=4,kv_heads=2,dim=256,width=width,max_rows=64,kv_format="i4mr",scale=.0625)
    p=qwen.compile_rht128_selected_attention_aot(**args)
    assert set(p.scratch)=={"scratch"}
    assert p.scratch["scratch"](64)>0
    assert next(o.align for o in p.operands if o.name=="indices")== (16 if width%4==0 else 4)
    p.validate_scalars((64,1,0))
    for vals in ((-1,1,0),(65,1,0),(1,-1,0),(1,1,-1),(1,2**31,0)):
        with pytest.raises(ValueError):
            p.validate_scalars(vals)
    for scale in (0,-1,float("nan"),float("inf"),1e100,1e-100):
        with pytest.raises(ValueError):
            qwen.compile_rht128_selected_attention_aot(**dict(args,scale=scale))
    with pytest.raises(ValueError):
        qwen.compile_rht128_selected_attention_aot(**dict(args,max_rows=2**31-1))
    with pytest.raises(ValueError):
        qwen.compile_qwen4_rht128_post_aot(g=object(),max_rows=64,kv_format="i4mr")
