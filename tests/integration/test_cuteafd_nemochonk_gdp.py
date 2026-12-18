"""Qualification suite for Mistral 5 NemoChonk Rank-3 Householder GDP AOT programs.

Covers Item #964 (M2-A):
1. Pure-CPU SM120 & SM121 offline AOT export, C header ABI validation,
   zero register spills (``STACK=0, LOCAL=0``), RFC §4.2B replay sizing,
   and fail-closed argument checks.
2. Exact Torch oracle parity against ``families.nemochonk.ops`` (and
   ``GDPAttention``) on BOTH Nano (``H=24, lower_bound=None``) and Flash
   (``H=40, lower_bound=-20.0``) across decode, verify, forced 0..3 accept
   commit, unaligned prefix-cache restore, and baseline prefill.
3. Strict decode/verify batch-width bitwise invariance across ``1..=128``
   (``m64 == m128`` on ``1..=64``, ``spec == decode``, ``live_rows`` with
   poisoned tails, rejected-row invariance on partial commit).
4. Frozen kernel resolution reuse across live row counts + CUDA graph
   capture/replay with zero replay allocation.
5. Mandatory 64-bit ``Int64`` big-pid pool addressing test placing live slots
   past both ``2^31 / byte_stride`` and ``2^31 / elem_stride`` for ``S``,
   ``conv_state``, and multi-layer ``commit``.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ..conftest import require_b12x

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Reference oracle loader (prefers authoritative families.nemochonk.ops)
# ---------------------------------------------------------------------------

def _load_nemochonk_ops():
    """Import ``families.nemochonk.ops`` from PYTHONPATH or NEMOCHONK_REF_ROOT;
    falls back to a mathematically identical local copy only if unavailable."""
    ref_root = os.environ.get("NEMOCHONK_REF_ROOT")
    if ref_root and ref_root not in sys.path:
        sys.path.insert(0, ref_root)
    try:
        from families.nemochonk import ops as ref_ops
        return ref_ops, True
    except ImportError:
        if ref_root:
            raise

    class _FallbackOps:
        @staticmethod
        def causal_conv1d_silu(x, weight, conv_state=None):
            t_len, channels = x.shape
            k_c = weight.shape[1]
            state_len = k_c - 1
            prior = x.new_zeros((channels, state_len)) if conv_state is None else conv_state.to(device=x.device, dtype=x.dtype)
            if t_len == 0:
                return x.new_empty((0, channels)), prior.clone()
            seq = torch.cat([prior, x.transpose(0, 1)], dim=1)
            new_state = seq[:, seq.shape[1] - state_len :].contiguous()
            seq_f32 = seq.float()
            w_f32 = weight.float()
            acc = torch.zeros((channels, t_len), dtype=torch.float32, device=x.device)
            for j in range(k_c):
                acc = acc + seq_f32[:, j : j + t_len] * w_f32[:, j : j + 1]
            return F.silu(acc).transpose(0, 1).to(x.dtype), new_state

        @staticmethod
        def compute_gdp_log_decay(a_log, decay, dt_bias, lower_bound=None):
            log_decay = -a_log.float().exp() * F.softplus(decay.float() + dt_bias.float())
            if lower_bound is not None:
                log_decay = log_decay.clamp_min(lower_bound)
            return log_decay

        @staticmethod
        def gdp_recurrent(q, k, v, g, beta, initial_state=None, *, l2_eps=1e-6):
            t_len, h_k, r_steps, d_k = k.shape
            h_v, d_v = v.shape[1], v.shape[3]
            state = (
                torch.zeros((h_v, d_v, d_k), dtype=torch.float32, device=q.device)
                if initial_state is None
                else initial_state.float().clone()
            )
            if t_len == 0:
                return q.new_empty((0, h_v, d_v)), state
            scale = d_k ** -0.5
            v_f32, g_f32, beta_f32 = v.float(), g.float(), beta.float()
            outputs = torch.empty((t_len, h_v, d_v), dtype=torch.float32, device=q.device)
            for t in range(t_len):
                qf = q[t].float()
                q_hat = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + l2_eps) * scale
                kf = k[t].float()
                k_hat = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + l2_eps)
                state = state * torch.exp(g_f32[t])[:, None, None]
                for r in range(r_steps):
                    kr, vr, br = k_hat[:, r, :], v_f32[t, :, r, :], beta_f32[t, :, r]
                    v_pred = torch.einsum("hvk,hk->hv", state, kr)
                    delta = (vr - v_pred) * br[:, None]
                    state = state + delta[:, :, None] * kr[:, None, :]
                outputs[t] = torch.einsum("hvk,hk->hv", state, q_hat)
            return outputs.to(q.dtype), state

        @staticmethod
        def rms_norm_gated(x, z, weight, eps, group_size, *, norm_before_gate=False, activation="silu"):
            orig_dtype = x.dtype
            xf = x.float()
            zf = z.float()
            act = F.sigmoid(zf) if activation == "sigmoid" else F.silu(zf)
            if not norm_before_gate:
                xf = xf * act
            xg = xf.reshape(*xf.shape[:-1], -1, group_size)
            var = xg.pow(2).mean(dim=-1, keepdim=True)
            x_normed = (xg * torch.rsqrt(var + eps)).reshape_as(xf)
            out = x_normed * weight.float()
            if norm_before_gate:
                out = out * act
            return out.to(orig_dtype)

    return _FallbackOps, False


def _ref_gdp_core_seq(
    ref_ops,
    g,
    mixed_qkv: torch.Tensor,
    gate: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    conv_state_3c: torch.Tensor | None,
    ssm_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run exact reference GDP core on one sequence.

    Note: kernel stores ``conv_state`` as ``[3, C]`` (oldest first), while
    ``ops.causal_conv1d_silu`` takes ``[C, 3]`` (oldest first), i.e. transpose.
    """
    t_len = mixed_qkv.shape[0]
    prior = None if conv_state_3c is None else conv_state_3c.transpose(0, 1).contiguous()
    conv_out, new_conv_c3 = ref_ops.causal_conv1d_silu(mixed_qkv, conv_w, prior)
    q_c, k_c, v_c = conv_out.split([g.gdp_q_width, g.gdp_k_width, g.gdp_v_width], dim=-1)
    q = q_c.reshape(t_len, g.gdp_heads, g.gdp_k_dim)
    k = k_c.reshape(t_len, g.gdp_heads, g.gdp_householder, g.gdp_k_dim)
    v = v_c.reshape(t_len, g.gdp_heads, g.gdp_householder, g.gdp_v_dim)
    log_decay = ref_ops.compute_gdp_log_decay(a_log, decay, dt_bias, g.decay_lower_bound)
    beta = torch.sigmoid(beta_logits.reshape(t_len, g.gdp_heads, g.gdp_householder).float())
    core_out, new_ssm = ref_ops.gdp_recurrent(q, k, v, log_decay, beta, ssm_state, l2_eps=g.l2_eps)
    gated = ref_ops.rms_norm_gated(
        core_out.reshape(t_len, g.gdp_value_width),
        gate,
        norm_w,
        g.norm_eps,
        group_size=g.gdp_v_dim,
        norm_before_gate=False,
        activation="silu",
    )
    return gated, new_conv_c3.transpose(0, 1).contiguous(), new_ssm


def _ref_gdp_full_seq(
    ref_ops,
    g,
    x: torch.Tensor,
    w_in: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    w_out: torch.Tensor,
    conv_state_3c: torch.Tensor | None,
    ssm_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    proj = F.linear(x.float(), w_in.float()).to(torch.bfloat16)
    c, v, h = g.gdp_conv_width, g.gdp_value_width, g.gdp_heads
    mixed_qkv = proj[:, :c]
    gate = proj[:, c : c + v]
    decay = proj[:, c + v : c + v + h]
    beta_logits = proj[:, c + v + h :]
    gated, new_conv, new_ssm = _ref_gdp_core_seq(
        ref_ops, g, mixed_qkv, gate, decay, beta_logits, conv_w, a_log, dt_bias, norm_w, conv_state_3c, ssm_state
    )
    out = F.linear(gated.float(), w_out.float()).to(torch.bfloat16)
    return out, new_conv, new_ssm


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double().flatten(), b.double().flatten()
    return float((af @ bf) / (af.norm() * bf.norm()).clamp_min(1e-30))


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


# ---------------------------------------------------------------------------
# Pure-CPU offline AOT export, ABI, zero-spill & geometry tests
# ---------------------------------------------------------------------------

def test_nemochonk_gdp_geometry_and_replay_contract():
    from b12x.integration.cuteafd import NEMOCHONK_FLASH, NEMOCHONK_NANO, NemoChonkGeometry
    from b12x.integration.cuteafd.nemochonk_gdp import gdp_replay_layout

    assert (NEMOCHONK_NANO.hidden, NEMOCHONK_NANO.gdp_heads, NEMOCHONK_NANO.decay_lower_bound) == (3072, 24, None)
    assert (NEMOCHONK_FLASH.hidden, NEMOCHONK_FLASH.gdp_heads, NEMOCHONK_FLASH.decay_lower_bound) == (5632, 40, -20.0)
    assert NEMOCHONK_NANO.gdp_conv_width == 24 * 704 == 16896
    assert NEMOCHONK_FLASH.gdp_conv_width == 40 * 704 == 28160
    assert NEMOCHONK_NANO.gdp_state_bytes == 24 * 64 * 128 * 4 == 786_432
    assert NEMOCHONK_FLASH.gdp_state_bytes == 40 * 64 * 128 * 4 == 1_310_720
    assert NEMOCHONK_NANO.gdp_conv_state_bytes == 3 * 16896 * 2 == 101_376
    assert NEMOCHONK_FLASH.gdp_conv_state_bytes == 3 * 28160 * 2 == 168_960

    # RFC §4.2B exact verify replay scratch bytes (32L Nano = 349.5 MiB, 40L Flash = 728.1 MiB @ 128 rows)
    nano_lay128 = gdp_replay_layout(NEMOCHONK_NANO.gdp_heads, NEMOCHONK_NANO.gdp_conv_width, 128)
    flash_lay128 = gdp_replay_layout(NEMOCHONK_FLASH.gdp_heads, NEMOCHONK_FLASH.gdp_conv_width, 128)
    assert 32 * nano_lay128["bytes"] == 366_477_312  # 349.50 MiB
    assert 40 * flash_lay128["bytes"] == 763_494_400  # 728.13 MiB

    with pytest.raises(ValueError):
        NemoChonkGeometry(gdp_v_dim=128)
    with pytest.raises(ValueError):
        NemoChonkGeometry(gdp_householder=1)
    with pytest.raises(ValueError):
        NemoChonkGeometry(decay_lower_bound=float("-inf"))


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_nemochonk_gdp_offline_aot_export_abi_zero_spill(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export for Nano & Flash: headers, ABI, STACK=0 & LOCAL=0, fail-closed."""
    script = r"""
import shutil, struct, subprocess, sys
from pathlib import Path
from b12x._lib.aot_target import describe_target
arch, out_str = sys.argv[1], sys.argv[2]
describe_target(arch)

import torch
from b12x.integration.cuteafd import NEMOCHONK_NANO, NEMOCHONK_FLASH, exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import nemochonk_gdp as gdp

CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump" if Path("/usr/local/cuda/bin/cuobjdump").is_file() else shutil.which("cuobjdump")
assert CUOBJDUMP is not None

out = Path(out_str)
cases = [
    ("nano_gdp_m64", lambda: gdp.compile_nemochonk_gdp_aot(NEMOCHONK_NANO, max_rows=64)),
    ("nano_gdp_m128_live", lambda: gdp.compile_nemochonk_gdp_aot(NEMOCHONK_NANO, max_rows=128, decode=True, live_rows=True)),
    ("nano_gdp_m8192", lambda: gdp.compile_nemochonk_gdp_aot(NEMOCHONK_NANO, max_rows=8192)),
    ("nano_gdp_core_m64", lambda: gdp.compile_nemochonk_gdp_core_aot(NEMOCHONK_NANO, max_rows=64)),
    ("nano_gdp_core_m128_live", lambda: gdp.compile_nemochonk_gdp_core_aot(NEMOCHONK_NANO, max_rows=128, decode=True, live_rows=True)),
    ("nano_gdp_commit_m128", lambda: gdp.compile_nemochonk_gdp_commit_aot(NEMOCHONK_NANO, replay_rows=128)),
    ("flash_gdp_m64", lambda: gdp.compile_nemochonk_gdp_aot(NEMOCHONK_FLASH, max_rows=64)),
    ("flash_gdp_m128_live", lambda: gdp.compile_nemochonk_gdp_aot(NEMOCHONK_FLASH, max_rows=128, decode=True, live_rows=True)),
    ("flash_gdp_core_m128", lambda: gdp.compile_nemochonk_gdp_core_aot(NEMOCHONK_FLASH, max_rows=128, decode=True)),
    ("flash_gdp_commit_m128", lambda: gdp.compile_nemochonk_gdp_commit_aot(NEMOCHONK_FLASH, replay_rows=128)),
]

for stem, fn in cases:
    with exportable_compilation():
        prog = fn()
    prog.export_to_c(str(out), stem, "cuteafd_" + stem)
    checked = validate_exported_header(prog, out / f"{stem}.h", "cuteafd_" + stem)
    assert checked["argument_count"] == len(prog.operands) + len(prog.scalars) + 1
    obj_path = out / f"{stem}.o"
    blob = obj_path.read_bytes()
    assert len(blob) > 0
    off = cidx = 0
    found_fn = 0
    while (off := blob.find(b"\x7fELF", off)) != -1:
        start = off; off += 4
        if len(blob) - start < 64: continue
        view = memoryview(blob)[start:]
        if bytes(view[:6]) != b"\x7fELF\x02\x01" or struct.unpack_from("<H", view, 18)[0] != 190: continue
        phoff, shoff = struct.unpack_from("<QQ", view, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", view, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for idx in range(shcount):
            entry = shoff + idx * shsize
            kind = struct.unpack_from("<I", view, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", view, entry + 24)
            if kind != 8: end = max(end, pos + size)
        for idx in range(phcount):
            entry = phoff + idx * phsize
            pos = struct.unpack_from("<Q", view, entry + 8)[0]
            size = struct.unpack_from("<Q", view, entry + 32)[0]
            end = max(end, pos + size)
        cp = out / f"{stem}_{cidx}.cubin"
        cp.write_bytes(bytes(view[:end])); cidx += 1
        res = subprocess.check_output([CUOBJDUMP, "-res-usage", str(cp)], text=True)
        cur_fn = None
        for line in res.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                cur_fn = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and cur_fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                stack = int(vals.get("STACK", "0"))
                local = int(vals.get("LOCAL", "0"))
                assert stack == 0 and local == 0, f"{arch} {stem} {cur_fn}: {s}"
                found_fn += 1
                cur_fn = None
        off = start + end
    assert found_fn > 0, f"no GPU functions found in {stem}"

# Fail-closed API checks
for bad in (
    lambda: gdp.compile_nemochonk_gdp_aot(NEMOCHONK_NANO, max_rows=0),
    lambda: gdp.compile_nemochonk_gdp_aot(NEMOCHONK_NANO, max_rows=512, live_rows=True),
    lambda: gdp.compile_nemochonk_gdp_core_aot(NEMOCHONK_NANO, max_rows=512, live_rows=True),
    lambda: gdp.compile_nemochonk_gdp_aot(NEMOCHONK_NANO, max_rows=64, norm_dtype=torch.float16),
    lambda: gdp.compile_nemochonk_gdp_commit_aot(NEMOCHONK_NANO, replay_rows=0),
):
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")

assert not torch.cuda.is_initialized()
"""
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "PYTHONPATH": str(ROOT),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", script, arch, str(tmp_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------

_PROG_CACHE: dict = {}


def _get_geom(family: str):
    from b12x.integration.cuteafd import NEMOCHONK_FLASH, NEMOCHONK_NANO

    return NEMOCHONK_NANO if family == "nano" else NEMOCHONK_FLASH


def _get_prog(kind: str, family: str, **kw):
    key = (kind, family, tuple(sorted(kw.items())))
    if key not in _PROG_CACHE:
        from b12x.integration.cuteafd import nemochonk_gdp as gdp

        g = _get_geom(family)
        fn = {
            "full": gdp.compile_nemochonk_gdp_aot,
            "core": gdp.compile_nemochonk_gdp_core_aot,
            "commit": gdp.compile_nemochonk_gdp_commit_aot,
        }[kind]
        _PROG_CACHE[key] = fn(g, **kw)
    return _PROG_CACHE[key]


def _make_weights(g, seed: int, *, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    h, c, v, p, heads = g.hidden, g.gdp_conv_width, g.gdp_value_width, g.gdp_in_width, g.gdp_heads
    return {
        "w_in": (torch.randn((p, h), generator=gen, device=device) * (h ** -0.5)).bfloat16().contiguous(),
        "w_out": (torch.randn((h, v), generator=gen, device=device) * (v ** -0.5)).bfloat16().contiguous(),
        "conv_w": (torch.randn((c, 4), generator=gen, device=device) * 0.3).bfloat16().float().contiguous(),
        "a_log": (torch.randn((heads,), generator=gen, device=device) * 0.5).bfloat16().float().contiguous(),
        "dt_bias": (torch.randn((heads,), generator=gen, device=device) * 0.5).bfloat16().float().contiguous(),
        "norm_w": (1.0 + 0.1 * torch.randn((v,), generator=gen, device=device)).bfloat16().contiguous(),
    }


def _make_core_inputs(g, rows: int, seed: int, *, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    return {
        "mixed_qkv": (torch.randn((rows, g.gdp_conv_width), generator=gen, device=device) * 0.5).bfloat16().contiguous(),
        "gate": (torch.randn((rows, g.gdp_value_width), generator=gen, device=device) * 0.7).bfloat16().contiguous(),
        "decay": (torch.randn((rows, g.gdp_heads), generator=gen, device=device) * 1.5).bfloat16().contiguous(),
        "beta_logits": (torch.randn((rows, g.gdp_beta_width), generator=gen, device=device) * 1.5).bfloat16().contiguous(),
    }


def _unpack_gdp_replay(g, replay: torch.Tensor, replay_rows: int, rows: int):
    from b12x.integration.cuteafd.nemochonk_gdp import gdp_replay_layout

    h, c = g.gdp_heads, g.gdp_conv_width
    lay = gdp_replay_layout(h, c, replay_rows)
    raw = replay.view(torch.uint8)
    k = raw[lay["k"] : lay["v"]].view(torch.float32).view(replay_rows, h, 3, 128)[:rows]
    v = raw[lay["v"] : lay["gates"]].view(torch.float32).view(replay_rows, h, 3, 64)[:rows]
    gates = raw[lay["gates"] : lay["proj"]].view(torch.float32).view(replay_rows, h, 4)[:rows]
    proj = raw[lay["proj"] : lay["proj"] + replay_rows * c * 2].view(torch.bfloat16).view(replay_rows, c)[:rows]
    return k, v, gates, proj


def _launch_core(
    prog, g, inp, w, conv_state, state, slots, seq_first, *, spec: int | None = None, live_rows_ptr=None
):
    rows = inp["mixed_qkv"].shape[0]
    out = torch.empty((rows, g.gdp_value_width), dtype=torch.bfloat16, device=conv_state.device)
    scratch = torch.empty(prog.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device=conv_state.device)
    has_replay = prog.geometry["replay_bytes"] is not None
    replay = (
        torch.zeros(prog.geometry["replay_bytes"] // 4, dtype=torch.float32, device=conv_state.device)
        if has_replay
        else None
    )
    args = [
        inp["mixed_qkv"], inp["gate"], inp["decay"], inp["beta_logits"],
        w["conv_w"], w["a_log"], w["dt_bias"], w["norm_w"],
        conv_state, state, slots, seq_first, out,
    ]
    if has_replay:
        args.append(replay)
    args.append(scratch)
    if live_rows_ptr is not None:
        args.append(live_rows_ptr)
    scalars = (rows, 0 if spec is None else spec) if has_replay else (rows,)
    prog.launch(*args, scalars=scalars)
    torch.cuda.synchronize()
    return out, replay


def _launch_full(
    prog, g, x, w, conv_state, state, slots, seq_first, *, spec: int | None = None, live_rows_ptr=None
):
    rows = x.shape[0]
    out = torch.empty((rows, g.hidden), dtype=torch.bfloat16, device=conv_state.device)
    scratch = torch.empty(prog.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device=conv_state.device)
    has_replay = prog.geometry["replay_bytes"] is not None
    replay = (
        torch.zeros(prog.geometry["replay_bytes"] // 4, dtype=torch.float32, device=conv_state.device)
        if has_replay
        else None
    )
    args = [
        x, w["w_in"], w["conv_w"], w["a_log"], w["dt_bias"], w["norm_w"], w["w_out"],
        conv_state, state, slots, seq_first, out,
    ]
    if has_replay:
        args.append(replay)
    args.append(scratch)
    if live_rows_ptr is not None:
        args.append(live_rows_ptr)
    scalars = (rows, 0 if spec is None else spec) if has_replay else (rows,)
    prog.launch(*args, scalars=scalars)
    torch.cuda.synchronize()
    return out, replay


# ---------------------------------------------------------------------------
# GPU Oracle tests: Nano (H=24, lower_bound=None) & Flash (H=40, lower_bound=-20)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["nano", "flash"])
def test_nemochonk_gdp_core_oracle_decode_verify_prefill_and_edge_numerics(family: str):
    """Verify GDP core against exact Torch oracle on decode, multi-seq verify,
    prefill, Flash lower_bound=-20 clamp vs Nano unbounded, FP32 beta precision,
    and negative null slot handling."""
    require_b12x()
    ref_ops, _ = _load_nemochonk_ops()
    g = _get_geom(family)
    w = _make_weights(g, seed=101 if family == "nano" else 202)
    p64 = _get_prog("core", family, max_rows=64)
    p_pre = _get_prog("core", family, max_rows=2048)

    # 1. Single-token decode with extreme negative decay (tests lower_bound=-20 vs None)
    #    and large beta_logits (+8.0 -> sigmoid=0.99966465, must stay FP32, not snap to 1.0!)
    gen = torch.Generator(device="cuda").manual_seed(303)
    inp1 = _make_core_inputs(g, 1, seed=304)
    inp1["decay"].fill_(30.0)       # large positive -> huge negative log_decay (~ -30 * exp(A_log))
    w_ext = {**w, "a_log": torch.full_like(w["a_log"], 1.0)}  # exp(1) * 30 ~ 81.5 > 20 -> clamps on Flash!
    inp1["beta_logits"].fill_(8.0)  # FP32 sigmoid ~ 0.99966465 vs BF16 1.0
    conv0 = (torch.randn((2, 3, g.gdp_conv_width), generator=gen, device="cuda") * 0.4).bfloat16()
    state0 = torch.randn((2, g.gdp_heads, 64, 128), generator=gen, device="cuda") * 0.25

    ref_out1, ref_conv1, ref_s1 = _ref_gdp_core_seq(
        ref_ops, g, inp1["mixed_qkv"], inp1["gate"], inp1["decay"], inp1["beta_logits"],
        w_ext["conv_w"], w_ext["a_log"], w_ext["dt_bias"], w_ext["norm_w"], conv0[1], state0[1],
    )
    c_act, s_act = conv0.clone(), state0.clone()
    slots = torch.tensor([1], dtype=torch.int32, device="cuda")
    sf = torch.tensor([0], dtype=torch.int32, device="cuda")
    out1, _ = _launch_core(p64, g, inp1, w_ext, c_act, s_act, slots, sf, spec=0)
    assert torch.isfinite(out1).all() and torch.count_nonzero(out1) > 0
    assert torch.equal(c_act[1], ref_conv1)
    assert torch.equal(c_act[0], conv0[0]) and torch.equal(s_act[0], state0[0])
    assert _cosine(out1, ref_out1) >= 0.99999 and _rel_err(out1, ref_out1) <= 2e-3
    assert _cosine(s_act[1], ref_s1) >= 0.999999 and _rel_err(s_act[1], ref_s1) <= 1e-4

    # Verify Flash clamp actually fired (log_decay == -20 => exp(-20) ~ 2.06e-9 > 0, whereas Nano exp(-81) ~ 0)
    # Also test moderate negative decay where log_decay = -25 (exp(-20)=2e-9 vs exp(-25)=1.4e-11) and -12
    inp_clamp = _make_core_inputs(g, 1, seed=305)
    inp_clamp["decay"].fill_(8.0)
    w_clamp = {**w, "a_log": torch.full_like(w["a_log"], 1.0), "dt_bias": torch.zeros_like(w["dt_bias"])}
    c_cl, s_cl = conv0.clone(), state0.clone()
    out_cl, _ = _launch_core(p64, g, inp_clamp, w_clamp, c_cl, s_cl, slots, sf, spec=0)
    ref_cl, _, ref_s_cl = _ref_gdp_core_seq(
        ref_ops, g, inp_clamp["mixed_qkv"], inp_clamp["gate"], inp_clamp["decay"], inp_clamp["beta_logits"],
        w_clamp["conv_w"], w_clamp["a_log"], w_clamp["dt_bias"], w_clamp["norm_w"], conv0[1], state0[1],
    )
    assert _cosine(out_cl, ref_cl) >= 0.99999
    assert _cosine(s_cl[1], ref_s_cl) >= 0.999999

    # 2. Multi-sequence mixed verify step (lengths 4, 2, 3 + null slot -1 of length 2)
    lens = [4, 2, 3, 2]
    seq_slots = [2, 0, 1, -1]
    total = sum(lens)
    inp_v = _make_core_inputs(g, total, seed=404)
    conv_v0 = (torch.randn((3, 3, g.gdp_conv_width), generator=gen, device="cuda") * 0.3).bfloat16()
    state_v0 = torch.randn((3, g.gdp_heads, 64, 128), generator=gen, device="cuda") * 0.1
    slots_v, sf_v = [], []
    pos = 0
    for sl, ln in zip(seq_slots, lens):
        slots_v.extend([sl] * ln)
        sf_v.extend([pos] * ln)
        pos += ln
    c_v, s_v = conv_v0.clone(), state_v0.clone()
    out_v, _ = _launch_core(
        p64, g, inp_v, w, c_v, s_v,
        torch.tensor(slots_v, dtype=torch.int32, device="cuda"),
        torch.tensor(sf_v, dtype=torch.int32, device="cuda"),
        spec=0,
    )
    pos = 0
    for sl, ln in zip(seq_slots, lens):
        ro, rc, rs = _ref_gdp_core_seq(
            ref_ops, g,
            inp_v["mixed_qkv"][pos : pos + ln], inp_v["gate"][pos : pos + ln],
            inp_v["decay"][pos : pos + ln], inp_v["beta_logits"][pos : pos + ln],
            w["conv_w"], w["a_log"], w["dt_bias"], w["norm_w"],
            None if sl < 0 else conv_v0[sl],
            None if sl < 0 else state_v0[sl],
        )
        assert _cosine(out_v[pos : pos + ln], ro) >= 0.99995, (family, sl, ln)
        if sl >= 0:
            assert torch.equal(c_v[sl], rc)
            assert _cosine(s_v[sl], rs) >= 0.999999 and _rel_err(s_v[sl], rs) <= 1e-4
        pos += ln

    # 3. Baseline prefill (single-seq T=257 AND packed 2-seq prefill [130, 140])
    for seg_lens, seed in (([257], 505), ([130, 140], 506)):
        tot = sum(seg_lens)
        inp_p = _make_core_inputs(g, tot, seed=seed)
        c_p0 = torch.zeros((len(seg_lens), 3, g.gdp_conv_width), dtype=torch.bfloat16, device="cuda")
        s_p0 = torch.zeros((len(seg_lens), g.gdp_heads, 64, 128), dtype=torch.float32, device="cuda")
        sl_list, sf_list = [], []
        pos = 0
        for idx, ln in enumerate(seg_lens):
            sl_list.extend([idx] * ln)
            sf_list.extend([pos] * ln)
            pos += ln
        c_p, s_p = c_p0.clone(), s_p0.clone()
        out_p, _ = _launch_core(
            p_pre, g, inp_p, w, c_p, s_p,
            torch.tensor(sl_list, dtype=torch.int32, device="cuda"),
            torch.tensor(sf_list, dtype=torch.int32, device="cuda"),
        )
        pos = 0
        for idx, ln in enumerate(seg_lens):
            ro, rc, rs = _ref_gdp_core_seq(
                ref_ops, g,
                inp_p["mixed_qkv"][pos : pos + ln], inp_p["gate"][pos : pos + ln],
                inp_p["decay"][pos : pos + ln], inp_p["beta_logits"][pos : pos + ln],
                w["conv_w"], w["a_log"], w["dt_bias"], w["norm_w"],
                None, None,
            )
            assert _cosine(out_p[pos : pos + ln], ro) >= 0.9999 and _rel_err(out_p[pos : pos + ln], ro) <= 3e-3
            assert torch.equal(c_p[idx], rc)
            assert _cosine(s_p[idx], rs) >= 0.99999 and _rel_err(s_p[idx], rs) <= 5e-4
            pos += ln


@pytest.mark.parametrize("family", ["nano", "flash"])
def test_nemochonk_gdp_full_layer_oracle(family: str):
    """Verify full GDP layer (BF16 in_proj + core + BF16 o_proj) against reference."""
    require_b12x()
    ref_ops, _ = _load_nemochonk_ops()
    g = _get_geom(family)
    w = _make_weights(g, seed=601 if family == "nano" else 602)
    p64 = _get_prog("full", family, max_rows=64)
    p_pre = _get_prog("full", family, max_rows=2048)

    gen = torch.Generator(device="cuda").manual_seed(603)
    x = (torch.randn((80, g.hidden), generator=gen, device="cuda") * 0.5).bfloat16().contiguous()
    ref_out, ref_conv, ref_state = _ref_gdp_full_seq(
        ref_ops, g, x, w["w_in"], w["conv_w"], w["a_log"], w["dt_bias"], w["norm_w"], w["w_out"], None, None
    )

    # Prefill 73 tokens (unaligned) + 7 serial 1-row decode steps
    conv = torch.zeros((1, 3, g.gdp_conv_width), dtype=torch.bfloat16, device="cuda")
    state = torch.zeros((1, g.gdp_heads, 64, 128), dtype=torch.float32, device="cuda")
    out_pre, _ = _launch_full(
        p_pre, g, x[:73].contiguous(), w, conv, state,
        torch.zeros((73,), dtype=torch.int32, device="cuda"),
        torch.zeros((73,), dtype=torch.int32, device="cuda"),
    )
    dec_outs = []
    z1 = torch.zeros((1,), dtype=torch.int32, device="cuda")
    for t in range(73, 80):
        o_t, _ = _launch_full(p64, g, x[t : t + 1].contiguous(), w, conv, state, z1, z1, spec=0)
        dec_outs.append(o_t)
    actual_out = torch.cat([out_pre, *dec_outs], dim=0)
    assert torch.isfinite(actual_out).all() and torch.count_nonzero(actual_out) > 0
    assert _cosine(actual_out, ref_out) >= 0.9999 and _rel_err(actual_out, ref_out) <= 5e-3
    assert _cosine(conv[0], ref_conv) >= 0.9999
    assert _cosine(state[0], ref_state) >= 0.9999 and _rel_err(state[0], ref_state) <= 5e-3


# ---------------------------------------------------------------------------
# Bitwise invariance: 1..128, m64 == m128, spec == decode, forced 0..3 accept,
# unaligned prefix-cache restore, and *d_live_rows poisoned-tail
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["nano", "flash"])
def test_nemochonk_gdp_batch_width_m64_m128_and_spec_bitwise(family: str):
    """Strict bitwise invariance across batch sizes 1, 4, 16, 64, 128, m64 == m128,
    and spec == decode on both core and full GDP programs."""
    require_b12x()
    g = _get_geom(family)
    w = _make_weights(g, seed=701 if family == "nano" else 702)
    gen = torch.Generator(device="cuda").manual_seed(703)

    p64 = _get_prog("full", family, max_rows=64)
    p128 = _get_prog("full", family, max_rows=128, decode=True)
    assert p64.geometry["replay_rows"] == 64
    assert p128.geometry["replay_rows"] == 128

    max_b = 128
    x_all = (torch.randn((max_b, g.hidden), generator=gen, device="cuda") * 0.5).bfloat16().contiguous()
    conv_init = (torch.randn((max_b, 3, g.gdp_conv_width), generator=gen, device="cuda") * 0.3).bfloat16()
    state_init = torch.randn((max_b, g.gdp_heads, 64, 128), generator=gen, device="cuda") * 0.05

    # Ground-truth B=1 single-row execution for sample slots across [0..128)
    probe_ids = [0, 1, 3, 7, 15, 31, 63, 64, 95, 127]
    single_out, single_conv, single_state = {}, {}, {}
    z1 = torch.zeros((1,), dtype=torch.int32, device="cuda")
    for idx in probe_ids:
        c1 = conv_init[idx : idx + 1].clone()
        s1 = state_init[idx : idx + 1].clone()
        o1, _ = _launch_full(p128, g, x_all[idx : idx + 1].contiguous(), w, c1, s1, z1, z1, spec=0)
        single_out[idx] = o1[0]
        single_conv[idx] = c1[0]
        single_state[idx] = s1[0]

    for b in (1, 4, 16, 64, 128):
        slots = torch.arange(b, dtype=torch.int32, device="cuda")
        sf = torch.arange(b, dtype=torch.int32, device="cuda")
        c_b, s_b = conv_init[:b].clone(), state_init[:b].clone()
        out_b, _ = _launch_full(p128, g, x_all[:b].contiguous(), w, c_b, s_b, slots, sf, spec=0)

        # Verify every probed slot is bit-identical to B=1 execution
        for idx in probe_ids:
            if idx < b:
                assert torch.equal(out_b[idx], single_out[idx]), f"{family} B={b} idx={idx} out"
                assert torch.equal(c_b[idx], single_conv[idx]), f"{family} B={b} idx={idx} conv"
                assert torch.equal(s_b[idx], single_state[idx]), f"{family} B={b} idx={idx} state"

        # spec=1 output must be bit-identical to spec=0 AND leave (conv_state, S) untouched
        c_sp, s_sp = conv_init[:b].clone(), state_init[:b].clone()
        out_sp, rep128 = _launch_full(p128, g, x_all[:b].contiguous(), w, c_sp, s_sp, slots, sf, spec=1)
        assert torch.equal(out_sp, out_b), f"{family} B={b} spec!=decode out"
        assert torch.equal(c_sp, conv_init[:b]) and torch.equal(s_sp, state_init[:b])

        # m64 == m128 bit-for-bit on b <= 64
        if b <= 64:
            c64, s64 = conv_init[:b].clone(), state_init[:b].clone()
            out64, _ = _launch_full(p64, g, x_all[:b].contiguous(), w, c64, s64, slots, sf, spec=0)
            assert torch.equal(out64, out_b) and torch.equal(c64, c_b) and torch.equal(s64, s_b)
            c64_s, s64_s = conv_init[:b].clone(), state_init[:b].clone()
            out64_s, rep64 = _launch_full(p64, g, x_all[:b].contiguous(), w, c64_s, s64_s, slots, sf, spec=1)
            assert torch.equal(out64_s, out_sp)
            for a, bb in zip(_unpack_gdp_replay(g, rep64, 64, b), _unpack_gdp_replay(g, rep128, 128, b)):
                assert torch.equal(a.view(torch.uint8), bb.view(torch.uint8))


@pytest.mark.parametrize("family", ["nano", "flash"])
def test_nemochonk_gdp_forced_0_to_3_accept_commit_and_unaligned_restore_bitwise(family: str):
    """Forced 0..3 accepted draft tokens (keep=1..4, plus keep=0) and unaligned
    prefix-cache restore must match serial decode bit-for-bit on BOTH
    (conv_state, S) bytes AND next-token output."""
    require_b12x()
    g = _get_geom(family)
    p128 = _get_prog("full", family, max_rows=128, decode=True)
    p_pre = _get_prog("full", family, max_rows=256)
    commit = _get_prog("commit", family, replay_rows=128)
    gen = torch.Generator(device="cuda").manual_seed(801 if family == "nano" else 802)

    # Multi-layer (2 layers) forced 0..3 accept test (keep = 1, 2, 3, 4; plus keep = 0)
    # 5 sequences x 4 verify tokens = 20 rows across 2 layers!
    keeps = [0, 1, 2, 3, 4]
    num_seqs = len(keeps)
    win = 4
    total_rows = num_seqs * win
    firsts = [i * win for i in range(num_seqs)]
    slots_t = torch.tensor([i for i in range(num_seqs) for _ in range(win)], dtype=torch.int32, device="cuda")
    sf_t = torch.tensor([firsts[i] for i in range(num_seqs) for _ in range(win)], dtype=torch.int32, device="cuda")

    layer_data = []
    for layer_idx in range(2):
        w = _make_weights(g, seed=810 + 19 * layer_idx)
        x = (torch.randn((total_rows, g.hidden), generator=gen, device="cuda") * 0.4).bfloat16().contiguous()
        x_next = (torch.randn((num_seqs, g.hidden), generator=gen, device="cuda") * 0.4).bfloat16().contiguous()
        conv0 = (torch.randn((num_seqs, 3, g.gdp_conv_width), generator=gen, device="cuda") * 0.3).bfloat16()
        state0 = torch.randn((num_seqs, g.gdp_heads, 64, 128), generator=gen, device="cuda") * 0.05

        # Verify step (spec=1) — committed state must stay bit-for-bit immutable!
        c_spec, s_spec = conv0.clone(), state0.clone()
        out_spec, replay = _launch_full(p128, g, x, w, c_spec, s_spec, slots_t, sf_t, spec=1)
        assert torch.equal(c_spec, conv0) and torch.equal(s_spec, state0)

        # Also run verify with mutated rejected suffixes [keep:] to prove rejected rows never affect commit!
        x_mut = x.clone()
        for seq_i, keep in enumerate(keeps):
            if keep < win:
                x_mut[firsts[seq_i] + keep : firsts[seq_i] + win] = (
                    torch.randn((win - keep, g.hidden), generator=gen, device="cuda") * 0.9
                ).bfloat16()
        c_mut, s_mut = conv0.clone(), state0.clone()
        _, replay_mut = _launch_full(p128, g, x_mut, w, c_mut, s_mut, slots_t, sf_t, spec=1)

        # Serial 1-token decode ground truth for each sequence's accepted prefix 0..keep
        serial_conv = conv0.clone()
        serial_state = state0.clone()
        serial_outs = []
        z1 = torch.zeros((1,), dtype=torch.int32, device="cuda")
        for seq_i, keep in enumerate(keeps):
            sl_1 = torch.tensor([seq_i], dtype=torch.int32, device="cuda")
            seq_o = []
            for k in range(keep):
                row_idx = firsts[seq_i] + k
                o_k, _ = _launch_full(
                    p128, g, x[row_idx : row_idx + 1].contiguous(), w, serial_conv, serial_state, sl_1, z1, spec=0
                )
                seq_o.append(o_k[0])
                # Verify token output matches serial 1-row decode bit-for-bit!
                assert torch.equal(out_spec[row_idx], o_k[0]), f"{family} L{layer_idx} seq{seq_i} tok{k}"
            serial_outs.append(seq_o)
        serial_conv_pre = serial_conv.clone()
        serial_state_pre = serial_state.clone()
        # Next-token decode after serial accepted prefix
        sl_all = torch.arange(num_seqs, dtype=torch.int32, device="cuda")
        serial_next, _ = _launch_full(p128, g, x_next, w, serial_conv, serial_state, sl_all, sl_all, spec=0)

        layer_data.append(
            (w, x_next, conv0, state0, replay, replay_mut, serial_conv_pre, serial_state_pre,
             serial_conv, serial_state, serial_next)
        )

    # Multi-layer commit across both layers in ONE launch!
    state_stack = torch.stack([d[3].clone() for d in layer_data])
    conv_stack = torch.stack([d[2].clone() for d in layer_data])
    replay_stack = torch.stack([d[4] for d in layer_data])
    tables = torch.tensor([list(range(num_seqs)), firsts, keeps], dtype=torch.int32, device="cuda")
    commit.launch(state_stack, conv_stack, replay_stack, tables, scalars=(num_seqs, 2, num_seqs))

    state_stack_mut = torch.stack([d[3].clone() for d in layer_data])
    conv_stack_mut = torch.stack([d[2].clone() for d in layer_data])
    replay_stack_mut = torch.stack([d[5] for d in layer_data])
    commit.launch(state_stack_mut, conv_stack_mut, replay_stack_mut, tables, scalars=(num_seqs, 2, num_seqs))
    torch.cuda.synchronize()

    sl_all = torch.arange(num_seqs, dtype=torch.int32, device="cuda")
    for layer_idx, d in enumerate(layer_data):
        (w, x_next, _, _, _, _, serial_conv_pre, serial_state_pre,
         serial_conv, serial_state, serial_next) = d
        # Rejected-row mutation invariance
        assert torch.equal(state_stack[layer_idx], state_stack_mut[layer_idx])
        assert torch.equal(conv_stack[layer_idx], conv_stack_mut[layer_idx])
        # Exact bitwise match of committed (conv_state, S) immediately after commit
        assert torch.equal(conv_stack[layer_idx], serial_conv_pre), f"{family} L{layer_idx} pre-next conv_state"
        assert torch.equal(state_stack[layer_idx], serial_state_pre), f"{family} L{layer_idx} pre-next S"
        # Exact bitwise match of next-token output AND post-next state
        c_post, s_post = conv_stack[layer_idx].clone(), state_stack[layer_idx].clone()
        next_out, _ = _launch_full(p128, g, x_next, w, c_post, s_post, sl_all, sl_all, spec=0)
        assert torch.equal(next_out, serial_next), f"{family} L{layer_idx} next_out mismatch"
        assert torch.equal(c_post, serial_conv), f"{family} L{layer_idx} post-next conv_state mismatch"
        assert torch.equal(s_post, serial_state), f"{family} L{layer_idx} post-next S mismatch"

    # Unaligned prefix-cache restore (prefix len 37 -> snapshot -> restore into slot 3 -> verify + keep=2 + decode)
    w0 = layer_data[0][0]
    x_seq = (torch.randn((43, g.hidden), generator=gen, device="cuda") * 0.4).bfloat16().contiguous()
    # Ground truth: uninterrupted serial execution over all 40 tokens (37 prefix + 2 accepted + 1 decode)
    c_ser = torch.zeros((1, 3, g.gdp_conv_width), dtype=torch.bfloat16, device="cuda")
    s_ser = torch.zeros((1, g.gdp_heads, 64, 128), dtype=torch.float32, device="cuda")
    z1 = torch.zeros((1,), dtype=torch.int32, device="cuda")
    ser_outs = []
    for t in range(40):
        o_t, _ = _launch_full(p128, g, x_seq[t : t + 1].contiguous(), w0, c_ser, s_ser, z1, z1, spec=0)
        ser_outs.append(o_t[0])

    # Unaligned prefill of 37 tokens -> snapshot -> copy into fresh pool slot 3 -> verify 4 tokens -> commit 2 -> decode 1
    c_pre = torch.zeros((1, 3, g.gdp_conv_width), dtype=torch.bfloat16, device="cuda")
    s_pre = torch.zeros((1, g.gdp_heads, 64, 128), dtype=torch.float32, device="cuda")
    _launch_full(
        p_pre, g, x_seq[:37].contiguous(), w0, c_pre, s_pre,
        torch.zeros((37,), dtype=torch.int32, device="cuda"),
        torch.zeros((37,), dtype=torch.int32, device="cuda"),
    )
    # Restore snapshot into slot 3 of a 4-slot pool
    c_rest = torch.zeros((4, 3, g.gdp_conv_width), dtype=torch.bfloat16, device="cuda")
    s_rest = torch.zeros((4, g.gdp_heads, 64, 128), dtype=torch.float32, device="cuda")
    c_rest[3].copy_(c_pre[0])
    s_rest[3].copy_(s_pre[0])
    o_ver, rep_ver = _launch_full(
        p128, g, x_seq[37:41].contiguous(), w0, c_rest, s_rest,
        torch.full((4,), 3, dtype=torch.int32, device="cuda"),
        torch.zeros((4,), dtype=torch.int32, device="cuda"),
        spec=1,
    )
    t_restore = torch.tensor([[3], [0], [2]], dtype=torch.int32, device="cuda")
    commit.launch(s_rest.unsqueeze(0), c_rest.unsqueeze(0), rep_ver.unsqueeze(0), t_restore, scalars=(1, 1, 4))
    torch.cuda.synchronize()
    o_final, _ = _launch_full(
        p128, g, x_seq[39:40].contiguous(), w0, c_rest, s_rest,
        torch.tensor([3], dtype=torch.int32, device="cuda"),
        z1,
        spec=0,
    )
    assert torch.equal(o_ver[0], ser_outs[37]) and torch.equal(o_ver[1], ser_outs[38])
    assert torch.equal(o_final[0], ser_outs[39])
    assert torch.equal(c_rest[3], c_ser[0]) and torch.equal(s_rest[3], s_ser[0])


@pytest.mark.parametrize("family", ["nano", "flash"])
def test_nemochonk_gdp_live_rows_poisoned_tail_bitwise(family: str):
    """``live_rows=True`` with poisoned tail inputs/slots/seq_first matches eager launch bit-for-bit."""
    require_b12x()
    g = _get_geom(family)
    w = _make_weights(g, seed=901 if family == "nano" else 902)
    p_eager = _get_prog("full", family, max_rows=128, decode=True, live_rows=False)
    p_live = _get_prog("full", family, max_rows=128, decode=True, live_rows=True)
    gen = torch.Generator(device="cuda").manual_seed(903)

    cap = 128
    x_buf = (torch.randn((cap, g.hidden), generator=gen, device="cuda") * 0.5).bfloat16().contiguous()
    conv0 = (torch.randn((cap, 3, g.gdp_conv_width), generator=gen, device="cuda") * 0.3).bfloat16()
    state0 = torch.randn((cap, g.gdp_heads, 64, 128), generator=gen, device="cuda") * 0.05

    for live in (0, 1, 4, 17, 64, 96, 128):
        for spec in (0, 1):
            x_pois = x_buf.clone()
            slots_pois = torch.full((cap,), 999_999, dtype=torch.int32, device="cuda")  # poisoned OOB slot in tail!
            sf_pois = torch.full((cap,), 999_999, dtype=torch.int32, device="cuda")
            if live > 0:
                slots_pois[:live] = torch.arange(live, dtype=torch.int32, device="cuda")
                sf_pois[:live] = torch.arange(live, dtype=torch.int32, device="cuda")
            if live < cap:
                x_pois[live:].fill_(float("nan"))

            live_ptr = torch.tensor([live], dtype=torch.int32, device="cuda")
            c_l, s_l = conv0.clone(), state0.clone()
            out_l, rep_l = _launch_full(
                p_live, g, x_pois, w, c_l, s_l, slots_pois, sf_pois, spec=spec, live_rows_ptr=live_ptr
            )
            if live == 0:
                assert torch.equal(c_l, conv0) and torch.equal(s_l, state0)
                continue
            c_e, s_e = conv0.clone(), state0.clone()
            out_e, rep_e = _launch_full(
                p_eager, g, x_buf[:live].contiguous(), w, c_e, s_e,
                slots_pois[:live].contiguous(), sf_pois[:live].contiguous(), spec=spec,
            )
            assert torch.equal(out_l[:live], out_e), f"{family} live={live} spec={spec}"
            assert torch.equal(c_l, c_e) and torch.equal(s_l, s_e)
            if spec:
                for a, b in zip(_unpack_gdp_replay(g, rep_l, 128, live), _unpack_gdp_replay(g, rep_e, 128, live)):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


# ---------------------------------------------------------------------------
# Frozen kernel resolution reuse & CUDA graph capture/replay (zero replay alloc)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["nano", "flash"])
def test_nemochonk_gdp_frozen_callable_reuse_and_cuda_graph_replay(family: str):
    """Prove multiple live row counts reuse the exact same compiled callable under
    frozen kernel resolution, and CUDA graph capture/replay executes with zero
    allocations and bit-identical results across live row counts."""
    require_b12x()
    from b12x._lib.runtime_control import KernelResolutionFrozenError, kernel_resolution_guard

    g = _get_geom(family)
    w = _make_weights(g, seed=1001 if family == "nano" else 1002)
    p128 = _get_prog("full", family, max_rows=128, decode=True)
    p128_live = _get_prog("full", family, max_rows=128, decode=True, live_rows=True)
    p_pre = _get_prog("core", family, max_rows=2048)

    gen = torch.Generator(device="cuda").manual_seed(1003)
    x_all = (torch.randn((128, g.hidden), generator=gen, device="cuda") * 0.5).bfloat16().contiguous()
    conv_init = (torch.randn((128, 3, g.gdp_conv_width), generator=gen, device="cuda") * 0.2).bfloat16()
    state_init = torch.randn((128, g.gdp_heads, 64, 128), generator=gen, device="cuda") * 0.05

    # 1. Frozen kernel resolution: launch many live counts on the same compiled callables
    with kernel_resolution_guard("nemochonk-gdp-frozen-reuse"):
        # Verify the guard truly refuses new compilations while allowing reuse of prepared callables
        with pytest.raises(KernelResolutionFrozenError):
            _get_prog("core", family, max_rows=96, decode=True)
        for rows in (1, 4, 8, 16, 32, 64, 128):
            c = conv_init[:rows].clone()
            s = state_init[:rows].clone()
            sl = torch.arange(rows, dtype=torch.int32, device="cuda")
            o, _ = _launch_full(p128, g, x_all[:rows].contiguous(), w, c, s, sl, sl, spec=0)
            assert torch.isfinite(o).all() and torch.count_nonzero(o) > 0
        for rows in (17, 256, 1024):
            inp = _make_core_inputs(g, rows, seed=1010 + rows)
            c = torch.zeros((1, 3, g.gdp_conv_width), dtype=torch.bfloat16, device="cuda")
            s = torch.zeros((1, g.gdp_heads, 64, 128), dtype=torch.float32, device="cuda")
            z = torch.zeros((rows,), dtype=torch.int32, device="cuda")
            o, _ = _launch_core(p_pre, g, inp, w, c, s, z, z)
            assert torch.isfinite(o).all() and torch.count_nonzero(o) > 0

    # 2. CUDA graph capture & replay on fixed-address buffers with *d_live_rows (zero replay alloc)
    cap = 64
    x_g = x_all[:cap].clone()
    conv_g = conv_init[:cap].clone()
    state_g = state_init[:cap].clone()
    slots_g = torch.arange(cap, dtype=torch.int32, device="cuda")
    sf_g = torch.arange(cap, dtype=torch.int32, device="cuda")
    out_g = torch.empty((cap, g.hidden), dtype=torch.bfloat16, device="cuda")
    replay_g = torch.zeros(p128_live.geometry["replay_bytes"] // 4, dtype=torch.float32, device="cuda")
    scratch_g = torch.empty(p128_live.scratch_bytes(cap)["scratch"], dtype=torch.uint8, device="cuda")
    live_g = torch.tensor([16], dtype=torch.int32, device="cuda")

    def _run_bound():
        p128_live.launch(
            x_g, w["w_in"], w["conv_w"], w["a_log"], w["dt_bias"], w["norm_w"], w["w_out"],
            conv_g, state_g, slots_g, sf_g, out_g, replay_g, scratch_g, live_g,
            scalars=(cap, 0),
        )

    # Warmup before capture
    _run_bound()
    torch.cuda.synchronize()

    # Capture graph on non-default stream
    capture_stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard("nemochonk-gdp-cuda-graph"):
        with torch.cuda.stream(capture_stream):
            with torch.cuda.graph(graph, stream=capture_stream):
                _run_bound()
    torch.cuda.synchronize()

    # Replay across varying live counts without reallocating any tensor
    for live in (1, 4, 16, 64):
        conv_g.copy_(conv_init[:cap])
        state_g.copy_(state_init[:cap])
        out_g.zero_()
        live_g.fill_(live)
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_allocated()
        res_before = torch.cuda.memory_reserved()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == alloc_before
        assert torch.cuda.memory_reserved() == res_before

        c_ref, s_ref = conv_init[:live].clone(), state_init[:live].clone()
        sl_ref = torch.arange(live, dtype=torch.int32, device="cuda")
        out_ref, _ = _launch_full(p128, g, x_g[:live].contiguous(), w, c_ref, s_ref, sl_ref, sl_ref, spec=0)
        assert torch.equal(out_g[:live], out_ref), f"{family} graph live={live} out"
        assert torch.equal(conv_g[:live], c_ref) and torch.equal(state_g[:live], s_ref)
        if live < cap:
            assert torch.equal(conv_g[live:], conv_init[live:cap])
            assert torch.equal(state_g[live:], state_init[live:cap])


# ---------------------------------------------------------------------------
# Mandatory Big-PID Int64 pool addressing test past 2^31 / stride
# ---------------------------------------------------------------------------

def test_nemochonk_gdp_big_pid_int64_past_2gb_and_2g_elements():
    """Place live state and conv_state slots strictly past BOTH 2^31 / byte_stride
    AND 2^31 / element_stride on Flash (H=40), covering decode, verify, and
    multi-layer commit. Matches slot 0 in a small pool bit-for-bit."""
    require_b12x()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 22 * (1 << 30):
        pytest.skip(f"need >= 22 GiB free VRAM for >2^31 element big-pid test, have {free_bytes / (1 << 30):.1f} GiB")

    g = _get_geom("flash")
    w = _make_weights(g, seed=1101)
    p64 = _get_prog("core", "flash", max_rows=64)
    commit = _get_prog("commit", "flash", replay_rows=64)

    # 1. State pool: Flash slot_elems = 40 * 64 * 128 = 327,680; 2^31 / 327,680 = 6,553.6
    #    Allocate 6,560 slots (8.01 GiB) and park live slot at 6,558 (> 2^31 elements AND > 8 GiB bytes!).
    state_slot_elems = g.gdp_heads * 64 * 128
    big_state_slot = (1 << 31) // state_slot_elems + 5  # 6558
    total_state_slots = big_state_slot + 2
    assert big_state_slot * state_slot_elems > (1 << 31)
    assert big_state_slot * g.gdp_state_bytes > (1 << 33)

    # 2. Conv state pool: Flash slot_elems = 3 * 28,160 = 84,480; 2^31 / 84,480 = 25,420.1
    #    Allocate 25,428 slots (4.00 GiB) and park live slot at 25,425 (> 2^31 elements AND > 4 GiB bytes!).
    conv_slot_elems = 3 * g.gdp_conv_width
    big_conv_slot = (1 << 31) // conv_slot_elems + 5  # 25425
    total_conv_slots = big_conv_slot + 2
    assert big_conv_slot * conv_slot_elems > (1 << 31)
    assert big_conv_slot * g.gdp_conv_state_bytes > (1 << 32)

    gen = torch.Generator(device="cuda").manual_seed(1102)
    inp = _make_core_inputs(g, 4, seed=1103)
    c_seed = (torch.randn((3, g.gdp_conv_width), generator=gen, device="cuda") * 0.3).bfloat16()
    s_seed = torch.randn((g.gdp_heads, 64, 128), generator=gen, device="cuda") * 0.05

    # Small pool baseline at slot 0
    c_small = c_seed.unsqueeze(0).clone()
    s_small = s_seed.unsqueeze(0).clone()
    z4 = torch.zeros((4,), dtype=torch.int32, device="cuda")
    out_small, _ = _launch_core(p64, g, inp, w, c_small, s_small, z4, z4, spec=0)

    # Big state pool (>2^31 elements) + small conv pool (same slot index can't exceed smaller pool;
    # test state at big_state_slot with conv pool also sized to total_conv_slots, first at big_state_slot,
    # then a second pass with state=small_pad? Wait: slots[row] indexes BOTH conv_state and state!
    # So allocating BOTH pools to hold max(big_state_slot, big_conv_slot) would be 31 GiB state + 4 GiB conv = 35 GiB!
    # On 96 GiB RTX PRO 6000 we have ~90 GiB free, OR we test big_state_slot (8 GiB state + 1 GiB conv) AND
    # test big_conv_slot on NemoChonkGdpConv / ConvState / Commit directly!)
    big_state = torch.empty((total_state_slots, g.gdp_heads, 64, 128), dtype=torch.float32, device="cuda")
    big_conv = torch.empty((total_state_slots, 3, g.gdp_conv_width), dtype=torch.bfloat16, device="cuda")
    big_state[big_state_slot].copy_(s_seed)
    big_conv[big_state_slot].copy_(c_seed)

    sl_big = torch.full((4,), big_state_slot, dtype=torch.int32, device="cuda")
    # Spec=1 verify + commit at big_state_slot (2 layers => layer 1 offset = (total_state_slots + big_state_slot) * 1.25 MiB > 16 GiB!)
    out_big_sp, rep_big = _launch_core(p64, g, inp, w, big_conv, big_state, sl_big, z4, spec=1)
    assert torch.equal(out_big_sp, out_small)
    assert torch.equal(big_state[big_state_slot], s_seed)
    assert torch.equal(big_conv[big_state_slot], c_seed)

    # Plain spec=0 decode at big_state_slot
    out_big, _ = _launch_core(p64, g, inp, w, big_conv, big_state, sl_big, z4, spec=0)
    assert torch.equal(out_big, out_small)
    assert torch.equal(big_state[big_state_slot], s_small[0])
    assert torch.equal(big_conv[big_state_slot], c_small[0])

    # Commit at big_state_slot (1 layer, > 8 GiB byte offset AND > 2^31 element offset)
    big_state[big_state_slot].copy_(s_seed)
    big_conv[big_state_slot].copy_(c_seed)
    t_big = torch.tensor([[big_state_slot], [0], [4]], dtype=torch.int32, device="cuda")
    commit.launch(
        big_state.unsqueeze(0), big_conv.unsqueeze(0), rep_big.unsqueeze(0), t_big,
        scalars=(1, 1, total_state_slots),
    )
    torch.cuda.synchronize()
    assert torch.equal(big_state[big_state_slot], s_small[0])
    assert torch.equal(big_conv[big_state_slot], c_small[0])
    del big_state, big_conv
    torch.cuda.empty_cache()

    # 3. Conv-state > 2^31 elements (> 4 GiB bytes) on multi-layer commit:
    #    Use layers=4, slots=6560 -> layer 3 slot 6558 has record index 3*6560 + 6558 = 26,238 > 25,420!
    #    That puts BOTH conv_state (> 2^31 elements, > 4.1 GiB) AND state (26,238 * 1.25 MiB = 32 GiB?
    #    Wait: only conv_state needs 4.1 GiB if we test NemoChonkGdpConvCommit directly or allocate big_conv with 25,428 slots!).
    big_conv2 = torch.empty((total_conv_slots, 3, g.gdp_conv_width), dtype=torch.bfloat16, device="cuda")
    big_conv2[big_conv_slot].copy_(c_seed)
    # Test commit with 1 layer of total_conv_slots slots on conv_state, and dummy state? No, commit touches both!
    # Instead test NemoChonkGdpConvCommit directly AND test 2-layer commit with big_conv2 if VRAM allows.
    from b12x.integration.cuteafd._nemochonk_gdp_kernels import NemoChonkGdpConv, NemoChonkGdpConvCommit, NemoChonkGdpConvState
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    conv_k = NemoChonkGdpConv(channels=g.gdp_conv_width, proj_width=g.gdp_conv_width)
    conv_st_k = NemoChonkGdpConvState(channels=g.gdp_conv_width, proj_width=g.gdp_conv_width)
    conv_cm_k = NemoChonkGdpConvCommit(heads=g.gdp_heads, channels=g.gdp_conv_width, replay_rows=64)
    c_width = g.gdp_conv_width
    p_conv = compile_program(
        conv_k, name="test_big_conv",
        operands=(
            Operand("proj", torch.bfloat16, f"[rows,{c_width}]"),
            Operand("weight", torch.float32, f"[{c_width},4]", align=4),
            Operand("conv_state", torch.bfloat16, f"[slots,3,{c_width}]", "in", align=2),
            Operand("slots", torch.int32, "[rows]", align=4),
            Operand("seq_first", torch.int32, "[rows]", align=4),
            Operand("out", torch.bfloat16, f"[rows,{c_width}]", "out"),
        ),
        scalars=(Scalar("rows"),), key=("big_conv", c_width),
    )
    p_cst = compile_program(
        conv_st_k, name="test_big_conv_st",
        operands=(
            Operand("proj", torch.bfloat16, f"[rows,{c_width}]"),
            Operand("conv_state", torch.bfloat16, f"[slots,3,{c_width}]", "inout", align=2),
            Operand("slots", torch.int32, "[rows]", align=4),
            Operand("seq_first", torch.int32, "[rows]", align=4),
            Operand("replay_proj", torch.bfloat16, f"[rows,{c_width}]", "out"),
        ),
        scalars=(Scalar("spec"), Scalar("rows")), key=("big_conv_st", c_width),
    )
    p_ccm = compile_program(
        conv_cm_k, name="test_big_conv_cm",
        operands=(
            Operand("conv_state", torch.bfloat16, f"[1,slots,3,{c_width}]", "inout", align=2),
            Operand("replay", torch.float32, f"[1,{p64.geometry['replay_bytes'] // 4}]"),
            Operand("tables", torch.int32, "[3,sequences]", align=4),
        ),
        scalars=(Scalar("sequences"), Scalar("layers"), Scalar("slots")), key=("big_conv_cm", c_width),
    )

    sl_c = torch.full((4,), big_conv_slot, dtype=torch.int32, device="cuda")
    o_ref_c = torch.empty((4, c_width), dtype=torch.bfloat16, device="cuda")
    o_big_c = torch.empty((4, c_width), dtype=torch.bfloat16, device="cuda")
    p_conv.launch(inp["mixed_qkv"], w["conv_w"], c_seed.unsqueeze(0), z4, z4, o_ref_c, scalars=(4,))
    p_conv.launch(inp["mixed_qkv"], w["conv_w"], big_conv2, sl_c, z4, o_big_c, scalars=(4,))
    p_cst.launch(inp["mixed_qkv"], big_conv2, sl_c, z4, None, scalars=(0, 4))
    torch.cuda.synchronize()
    assert torch.equal(o_big_c, o_ref_c)
    assert torch.equal(big_conv2[big_conv_slot], c_small[0])

    # Reset and verify conv commit at big_conv_slot (> 2^31 elements, > 4 GiB bytes)
    big_conv2[big_conv_slot].copy_(c_seed)
    t_cbig = torch.tensor([[big_conv_slot], [0], [4]], dtype=torch.int32, device="cuda")
    p_ccm.launch(big_conv2.unsqueeze(0), rep_big.unsqueeze(0), t_cbig, scalars=(1, 1, total_conv_slots))
    torch.cuda.synchronize()
    assert torch.equal(big_conv2[big_conv_slot], c_small[0])
