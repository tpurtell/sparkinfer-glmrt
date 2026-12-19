"""Native AOT Ling-3.2-flash (``bailing_moe_v3_vl``) KDA coordinator programs.

Implements Ling's 63 Kimi Delta Attention (KDA) layers with zero regression to
GLM 5.3 Flash or Kimi K3/K3.1 control cubins by composing the shared projected
KDA core (``compile_projected_kda_core_aot``) and verify-by-replay commit
(``compile_glmf_kda_commit_aot``) over :class:`LingKdaGeometry`.

Frozen L1b (#514) numerics honored verbatim in both decode/verify (``m64`` and
``m128``) and chunked WY prefill (``m4096``):

* ``hidden = 4096``, ``kda_heads = 64`` (TP1) or ``32`` (TP2), ``head_dim = 128``
* ``kda_conv_round = "bf16"`` (separate q/k/v depthwise k=4 conv + SiLU -> BF16)
* ``kda_gate = "lower_bound"`` (``-5.0 * sigmoid(exp(A_log) * (f + dt_bias))``, no LoRA)
* ``kda_beta = "f32"`` (FP32 ``sigmoid(b_proj(x))``, no BF16 rounding)
* ``kda_l2_eps = 1e-6``, ``kda_qk_round = "bf16"`` (L2-normalized q and k round
  to BF16 before ``128^-0.5`` query scaling and recurrence)
* ``kda_onorm_eps = 1e-6`` (``config.rms_norm_eps``), ``o_norm`` BF16 ``[128]``,
  ``kda_onorm_gate = "sigmoid"`` with full-rank output gate ``g_proj``
* Strict ``Int64`` slot addressing for 35.44 GiB+ TP1 FP32 state pools and
  strict ``spec == decode`` bitwise invariance across ``1..=64`` and ``1..=128``.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from ._common import AotProgram
from ._kda_contract import LingKdaGeometry
from .glmf import compile_glmf_kda_commit_aot
from .kimi_split import compile_projected_kda_core_aot

LING3_KDA = LingKdaGeometry()
LING3_KDA_TP2 = LING3_KDA.head_split(2)


def _check_ling_kda(g: LingKdaGeometry) -> None:
    if not isinstance(g, LingKdaGeometry):
        raise ValueError(f"Ling KDA programs require LingKdaGeometry, got {type(g).__name__}")
    if g.hidden != 4096 or g.kda_heads not in (32, 64):
        raise ValueError(
            f"Ling KDA expects hidden=4096 and kda_heads in (32, 64), "
            f"got hidden={g.hidden}, kda_heads={g.kda_heads}"
        )


def compile_ling3_kda_core_aot(
    g: LingKdaGeometry = LING3_KDA,
    *,
    max_rows: int = 64,
    decode: bool = True,
    state_dtype: str = "float32",
    state_rounding: str = "window",
    seq_ctas: int = 1,
    live_rows: bool = False,
    chunked_all_rows: bool = False,
) -> AotProgram:
    """Compile Ling-3.2-flash projected KDA core (``m64``, ``m128``, or ``m4096``).

    Caller supplies pre-projected BF16 ``(q, k, v, decay, gate, beta)`` from native
    FP8 (``q/k/v/f/g``) and BF16 (``b_proj``) projections. Supports both FP32
    (default) and BF16 (opt-in) recurrent states, ``live_rows=True`` twins for
    CUDA-graph decode/verify, and ``seq_ctas`` parallel sequence scheduling.
    ``chunked_all_rows`` (prefill only): the chunked recurrence at every unit size.
    """
    _check_ling_kda(g)
    prog = compile_projected_kda_core_aot(
        g,
        max_rows=max_rows,
        decode=decode,
        state_dtype=state_dtype,
        state_rounding=state_rounding,
        live_rows=live_rows,
        seq_ctas=seq_ctas,
        chunked_all_rows=chunked_all_rows,
    )
    geometry = {
        **prog.geometry,
        "family": "ling3",
        "kda_beta": "f32",
        "kda_conv_round": "bf16",
        "kda_gate": "lower_bound",
        "kda_l2_eps": 1.0e-6,
        "kda_qk_round": "bf16" if g.round_qk else "f32",
        "kda_onorm_eps": g.norm_eps,
        "kda_onorm_gate": "sigmoid",
    }
    return replace(prog, name="ling3_kda_core", geometry=geometry)


def compile_ling3_kda_commit_aot(
    g: LingKdaGeometry = LING3_KDA,
    *,
    state_dtype: str = "float32",
    replay_rows: int = 64,
) -> AotProgram:
    """Compile Ling-3.2-flash speculative verify-by-replay KDA commit (``m64`` or ``m128``)."""
    _check_ling_kda(g)
    if isinstance(replay_rows, bool) or not isinstance(replay_rows, int) or replay_rows not in (64, 128):
        raise ValueError(f"Ling KDA commit replay_rows must be 64 or 128, got {replay_rows!r}")
    prog = compile_glmf_kda_commit_aot(g, state_dtype=state_dtype, replay_rows=replay_rows)
    geometry = {**prog.geometry, "family": "ling3"}
    return replace(prog, name="ling3_kda_commit", geometry=geometry)


def ling3_kda_program_inventory(
    *,
    tp: int = 1,
    include_bf16_state: bool = True,
    include_live: bool = True,
    seq_ctas: int = 1,
    prefill_rows: int = 4096,
    prefill_chunked_all_rows: bool = False,
) -> dict[str, tuple[int, partial]]:
    """Additive Ling-3.2-flash KDA AOT export inventory (``m64``, ``m128``, ``m4096``).

    ``prefill_chunked_all_rows``: the prefill cores take the chunked recurrence at every
    unit size (one route; the program attests ``exact_row_cap``)."""
    if tp not in (1, 2):
        raise ValueError(f"Ling KDA tp must be 1 or 2, got {tp!r}")
    g = LING3_KDA if tp == 1 else LING3_KDA_TP2
    prefix = "ling3" if tp == 1 else "ling32"
    state_dtypes = ("float32", "bfloat16") if include_bf16_state else ("float32",)
    items: dict[str, tuple[int, partial]] = {}
    for sd in state_dtypes:
        s_tag = "" if sd == "float32" else "_bf16"
        for cap in (64, 128):
            base = f"{prefix}_kda_core_m{cap}{s_tag}"
            items[base] = (
                cap,
                partial(
                    compile_ling3_kda_core_aot,
                    g,
                    max_rows=cap,
                    decode=True,
                    state_dtype=sd,
                    seq_ctas=seq_ctas,
                    live_rows=False,
                ),
            )
            if include_live:
                items[f"{base}_live"] = (
                    cap,
                    partial(
                        compile_ling3_kda_core_aot,
                        g,
                        max_rows=cap,
                        decode=True,
                        state_dtype=sd,
                        seq_ctas=seq_ctas,
                        live_rows=True,
                    ),
                )
            commit_name = f"{prefix}_kda_commit_m{cap}{s_tag}"
            items[commit_name] = (
                cap,
                partial(compile_ling3_kda_commit_aot, g, state_dtype=sd, replay_rows=cap),
            )
        pre_name = f"{prefix}_kda_core_m{prefill_rows}{s_tag}"
        items[pre_name] = (
            prefill_rows,
            partial(
                compile_ling3_kda_core_aot,
                g,
                max_rows=prefill_rows,
                decode=False,
                state_dtype=sd,
                live_rows=False,
                chunked_all_rows=prefill_chunked_all_rows,
            ),
        )
    return items


__all__ = [
    "LING3_KDA",
    "LING3_KDA_TP2",
    "LingKdaGeometry",
    "compile_ling3_kda_commit_aot",
    "compile_ling3_kda_core_aot",
    "ling3_kda_program_inventory",
]
