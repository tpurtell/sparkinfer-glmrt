"""Duel #898 Wave 2 — Duel C (Neon XHigh Round 1) Entrant Adapter.

SM120-specialized 8-slice fused ``wo_a`` (decode + prefill) and TMA-B dense MUL1
prefill (Track 1 A16 + Track 2 A8) engine with lock-free wave-tail split-K and
zero spills. Leaves all frozen-base SM120 non-V4.1 and ALL SM121 programs 100%
SHA-256 byte-identical.
"""
from __future__ import annotations

from typing import Any, Callable

from common import (
    AdapterContext,
    DefaultDuelCAdapter,
    DensePrefillBindings,
    DensePrefillLaunchPlan,
    DenseShapeSpec,
    WoABindings,
    WoALaunchPlan,
    WoASpec,
    alloc_aligned_64k,
)

WO_A_DECODE_SPLITS = 8

# Unique (bits, side, out_f32) combinations across all 25 non-wo_a V41_SHAPES:
_V41_DENSE_SPECS_UNIQUE: tuple[tuple[int, int, bool], ...] = (
    (6, 1, True),   # v41_head, v41_head_tp2
    (6, 1, False),  # v41_indexer_q_b
    (5, 1, False),  # v41_q_a/kv/q_b/o_b/shared_gate_up[_tp2]/shared_down
    (5, 2, False),  # v41_shared_down_tp2
    (4, 1, False),  # MIN MTP K4 (7 shapes)
    (3, 1, False),  # MAX MTP K3 (7 shapes)
)


def _select_prefill_policy(k: int, n: int, rows: int, wo_a_mode: bool = False) -> tuple[int, int]:
    """Return ``(use_64x128, swizzle_cfg)`` for TMA-B prefill (A16 & A8).

    Uses ``128x128`` + automatic lock-free wave-tail split-K for all scored
    prefill rows (``>= 512``) — proven 18-28% faster than ``64x128`` even on
    narrow-N shapes (``kv``, ``q_a``, ``shared_gate_up[_tp2]``) — and ``64x128``
    only for small ``rows < 512``.
    """
    if wo_a_mode:
        return (1, -8) if rows < 512 else (0, -8)
    if rows < 512 and n <= 5120:
        return (1, 4)
    n128 = n >> 7
    if n128 <= 12:
        return (0, -4)
    return (0, -8 if rows >= 1024 else 4)


class NeonDuelCAdapter(DefaultDuelCAdapter):
    """Neon XHigh Duel C adapter (SM120 RTX PRO 6000)."""

    def __init__(self, ctx: AdapterContext):
        super().__init__(ctx)

    def supports_wo_a_a8(self) -> bool:
        return self.ctx.arch == "sm120"

    def supports_dense_a8(self) -> bool:
        return self.ctx.arch == "sm120"

    def extra_aot_programs(self, arch: str) -> list[tuple[str, Callable[[], Any]]]:
        if arch != "sm120":
            return []
        from b12x.gemm.trellis_linear._v41_prefill_a16 import (
            compile_v41_h128_ingress_bf16_aot,
            compile_v41_prefill_a16_aot,
            compile_v41_wo_a_ingress_bf16_aot,
        )
        from b12x.gemm.trellis_linear._v41_prefill_a8 import (
            compile_v41_h128_quant_a8_aot,
            compile_v41_prefill_a8_aot,
            compile_v41_wo_a_quant_a8_aot,
        )
        from b12x.gemm.trellis_linear._v41_wo_a import compile_v41_wo_a_decode_aot

        progs: list[tuple[str, Callable[[], Any]]] = [
            ("v41_h128_ingress_bf16", compile_v41_h128_ingress_bf16_aot),
            ("v41_wo_a_ingress_bf16", compile_v41_wo_a_ingress_bf16_aot),
            ("v41_h128_quant_a8", compile_v41_h128_quant_a8_aot),
            ("v41_wo_a_quant_a8", compile_v41_wo_a_quant_a8_aot),
        ]
        for bits in (5, 4, 3):
            progs.append((
                f"v41_wo_a_decode_k{bits}_s{WO_A_DECODE_SPLITS}",
                lambda b=bits: compile_v41_wo_a_decode_aot(b, splits=WO_A_DECODE_SPLITS),
            ))
            progs.append((
                f"v41_wo_a_prefill_a16_k{bits}",
                lambda b=bits: compile_v41_prefill_a16_aot(b, 1, False, wo_a_mode=True),
            ))
            progs.append((
                f"v41_wo_a_prefill_a8_k{bits}",
                lambda b=bits: compile_v41_prefill_a8_aot(b, 1, False, wo_a_mode=True),
            ))
        for bits, side, out_f32 in _V41_DENSE_SPECS_UNIQUE:
            tag = f"k{bits}_s{side}_{'f32' if out_f32 else 'bf16'}"
            progs.append((
                f"v41_dense_prefill_a16_{tag}",
                lambda b=bits, s=side, f=out_f32: compile_v41_prefill_a16_aot(b, s, f, wo_a_mode=False),
            ))
            progs.append((
                f"v41_dense_prefill_a8_{tag}",
                lambda b=bits, s=side, f=out_f32: compile_v41_prefill_a8_aot(b, s, f, wo_a_mode=False),
            ))
        return progs

    def build_wo_a_plan(
        self,
        spec: WoASpec,
        max_rows: int,
        precision: str,
        bindings: WoABindings,
    ) -> WoALaunchPlan:
        if self.ctx.arch != "sm120":
            return super().build_wo_a_plan(spec, max_rows, precision, bindings)

        import torch
        from b12x.gemm.trellis_linear._v41_wo_a import compile_v41_wo_a_decode_aot

        dev = bindings.x.device
        sms = int(self.ctx.sms)
        limit = int(bindings.cta_limit)
        splits = WO_A_DECODE_SPLITS

        if precision == "a8":
            from b12x.gemm.trellis_linear._v41_prefill_a8 import (
                compile_v41_prefill_a8_aot,
                compile_v41_wo_a_quant_a8_aot,
            )

            quant_prog = compile_v41_wo_a_quant_a8_aot()
            gemm_prog = compile_v41_prefill_a8_aot(spec.bits, 1, False, wo_a_mode=True)
            aq = alloc_aligned_64k((8, int(max_rows), 4096), torch.int8, dev)
            asc = alloc_aligned_64k((8, 32, int(max_rows)), torch.float32, dev)
            partial_sk = alloc_aligned_64k((sms, 128, 128), torch.float32, dev)
            counter_sk = alloc_aligned_64k((sms,), torch.int32, dev)
            counter_sk.zero_()

            def launch_a8(rows: int, bank_idx: int) -> None:
                use_64, sw = _select_prefill_policy(4096, 8192, rows, wo_a_mode=True)
                quant_prog.launch(
                    bindings.x, bindings.frequencies, bindings.suh_ptrs, aq, asc,
                    scalars=(rows, limit),
                )
                gemm_prog.launch(
                    aq, asc, bindings.payload_ptr_banks[bank_idx], bindings.svh_ptrs, bindings.output,
                    partial_sk, counter_sk,
                    scalars=(rows, 4096, 8192, sms, limit, use_64, sw),
                )

            return WoALaunchPlan(
                launch=launch_a8,
                launch_names=("neon_v41_wo_a_quant_a8", f"neon_v41_wo_a_prefill_a8_k{spec.bits}"),
                precision="a8",
                fuses_inv_rope=True,
                scratch_buffers=(aq, asc, partial_sk, counter_sk),
            )

        if precision != "a16":
            raise ValueError(f"Unsupported wo_a precision={precision!r}")

        from b12x.gemm.trellis_linear._v41_prefill_a16 import (
            compile_v41_prefill_a16_aot,
            compile_v41_wo_a_ingress_bf16_aot,
        )

        decode_prog = compile_v41_wo_a_decode_aot(spec.bits, splits=splits)
        # Decode uses <= 8.39 MiB partial (64x8x16x128 for m<=16, 64x4x64x128 for m=17..64).
        # Share rot buffer between decode (m=17..64) and prefill (m>64)!
        rot = alloc_aligned_64k((8, max(int(max_rows), 1), 4096), torch.bfloat16, dev)
        partial_dec = alloc_aligned_64k((64, 4, 64, 128), torch.float32, dev)
        counter_dec = alloc_aligned_64k((64,), torch.int32, dev)
        counter_dec.zero_()
        scratches: list[Any] = [rot, partial_dec, counter_dec]

        ingress_prog = None
        prefill_prog = None
        partial_sk = None
        counter_sk = None
        if int(max_rows) > 64:
            ingress_prog = compile_v41_wo_a_ingress_bf16_aot()
            prefill_prog = compile_v41_prefill_a16_aot(spec.bits, 1, False, wo_a_mode=True)
            partial_sk = alloc_aligned_64k((sms, 128, 128), torch.float32, dev)
            counter_sk = alloc_aligned_64k((sms,), torch.int32, dev)
            counter_sk.zero_()
            scratches.extend([partial_sk, counter_sk])

        def launch_a16(rows: int, bank_idx: int) -> None:
            ptrs = bindings.payload_ptr_banks[bank_idx]
            if rows <= 64:
                decode_prog.launch(
                    bindings.x, bindings.frequencies, ptrs,
                    bindings.suh_ptrs, bindings.svh_ptrs, bindings.output,
                    rot, partial_dec, counter_dec, scalars=(rows, limit),
                )
            else:
                assert ingress_prog is not None and prefill_prog is not None
                assert partial_sk is not None and counter_sk is not None
                use_64, sw = _select_prefill_policy(4096, 8192, rows, wo_a_mode=True)
                ingress_prog.launch(
                    bindings.x, bindings.frequencies, bindings.suh_ptrs, rot,
                    scalars=(rows, limit),
                )
                prefill_prog.launch(
                    rot, ptrs, bindings.svh_ptrs, bindings.output, partial_sk, counter_sk,
                    scalars=(rows, 4096, 8192, sms, limit, use_64, sw),
                )

        names = [f"neon_v41_wo_a_decode_k{spec.bits}_s{splits}"]
        if prefill_prog is not None:
            names.extend(["neon_v41_wo_a_ingress_bf16", f"neon_v41_wo_a_prefill_a16_k{spec.bits}"])

        return WoALaunchPlan(
            launch=launch_a16,
            launch_names=tuple(names),
            precision="a16",
            fuses_inv_rope=True,
            scratch_buffers=tuple(scratches),
        )

    def build_dense_prefill_plan(
        self,
        shape: DenseShapeSpec,
        max_rows: int,
        precision: str,
        bindings: DensePrefillBindings,
    ) -> DensePrefillLaunchPlan:
        if self.ctx.arch != "sm120":
            return super().build_dense_prefill_plan(shape, max_rows, precision, bindings)

        import torch

        dev = bindings.x.device
        sms = int(self.ctx.sms)
        limit = int(bindings.cta_limit)
        out_f32 = shape.output_dtype == "f32"
        k = int(shape.k)
        n = int(shape.n)
        partial_sk = alloc_aligned_64k((sms, 128, 128), torch.float32, dev)
        counter_sk = alloc_aligned_64k((sms,), torch.int32, dev)
        counter_sk.zero_()

        if precision == "a8":
            from b12x.gemm.trellis_linear._v41_prefill_a8 import (
                compile_v41_h128_quant_a8_aot,
                compile_v41_prefill_a8_aot,
            )

            quant_prog = compile_v41_h128_quant_a8_aot()
            gemm_prog = compile_v41_prefill_a8_aot(shape.bits, shape.side, out_f32, wo_a_mode=False)
            aq = alloc_aligned_64k((int(max_rows), k), torch.int8, dev)
            asc = alloc_aligned_64k((k // 128, int(max_rows)), torch.float32, dev)

            def launch_a8(rows: int, bank_idx: int) -> None:
                use_64, sw = _select_prefill_policy(k, n, rows, wo_a_mode=False)
                quant_prog.launch(bindings.x, bindings.suh, aq, asc, scalars=(rows, k, limit))
                gemm_prog.launch(
                    aq, asc, bindings.payload_banks[bank_idx], bindings.svh, bindings.output,
                    partial_sk, counter_sk,
                    scalars=(rows, k, n, sms, limit, use_64, sw),
                )

            return DensePrefillLaunchPlan(
                launch=launch_a8,
                launch_names=(
                    "neon_v41_h128_quant_a8",
                    f"neon_v41_prefill_a8_k{shape.bits}_s{shape.side}_{shape.output_dtype}",
                ),
                precision="a8",
                scratch_buffers=(aq, asc, partial_sk, counter_sk),
            )

        if precision != "a16":
            raise ValueError(f"Unsupported dense prefill precision={precision!r}")

        from b12x.gemm.trellis_linear._v41_prefill_a16 import (
            compile_v41_h128_ingress_bf16_aot,
            compile_v41_prefill_a16_aot,
        )

        ingress_prog = compile_v41_h128_ingress_bf16_aot()
        gemm_prog = compile_v41_prefill_a16_aot(shape.bits, shape.side, out_f32, wo_a_mode=False)
        rot = alloc_aligned_64k((int(max_rows), k), torch.bfloat16, dev)

        def launch_a16(rows: int, bank_idx: int) -> None:
            use_64, sw = _select_prefill_policy(k, n, rows, wo_a_mode=False)
            ingress_prog.launch(bindings.x, bindings.suh, rot, scalars=(rows, k, limit))
            gemm_prog.launch(
                rot, bindings.payload_banks[bank_idx], bindings.svh, bindings.output,
                partial_sk, counter_sk,
                scalars=(rows, k, n, sms, limit, use_64, sw),
            )

        return DensePrefillLaunchPlan(
            launch=launch_a16,
            launch_names=(
                "neon_v41_h128_ingress_bf16",
                f"neon_v41_prefill_a16_k{shape.bits}_s{shape.side}_{shape.output_dtype}",
            ),
            precision="a16",
            scratch_buffers=(rot, partial_sk, counter_sk),
        )


def create_adapter(ctx: AdapterContext) -> NeonDuelCAdapter:
    return NeonDuelCAdapter(ctx)
