"""Duel #898 — Duel D (Round 2) Neon XHigh adapter entry point.

Dispatches Mia DeepSeek-V4.1-Flash routed MUL1 K=2.5 (bits=25) & K=3 (bits=3)
exact decode (1..64 rows) to dedicated architecture-specialized persistent kernels
while leaving every existing b12x kernel and cubin 100% byte-identical:

- SM120 (RTX PRO 6000): `V41Mul1N128K64Kernel` (`b12x/moe/_shared/kernels/w4a16/v41_mul1_n128_k64.py`)
  with (tile_n=128, K64, 4wN x 1wK) + bitwise-identical low-M (tile_n=64, K64),
  zero-HFMA2 algebraic MUL1 decode, 128B cache-line aligned B loads, zero-fold
  no-sync epilogue, fc1_split_k=2 on TP2 (ks outer / nt inner), wave-aware c3
  throttling, and 2-kernel PDL `fitq_syav_topk_sum`.
- SM121 (GB10 Spark): `V41Mul1PersistentDecodeKernel` (`b12x/moe/_shared/kernels/w4a16/v41_mul1_decode.py`)
  with (tile_n=64, K128, 2wN x 2wK), 6-stage g1 / 4-stage g2 cp.async ring,
  fc1_split_k=4 single-expert DRAM locality waves, ctas_per_sm=2 (tp2/tp3) or 3 (tp6),
  and 2-kernel PDL `fitq_syav_topk_sum`.
"""

from __future__ import annotations

from common import (
    AdapterContext,
    DuelDAdapter,
    RoutedDecodePlan,
    RoutedFixture,
    RoutedLayoutSpec,
)


class NeonDuelDAdapter(DuelDAdapter):
    """Neon XHigh Duel D R2 adapter (SM120 N128-K64 + SM121 N64-K128 persistent decode)."""

    def supports_live_rows(self) -> bool:
        return False

    def compile_decode_plan(
        self,
        layout: RoutedLayoutSpec,
        max_rows: int,
        *,
        live_rows: bool = False,
        tier0_num_experts: int,
        tier1_num_experts: int,
        route_num_experts: int,
    ) -> RoutedDecodePlan:
        if live_rows:
            raise NotImplementedError("NeonDuelDAdapter targets exact decode (scored track)")

        from b12x.moe._shared.kernels.w4a16.v41_mul1_decode import (
            bind_v41_mul1_decode,
            compile_v41_mul1_decode,
            make_v41_mul1_decode_buffers,
            run_v41_mul1_decode,
        )

        if self.ctx.arch == "sm120":
            from b12x.moe._shared.kernels.w4a16.v41_mul1_n128_k64 import (
                compile_v41_mul1_n128_k64,
                make_v41_mul1_n128_k64_buffers,
            )

            plan = compile_v41_mul1_n128_k64(
                arch=self.ctx.arch,
                sms=self.ctx.sms,
                max_rows=max_rows,
                hidden_size=layout.hidden,
                intermediate_size=layout.intermediate,
                top_k=layout.top_k,
                output_dtype=layout.output_dtype,
                swiglu_limit=layout.swiglu_limit,
                tier0_num_experts=tier0_num_experts,
                tier1_num_experts=tier1_num_experts,
                route_num_experts=route_num_experts,
            )

            def _make_bufs(device, sms):
                del sms
                return make_v41_mul1_n128_k64_buffers(plan, device)

            k = plan.kernel
            desc = (
                f"neon_r2_n128k64_{self.ctx.arch}_bm{k.block_m}_sk{k.fc1_split_k}_"
                f"{'1k' if k.in_kernel_sum else '2k'}_st{k.stages_t0}x{k.stages_t1}_"
                f"sl{k.stages_low}_c{k.ctas_per_sm}_c3t{int(k.wave_c3_throttle)}"
            )
        else:
            plan = compile_v41_mul1_decode(
                arch=self.ctx.arch,
                sms=self.ctx.sms,
                max_rows=max_rows,
                hidden_size=layout.hidden,
                intermediate_size=layout.intermediate,
                top_k=layout.top_k,
                output_dtype=layout.output_dtype,
                swiglu_limit=layout.swiglu_limit,
                tier0_num_experts=tier0_num_experts,
                tier1_num_experts=tier1_num_experts,
                route_num_experts=route_num_experts,
            )

            def _make_bufs(device, sms):
                del sms
                return make_v41_mul1_decode_buffers(plan, device)

            k = plan.kernel
            desc = (
                f"neon_r2_n64k128_{self.ctx.arch}_bm{k.block_m}_sk{k.fc1_split_k}_"
                f"{'1k' if k.in_kernel_sum else '2k'}_st{k.stages_t0}x{k.stages_t1}_"
                f"g2s{k.g2_stages_cap}_c{k.ctas_per_sm}"
            )

        def _bind(fix: RoutedFixture):
            return bind_v41_mul1_decode(plan, fix)

        def _run(x, topk_weights, topk_ids, bound, buffers, live_rows_ptr=None):
            return run_v41_mul1_decode(
                x, topk_weights, topk_ids, bound, buffers, live_rows_ptr=live_rows_ptr
            )

        arts = [("core", plan.compiled_core)]
        if plan.topk_sum is not None:
            arts.append(("sum", plan.topk_sum.compiled))
        return RoutedDecodePlan(
            mode="exact",
            description=desc,
            bind_fn=_bind,
            make_buffers_fn=_make_bufs,
            run_fn=_run,
            launch_obj=None,
            aot_artifacts=tuple(arts),
        )


def create_adapter(ctx: AdapterContext) -> DuelDAdapter:
    return NeonDuelDAdapter(ctx)
