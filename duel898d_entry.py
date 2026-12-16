"""Duel #898 — Duel D (Round 1) Neon XHigh adapter entry point.

Dispatches Mia DeepSeek-V4.1-Flash routed MUL1 K=2.5 (bits=25) & K=3 (bits=3)
exact decode (1..64 rows) on BOTH SM120 (RTX PRO 6000) and SM121 (GB10 Spark)
to our dedicated persistent inline-route-pack kernel in
`b12x/moe/_shared/kernels/w4a16/v41_mul1_decode.py`, leaving every existing
b12x kernel and cubin 100% byte-identical.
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
    """Neon XHigh Duel D adapter (SM120 + SM121 persistent MUL1 K2.5/K3 decode)."""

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

        def _bind(fix: RoutedFixture):
            return bind_v41_mul1_decode(plan, fix)

        def _make_bufs(device, sms):
            del sms
            return make_v41_mul1_decode_buffers(plan, device)

        def _run(x, topk_weights, topk_ids, bound, buffers, live_rows_ptr=None):
            return run_v41_mul1_decode(
                x, topk_weights, topk_ids, bound, buffers, live_rows_ptr=live_rows_ptr
            )

        k = plan.kernel
        desc = (
            f"neon_v41_mul1_v4_{self.ctx.arch}_bm{k.block_m}_sk{k.fc1_split_k}_"
            f"{'1k' if k.in_kernel_sum else '2k'}_"
            f"n{k.fc1_tile_n}x{k.fc2_tile_n}_st{k.stages_t0}x{k.stages_t1}_"
            f"c{k.ctas_per_sm}_r{k.rot_splits}_g{k.batch_blocks}"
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
