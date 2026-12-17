"""PeerSwarm Duel #898-B (Neon XHigh, Round 2) Entry Adapter — Adaptive SM120 MUL1 Decode."""
from __future__ import annotations

from common import (
    AdapterContext,
    DenseBindings,
    DenseLaunchPlan,
    DenseShapeSpec,
    DuelBAdapter,
    V41_DENSE_BY_ID,
    V41_DENSE_SHAPES,
)


def _alloc_aligned_64k(numel: int, dtype, device, *, zero: bool = False):
    import torch

    elem_bytes = torch.empty((), dtype=dtype).element_size()
    pad_elems = 65536 // elem_bytes
    backing = (
        torch.zeros(numel + pad_elems, dtype=dtype, device=device)
        if zero
        else torch.empty(numel + pad_elems, dtype=dtype, device=device)
    )
    misalign = backing.data_ptr() % 65536
    shift_elems = ((65536 - misalign) % 65536) // elem_bytes
    view = backing[shift_elems : shift_elems + numel]
    assert view.data_ptr() % 65536 == 0
    return backing, view


# Static per-shape policy table (never depends on live rows!):
# shape_id -> (splits, k_granularity, pre_rot_thresh, par_red_thresh, mma_mode)
SHAPE_POLICY: dict[str, tuple[int, int, int, int, str]] = {
    "v41_head":                  (1,  128, 2,  64, "bf16_f32"),
    "v41_head_tp2":              (2,  128, 0,  64, "f16_f16_k128"),
    "v41_indexer_q_b":           (10, 128, 32, 4,  "f16_f16_k128"),
    "v41_q_a_k5":                (16, 64,  16, 4,  "f16_f16_k128"),
    "v41_kv_k5":                 (40, 128, 64, 2,  "f16_f16_k128"),
    "v41_q_b_k5":                (1,  128, 2,  64, "f16_f16_k128"),
    "v41_o_a_slice_k5":          (32, 128, 32, 2,  "f16_f16_k128"),
    "v41_o_b_k5":                (8,  128, 2,  1,  "f16_f16_k128"),
    "v41_shared_gate_up_k5":     (20, 128, 8,  1,  "f16_f16_k128"),
    "v41_shared_gate_up_tp2_k5": (40, 128, 32, 2,  "f16_f16_k128"),
    "v41_shared_down_k5":        (9,  128, 8,  2,  "f16_f16_k128"),
    "v41_shared_down_tp2_k5":    (9,  128, 32, 4,  "f16_f16_k128"),
    "v41_mtp_main_proj_k4":      (8,  128, 4,  1,  "f16_f16_k128"),
    "v41_mtp_q_a_k4":            (16, 64,  16, 4,  "f16_f16_k128"),
    "v41_mtp_kv_k4":             (40, 128, 64, 2,  "f16_f16_k128"),
    "v41_mtp_q_b_k4":            (1,  128, 2,  64, "f16_f16_k128"),
    "v41_mtp_o_a_slice_k4":      (32, 128, 32, 2,  "f16_f16_k128"),
    "v41_mtp_o_b_k4":            (8,  128, 2,  1,  "f16_f16_k128"),
    "v41_mtp_shared_gate_up_k4": (20, 128, 8,  1,  "f16_f16_k128"),
    "v41_mtp_shared_down_k4":    (9,  128, 8,  2,  "f16_f16_k128"),
    "v41_mtp_main_proj_k3":      (8,  128, 4,  1,  "f16_f16_k128"),
    "v41_mtp_q_a_k3":            (20, 128, 16, 2,  "f16_f16_k128"),
    "v41_mtp_kv_k3":             (40, 128, 64, 2,  "f16_f16_k128"),
    "v41_mtp_q_b_k3":            (1,  128, 2,  64, "f16_f16_k128"),
    "v41_mtp_o_a_slice_k3":      (32, 128, 32, 2,  "f16_f16_k128"),
    "v41_mtp_o_b_k3":            (8,  128, 2,  1,  "f16_f16_k128"),
    "v41_mtp_shared_gate_up_k3": (20, 128, 8,  1,  "f16_f16_k128"),
    "v41_mtp_shared_down_k3":    (9,  128, 8,  2,  "f16_f16_k128"),
}


def _policy_for_shape(shape: DenseShapeSpec):
    return SHAPE_POLICY.get(shape.shape_id, (None, 128, None, None, "f16_f16_k128"))


class NeonDuelBAdapter(DuelBAdapter):
    """Adaptive SM120 MUL1 dense decode (K=3/4/5/6, FP16-K128/K64, coalesced partial stores, coop multi-row reduce)."""

    def extra_aot_programs(self, arch: str):
        if arch != "sm120":
            return []
        from b12x.integration.cuteafd.v41_mul1_decode import compile_v41_mul1_fused_aot

        progs = []
        for sh in V41_DENSE_SHAPES:
            sp, kg, prt, rth, mm = _policy_for_shape(sh)
            progs.append((
                f"v41_fused_{sh.shape_id}_exact",
                lambda s=sh, sp=sp, kg=kg, prt=prt, rth=rth, mm=mm: compile_v41_mul1_fused_aot(
                    input_features=s.k,
                    output_features=s.n,
                    bits=s.bits,
                    sharded_side=s.side,
                    output_dtype=s.output_dtype,
                    max_rows=64,
                    live_rows=False,
                    n_warps_lo=8,
                    n_warps_hi=8,
                    nw_switch=0,
                    splits=sp,
                    use_v2=False,
                    pre_rot_thresh=prt,
                    par_red_thresh=rth,
                    mma_mode=mm,
                    red_1w_thresh=999999,
                    k_granularity=kg,
                ),
            ))
        live_audit_ids = (
            "v41_q_a_k5",
            "v41_o_a_slice_k5",
            "v41_q_b_k5",
            "v41_shared_down_tp2_k5",
            "v41_mtp_main_proj_k4",
            "v41_mtp_q_a_k3",
            "v41_mtp_q_b_k3",
            "v41_head_tp2",
        )
        for sid in live_audit_ids:
            sh = V41_DENSE_BY_ID[sid]
            sp, kg, prt, rth, mm = _policy_for_shape(sh)
            progs.append((
                f"v41_fused_{sh.shape_id}_live",
                lambda s=sh, sp=sp, kg=kg, prt=prt, rth=rth, mm=mm: compile_v41_mul1_fused_aot(
                    input_features=s.k,
                    output_features=s.n,
                    bits=s.bits,
                    sharded_side=s.side,
                    output_dtype=s.output_dtype,
                    max_rows=64,
                    live_rows=True,
                    n_warps_lo=8,
                    n_warps_hi=8,
                    nw_switch=0,
                    splits=sp,
                    use_v2=False,
                    pre_rot_thresh=prt,
                    par_red_thresh=rth,
                    mma_mode=mm,
                    red_1w_thresh=999999,
                    k_granularity=kg,
                ),
            ))
        return progs

    def build_dense_plan(
        self,
        shape: DenseShapeSpec,
        max_rows: int,
        live_rows: bool,
        bindings: DenseBindings,
    ) -> DenseLaunchPlan:
        import torch
        from b12x.gemm.trellis_linear._v41_mul1_fused import (
            default_par_red_thresh,
            default_pre_rot_thresh,
            default_v41_splits,
            v41_fused_counter_ints,
            v41_fused_partial_floats,
            v41_fused_xrot_elems,
        )
        from b12x.integration.cuteafd.v41_mul1_decode import compile_v41_mul1_fused_aot

        dev = bindings.x.device
        cap = 64
        limit = bindings.cta_limit
        sp_cfg, kg, prt_cfg, rth_cfg, mm = _policy_for_shape(shape)
        splits = (
            default_v41_splits(shape.k, shape.n, shape.bits, shape.side)
            if sp_cfg is None
            else int(sp_cfg)
        )
        prt = default_pre_rot_thresh(shape.n) if prt_cfg is None else int(prt_cfg)
        rth = default_par_red_thresh(shape.n, splits) if rth_cfg is None else int(rth_cfg)

        prog = compile_v41_mul1_fused_aot(
            input_features=shape.k,
            output_features=shape.n,
            bits=shape.bits,
            sharded_side=shape.side,
            output_dtype=shape.output_dtype,
            max_rows=cap,
            live_rows=live_rows,
            n_warps_lo=8,
            n_warps_hi=8,
            nw_switch=0,
            splits=splits,
            use_v2=False,
            pre_rot_thresh=prt,
            par_red_thresh=rth,
            mma_mode=mm,
            red_1w_thresh=999999,
            k_granularity=kg,
        )

        xrot_elems = v41_fused_xrot_elems(cap, shape.k, prt)
        partial_elems = v41_fused_partial_floats(cap, shape.n, splits, 8, 8)
        counter_elems = v41_fused_counter_ints(shape.n, splits, 8, 8, 1)
        xrot_dt = torch.float16 if mm != "bf16_f32" else torch.bfloat16
        xr_backing, x_rot = _alloc_aligned_64k(xrot_elems, xrot_dt, dev, zero=False)
        p_backing, partial = _alloc_aligned_64k(partial_elems, torch.float32, dev, zero=False)
        c_backing, counters = _alloc_aligned_64k(counter_elems, torch.int32, dev, zero=True)
        scratches = (xr_backing, x_rot, p_backing, partial, c_backing, counters)

        def launch(rows: int, bank_idx: int) -> None:
            payload = bindings.payload_banks[bank_idx]
            if live_rows:
                prog.launch(
                    bindings.x,
                    bindings.suh,
                    x_rot,
                    payload,
                    bindings.svh,
                    partial,
                    counters,
                    bindings.output,
                    bindings.live_rows_ptr,
                    scalars=(rows, limit),
                )
            else:
                prog.launch(
                    bindings.x,
                    bindings.suh,
                    x_rot,
                    payload,
                    bindings.svh,
                    partial,
                    counters,
                    bindings.output,
                    scalars=(rows, limit),
                )

        suffix = "_live" if live_rows else ""
        return DenseLaunchPlan(
            launch=launch,
            launch_names=(f"v41_mul1_fused_{shape.shape_id}_s{splits}{suffix}",),
            scratch_buffers=scratches,
            neighbour_fusion=None,
            writes_unrotated_norm_out=False,
        )


def create_adapter(ctx: AdapterContext) -> DuelBAdapter:
    return NeonDuelBAdapter(ctx)
