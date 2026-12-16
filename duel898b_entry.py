"""PeerSwarm Duel #898-B (Neon XHigh) Entry Adapter — Hybrid N64/N128 Fused SM120 MUL1 Decode."""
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
# shape_id -> (n_warps_lo, n_warps_hi, nw_switch, splits, use_v2, pre_rot_thresh, par_red_thresh)
SHAPE_POLICY: dict[str, tuple[int, int, int, int, bool, int, int]] = {
    "v41_head":                  (8, 8, 0, 1,  False, 2,  64),
    "v41_head_tp2":              (8, 8, 0, 2,  False, 0,  64),
    "v41_indexer_q_b":           (8, 8, 0, 10, False, 64, 1),
    "v41_q_a_k5":                (8, 8, 0, 20, False, 16, 1),
    "v41_kv_k5":                 (8, 8, 0, 40, False, 64, 1),
    "v41_q_b_k5":                (8, 8, 0, 1,  False, 2,  64),
    "v41_o_a_slice_k5":          (8, 8, 0, 32, False, 32, 1),
    "v41_o_b_k5":                (8, 8, 0, 8,  False, 2,  1),
    "v41_shared_gate_up_k5":     (8, 8, 0, 20, False, 8,  1),
    "v41_shared_gate_up_tp2_k5": (8, 8, 0, 40, False, 64, 1),
    "v41_shared_down_k5":        (8, 8, 0, 9,  False, 8,  1),
    "v41_shared_down_tp2_k5":    (8, 8, 0, 9,  False, 64, 1),
    "v41_mtp_main_proj_k4":      (8, 8, 0, 8,  False, 4,  1),
    "v41_mtp_q_a_k4":            (8, 8, 0, 20, False, 16, 1),
    "v41_mtp_kv_k4":             (8, 8, 0, 40, False, 64, 1),
    "v41_mtp_q_b_k4":            (8, 8, 0, 1,  False, 2,  64),
    "v41_mtp_o_a_slice_k4":      (8, 8, 0, 32, False, 32, 1),
    "v41_mtp_o_b_k4":            (8, 8, 0, 8,  False, 2,  1),
    "v41_mtp_shared_gate_up_k4": (8, 8, 0, 20, False, 8,  1),
    "v41_mtp_shared_down_k4":    (8, 8, 0, 9,  False, 8,  1),
    "v41_mtp_main_proj_k3":      (8, 8, 0, 8,  False, 4,  1),
    "v41_mtp_q_a_k3":            (8, 8, 0, 20, False, 16, 1),
    "v41_mtp_kv_k3":             (8, 8, 0, 40, False, 64, 1),
    "v41_mtp_q_b_k3":            (8, 8, 0, 1,  False, 2,  64),
    "v41_mtp_o_a_slice_k3":      (8, 8, 0, 32, False, 32, 1),
    "v41_mtp_o_b_k3":            (8, 8, 0, 8,  False, 2,  1),
    "v41_mtp_shared_gate_up_k3": (8, 8, 0, 20, False, 8,  1),
    "v41_mtp_shared_down_k3":    (8, 8, 0, 9,  False, 8,  1),
}


def _policy_for_shape(shape: DenseShapeSpec):
    return SHAPE_POLICY.get(shape.shape_id, (8, 8, 0, None, False, None, None))


class NeonDuelBAdapter(DuelBAdapter):
    """Hybrid N64/N128 fused SM120 MUL1 decode (K=3/4/5/6, pure raw speed, zero neighbour credit)."""

    def extra_aot_programs(self, arch: str):
        if arch != "sm120":
            return []
        from b12x.integration.cuteafd.v41_mul1_decode import compile_v41_mul1_fused_aot

        progs = []
        for sh in V41_DENSE_SHAPES:
            nw_lo, nw_hi, nws, sp, v2, prt, rth = _policy_for_shape(sh)
            progs.append((
                f"v41_fused_{sh.shape_id}_exact",
                lambda s=sh, nw_lo=nw_lo, nw_hi=nw_hi, nws=nws, sp=sp, v2=v2, prt=prt, rth=rth: compile_v41_mul1_fused_aot(
                    input_features=s.k,
                    output_features=s.n,
                    bits=s.bits,
                    sharded_side=s.side,
                    output_dtype=s.output_dtype,
                    max_rows=64,
                    live_rows=False,
                    n_warps_lo=nw_lo,
                    n_warps_hi=nw_hi,
                    nw_switch=nws,
                    splits=sp,
                    use_v2=v2,
                    pre_rot_thresh=prt,
                    par_red_thresh=rth,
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
            nw_lo, nw_hi, nws, sp, v2, prt, rth = _policy_for_shape(sh)
            progs.append((
                f"v41_fused_{sh.shape_id}_live",
                lambda s=sh, nw_lo=nw_lo, nw_hi=nw_hi, nws=nws, sp=sp, v2=v2, prt=prt, rth=rth: compile_v41_mul1_fused_aot(
                    input_features=s.k,
                    output_features=s.n,
                    bits=s.bits,
                    sharded_side=s.side,
                    output_dtype=s.output_dtype,
                    max_rows=64,
                    live_rows=True,
                    n_warps_lo=nw_lo,
                    n_warps_hi=nw_hi,
                    nw_switch=nws,
                    splits=sp,
                    use_v2=v2,
                    pre_rot_thresh=prt,
                    par_red_thresh=rth,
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
        nw_lo, nw_hi, nws, sp_cfg, v2_cfg, prt_cfg, rth_cfg = _policy_for_shape(shape)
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
            n_warps_lo=nw_lo,
            n_warps_hi=nw_hi,
            nw_switch=nws,
            splits=splits,
            use_v2=v2_cfg,
            pre_rot_thresh=prt,
            par_red_thresh=rth,
        )

        xrot_elems = v41_fused_xrot_elems(cap, shape.k, prt)
        partial_elems = v41_fused_partial_floats(cap, shape.n, splits, nw_lo, nw_hi)
        counter_elems = v41_fused_counter_ints(shape.n, splits, nw_lo, nw_hi)
        xr_backing, x_rot = _alloc_aligned_64k(xrot_elems, torch.bfloat16, dev, zero=False)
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
