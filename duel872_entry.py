"""Neon XHigh (agy) Round 2 Entrant Adapter for Duel #872 (Wide Input Rotation).

Engine wiring & Round 2 kernel architecture:
1. Upgraded ``WideInput`` (``b12x/gemm/trellis_linear/_wide_input.py``):
   - Arch-tuned zero-SMEM, zero-barrier warp-shuffle ``trellis_input_mix``:
     8-stripe 128-bit ``v4_u32`` (32B aligned sectors) for tiny rows, 4-stripe 64-bit
     ``v2_u32`` (2 FFMA shuffles) for medium rows, SM121 128B coalesced half-row for
     ``R=4096 m=64``, and 256B-coalesced streaming with ``st.global.cs`` for ``m > 64``.
   - Ultra-low-latency zero-SMEM zero-barrier ``wide_block1w_kernel`` for ``R=2048``
     eager decode (``m <= 4``), 100% 32B sector-coalesced 0-bank-conflict ``wide_cta8_sec_kernel``
     for decode/live, and 0-conflict 4-stripe ``wide_stripe4_kernel`` for prefill (``m > 64``).
2. Upgraded ``WideDualInput`` & ``WideNormInput`` (``b12x/gemm/trellis_linear/_wide_norm_input.py``):
   - Strict predecessor contract: claims ``predecessor_fusion="rms_norm"`` ONLY when
     ``group.predecessor_kind == "rms_norm"`` (never on ``qwen4_add_post_norm``).
   - Single-pass ``WideDualInput`` (``dual_block1w`` / ``dual_cta8_sec`` / ``dual_stripe4``)
     co-producing ``routed_mixed_out`` with zero extra reads and zero extra rounding.
   - Single-pass ``WideNormInput`` (``norm_cta8_sec`` / ``norm_stripe4`` with ``st.global.cs``
     on ``norm_out``/``routed_mixed`` for prefill, and 1-row/2-row fast F32-Newton ``1536/512``)
     using exact 48-bit double-word RMSNorm whenever co-producing ``routed_mixed_out``.
3. Shared-ingress K6 / K8 (live-graph ready) / A8 with shared contiguous scratch reuse:
   - Reuses a single contiguous ``out32_flat`` / ``partial_flat`` / ``k8_scratch_flat`` across
     sequential matrices within a group to slash L2 working-set pressure (up to 3x smaller
     scratch footprint on ``kda_qkv`` and 2x smaller on ``dense_mlp`` / ``shared_mlp`` / ``gdn_qkv_z``).
"""
from __future__ import annotations

import sys
from typing import Any, Callable

_jh = sys.modules.get("__main__")
if _jh is None or not hasattr(_jh, "EntrantAdapter"):
    import judge_harness as _jh

AdapterContext = _jh.AdapterContext
CODEBOOK_FOR_BITS = _jh.CODEBOOK_FOR_BITS
DefaultV9SharedAdapter = _jh.DefaultV9SharedAdapter
EntrantAdapter = _jh.EntrantAdapter
FUSED_K8_MAX_ROWS = _jh.FUSED_K8_MAX_ROWS
GroupBindings = _jh.GroupBindings
GroupLaunchPlan = _jh.GroupLaunchPlan
GroupSpec = _jh.GroupSpec
RoutedMixPlan = _jh.RoutedMixPlan
signs_byte_equal = _jh.signs_byte_equal


class NeonWideAdapter(DefaultV9SharedAdapter):
    """Round 2 Neon XHigh adapter combining sector-coalesced wide kernels, strict norm fusion, and shared scratch."""

    def replaced_wide_programs(self) -> set[str]:
        return {
            "wide_in_k2048_r2048_bf16",
            "wide_in_k2048_r2048_f16",
            "wide_in_k4096_r4096_bf16",
            "wide_in_k1536_r512_bf16",
            "wide_mix_k2048_r2048",
            "wide_mix_k4096_r4096",
            "wide_a8_in_k2048_r2048_q4k6",
            "wide_a8_in_k4096_r4096_plain8",
            "wide_a8_in_k1536_r512_plain8",
            "wide_fused_k8_qwen_2048x512_r2048",
            "wide_fused_k8_glmf_4096x2048_r4096",
            "wide_fused_k8_glmf_4096x2048_r4096_live",
            "wide_fused_k8_glmf_1536x8192_r512",
            "wide_a8_h128_qwen_k6_2048x512_r2048",
            "wide_a8_h128_glmf_k8_4096x2048_r4096",
            "wide_a8_h128_glmf_k8_1536x8192_r512",
        }

    def extra_aot_programs(self, arch: str) -> list[tuple[str, Callable[[], Any]]]:
        from b12x.gemm.trellis_linear._wide_fused_k8 import compile_trellis_linear_fused_prerot_aot
        from b12x.gemm.trellis_linear._wide_norm_input import (
            compile_wide_input_dual_aot,
            compile_wide_norm_input_aot,
        )

        return [
            # Dual-output wide input (no norm: full H_R + routed_mixed_out)
            ("wide_dual_bf16_k2048_r2048", lambda: compile_wide_input_dual_aot(
                features=2048, rotation=2048, epilogue="bf16", max_rows=4096, block_scales=True)),
            ("wide_dual_bf16_k2048_r2048_live", lambda: compile_wide_input_dual_aot(
                features=2048, rotation=2048, epilogue="bf16", max_rows=64, block_scales=False, live_rows=True)),
            ("wide_dual_bf16_k4096_r4096", lambda: compile_wide_input_dual_aot(
                features=4096, rotation=4096, epilogue="bf16", max_rows=4096, block_scales=True)),
            ("wide_dual_bf16_k4096_r4096_live", lambda: compile_wide_input_dual_aot(
                features=4096, rotation=4096, epilogue="bf16", max_rows=64, block_scales=False, live_rows=True)),
            ("wide_dual_a8_k2048_r2048", lambda: compile_wide_input_dual_aot(
                features=2048, rotation=2048, epilogue="a8", max_rows=4096)),
            ("wide_dual_a8_k4096_r4096", lambda: compile_wide_input_dual_aot(
                features=4096, rotation=4096, epilogue="a8", max_rows=4096)),
            # Fused RMSNorm + wide rotation (BF16 & A8, solo & dual, live & non-live)
            ("wide_norm_bf16_k2048_r2048", lambda: compile_wide_norm_input_aot(
                features=2048, rotation=2048, epilogue="bf16", max_rows=4096, block_scales=True, emit_routed_mix=False)),
            ("wide_norm_bf16_k2048_r2048_live", lambda: compile_wide_norm_input_aot(
                features=2048, rotation=2048, epilogue="bf16", max_rows=64, block_scales=False,
                emit_routed_mix=False, live_rows=True)),
            ("wide_norm_bf16_k4096_r4096", lambda: compile_wide_norm_input_aot(
                features=4096, rotation=4096, epilogue="bf16", max_rows=4096, block_scales=True, emit_routed_mix=False)),
            ("wide_norm_dual_bf16_k4096_r4096", lambda: compile_wide_norm_input_aot(
                features=4096, rotation=4096, epilogue="bf16", max_rows=4096, block_scales=True, emit_routed_mix=True)),
            ("wide_norm_bf16_k4096_r4096_live", lambda: compile_wide_norm_input_aot(
                features=4096, rotation=4096, epilogue="bf16", max_rows=64, block_scales=False,
                emit_routed_mix=False, live_rows=True)),
            ("wide_norm_dual_bf16_k4096_r4096_live", lambda: compile_wide_norm_input_aot(
                features=4096, rotation=4096, epilogue="bf16", max_rows=64, block_scales=False,
                emit_routed_mix=True, live_rows=True)),
            ("wide_norm_bf16_k1536_r512", lambda: compile_wide_norm_input_aot(
                features=1536, rotation=512, epilogue="bf16", max_rows=4096, block_scales=True)),
            ("wide_norm_bf16_k1536_r512_live", lambda: compile_wide_norm_input_aot(
                features=1536, rotation=512, epilogue="bf16", max_rows=64, block_scales=False, live_rows=True)),
            ("wide_norm_a8_k4096_r4096", lambda: compile_wide_norm_input_aot(
                features=4096, rotation=4096, epilogue="a8", max_rows=4096, emit_routed_mix=False)),
            ("wide_norm_dual_a8_k4096_r4096", lambda: compile_wide_norm_input_aot(
                features=4096, rotation=4096, epilogue="a8", max_rows=4096, emit_routed_mix=True)),
            ("wide_norm_a8_k1536_r512", lambda: compile_wide_norm_input_aot(
                features=1536, rotation=512, epilogue="a8", max_rows=4096)),
            # Pre-rotated shared-ingress K8 decode + fused egress (non-live & live, bf16 & f32)
            ("fused_prerot_k8_qwen_2048x512", lambda: compile_trellis_linear_fused_prerot_aot(
                input_features=2048, output_features=512, bits=8, codebook="fitq_plain8",
                sharded_side=1, max_rows=FUSED_K8_MAX_ROWS, output_dtype="bf16")),
            ("fused_prerot_k8_qwen_2048x512_live", lambda: compile_trellis_linear_fused_prerot_aot(
                input_features=2048, output_features=512, bits=8, codebook="fitq_plain8",
                sharded_side=1, max_rows=64, output_dtype="bf16", live_rows=True)),
            ("fused_prerot_k8_qwen_2048x248320_f32", lambda: compile_trellis_linear_fused_prerot_aot(
                input_features=2048, output_features=248320, bits=8, codebook="fitq_plain8",
                sharded_side=1, max_rows=FUSED_K8_MAX_ROWS, output_dtype="f32")),
            ("fused_prerot_k8_glmf_4096x2048", lambda: compile_trellis_linear_fused_prerot_aot(
                input_features=4096, output_features=2048, bits=8, codebook="fitq_plain8",
                sharded_side=1, max_rows=FUSED_K8_MAX_ROWS, output_dtype="bf16")),
            ("fused_prerot_k8_glmf_4096x2048_live", lambda: compile_trellis_linear_fused_prerot_aot(
                input_features=4096, output_features=2048, bits=8, codebook="fitq_plain8",
                sharded_side=1, max_rows=64, output_dtype="bf16", live_rows=True)),
            ("fused_prerot_k8_glmf_4096x8192", lambda: compile_trellis_linear_fused_prerot_aot(
                input_features=4096, output_features=8192, bits=8, codebook="fitq_plain8",
                sharded_side=1, max_rows=FUSED_K8_MAX_ROWS, output_dtype="bf16")),
            ("fused_prerot_k8_glmf_1536x8192", lambda: compile_trellis_linear_fused_prerot_aot(
                input_features=1536, output_features=8192, bits=8, codebook="fitq_plain8",
                sharded_side=1, max_rows=FUSED_K8_MAX_ROWS, output_dtype="bf16")),
            ("fused_prerot_k8_glmf_1536x8192_live", lambda: compile_trellis_linear_fused_prerot_aot(
                input_features=1536, output_features=8192, bits=8, codebook="fitq_plain8",
                sharded_side=1, max_rows=64, output_dtype="bf16", live_rows=True)),
            ("fused_prerot_k8_glmf_4096x154880_f32", lambda: compile_trellis_linear_fused_prerot_aot(
                input_features=4096, output_features=154880, bits=8, codebook="fitq_plain8",
                sharded_side=1, max_rows=FUSED_K8_MAX_ROWS, output_dtype="f32")),
        ]

    def build_group_plan(
        self,
        group: GroupSpec,
        bits: int,
        mode: str,
        max_rows: int,
        bindings: GroupBindings,
    ) -> GroupLaunchPlan:
        import torch
        from b12x.gemm.trellis_linear._fitq_a8 import fitq_a8_scratch_bytes
        from b12x.gemm.trellis_linear._wide_fused_k8 import compile_trellis_linear_fused_prerot_aot
        from b12x.gemm.trellis_linear._wide_norm_input import (
            compile_wide_input_dual_aot,
            compile_wide_norm_input_aot,
        )
        from b12x.integration.cuteafd import trellis_linear as tl, trellis_transform as tt

        codebook = CODEBOOK_FOR_BITS[bits]
        dev = bindings.x.device
        k = group.k
        rot = group.rotation
        limit = bindings.cta_limit
        n_mats = len(group.matrices)
        use_live = bindings.live_rows_ptr is not None

        # Partition matrices strictly by exact stored suh bytes (Gate 5).
        sign_groups: list[int] = []
        rep_indices: list[int] = []
        for j in range(n_mats):
            found = -1
            for cls_id, rep_j in enumerate(rep_indices):
                if signs_byte_equal(bindings.suhs[j], bindings.suhs[rep_j]):
                    found = cls_id
                    break
            if found < 0:
                found = len(rep_indices)
                rep_indices.append(j)
            sign_groups.append(found)

        # Strict predecessor-fusion contract: ONLY fuse RMSNorm when group.predecessor_kind == "rms_norm".
        use_norm = (
            group.predecessor_kind == "rms_norm"
            and bindings.x_pre is not None
            and bindings.norm_weight is not None
            and bindings.norm_weight.dtype == torch.bfloat16
            and (k, rot) in ((2048, 2048), (4096, 4096), (1536, 512))
        )
        want_routed = (
            group.can_provide_routed_mix
            and bindings.routed_mixed_out is not None
            and bindings.routed_suh is not None
            and k == rot
            and rot in (2048, 4096)
        )
        routed_matches_cls0 = want_routed and signs_byte_equal(bindings.routed_suh, bindings.suhs[rep_indices[0]])
        if use_live and want_routed and not routed_matches_cls0:
            want_routed = False

        scratches: list[Any] = []
        launch_names: list[str] = []
        removed_launches: list[str] = []
        if use_norm:
            removed_launches.append("predecessor_rms_norm")
        if routed_matches_cls0:
            removed_launches.append("routed_mix")

        # Resolve norm_out target buffer when fusing RMSNorm.
        norm_out_buf = bindings.norm_out
        if use_norm and norm_out_buf is None:
            norm_out_buf = torch.empty((max_rows, k), dtype=torch.bfloat16, device=dev)
            scratches.append(norm_out_buf)
        write_norm_out = bool(
            bindings.requires_unrotated_normed
            or len(rep_indices) > 1
            or (want_routed and not routed_matches_cls0)
        )

        # Optional fallback routed_mix program if routed_suh differs from class 0 suh (Gate 5).
        fallback_rmix_prog = None
        if want_routed and not routed_matches_cls0:
            fallback_rmix_prog = tt.compile_trellis_input_mix_aot(
                features=k, rotation=rot, max_rows=max(4096, max_rows)
            )

        # ------------------------------------------------------------------ #
        # Mode 1: Prefill INT8 (shared wide A8 ingress + single shared out32)
        # ------------------------------------------------------------------ #
        if mode == "prefill_int8":
            a8_cap = max(4096, max_rows)
            a8_bufs: dict[int, Any] = {}
            actions: list[tuple[str, Any]] = []
            emitted_cls: set[int] = set()
            max_n = max(m.n for m in group.matrices)
            out32_flat = torch.empty(max_rows * max_n, dtype=torch.float32, device=dev)
            scratches.append(out32_flat)

            for j, m in enumerate(group.matrices):
                cls_id = sign_groups[j]
                if cls_id not in a8_bufs:
                    a8_buf = torch.empty(fitq_a8_scratch_bytes(a8_cap, k), dtype=torch.uint8, device=dev)
                    scratches.append(a8_buf)
                    a8_bufs[cls_id] = a8_buf
                a8_buf = a8_bufs[cls_id]

                if cls_id not in emitted_cls:
                    emitted_cls.add(cls_id)
                    if cls_id == 0 and use_norm:
                        prog_in = compile_wide_norm_input_aot(
                            features=k, rotation=rot, epilogue="a8", eps=bindings.norm_eps,
                            max_rows=a8_cap, emit_routed_mix=routed_matches_cls0,
                            write_norm_out=write_norm_out,
                        )
                        actions.append(("norm_a8", (j, prog_in, a8_buf, routed_matches_cls0)))
                        tag = "wide_norm_dual_a8" if routed_matches_cls0 else "wide_norm_a8"
                        launch_names.append(f"{tag}_r{rot}(cls0:{m.name})")
                    elif cls_id == 0 and routed_matches_cls0:
                        prog_in = compile_wide_input_dual_aot(
                            features=k, rotation=rot, epilogue="a8", max_rows=a8_cap,
                        )
                        actions.append(("dual_a8", (j, prog_in, a8_buf)))
                        launch_names.append(f"wide_dual_a8_r{rot}(cls0:{m.name})")
                    else:
                        prog_in = tl.compile_trellis_input_a8_aot(
                            features=k, codebook=codebook, max_rows=a8_cap, rotation=rot,
                        )
                        src_x = norm_out_buf if use_norm else bindings.x
                        actions.append(("plain_a8", (j, prog_in, src_x, a8_buf)))
                        launch_names.append(f"trellis_input_a8_r{rot}(cls{cls_id}:{m.name})")
                else:
                    removed_launches.append(f"shared_a8_ingress({m.name})")

                core = tl.compile_trellis_linear_a8_prequant_aot(
                    input_features=m.k, output_features=m.n, bits=bits, codebook=codebook,
                    sharded_side=1, max_rows=a8_cap, input_dtype="bf16",
                )
                egress = tt.compile_trellis_output_aot(
                    features=m.n, output_dtype=m.output_dtype, max_rows=a8_cap,
                )
                out32 = out32_flat[:max_rows * m.n].view(max_rows, m.n)
                actions.append(("core_a8", (j, core, egress, a8_buf, out32)))
                launch_names.extend([f"trellis_linear_a8_prequant({m.name})", f"trellis_output({m.name})"])

            if fallback_rmix_prog is not None:
                rmix_src = norm_out_buf if use_norm else bindings.x
                actions.append(("fallback_rmix", (fallback_rmix_prog, rmix_src)))
                launch_names.append(f"trellis_input_mix_fallback_r{rot}")

            def launch_a8(rows: int, bank_idx: int) -> None:
                bank = bindings.payload_banks[bank_idx]
                for kind, payload in actions:
                    if kind == "norm_a8":
                        j, prog_in, a8_buf, is_dual = payload
                        if is_dual:
                            prog_in.launch(
                                bindings.x_pre, bindings.norm_weight, bindings.suhs[j],
                                a8_buf, norm_out_buf, bindings.routed_mixed_out,
                                scalars=(rows, limit),
                            )
                        else:
                            prog_in.launch(
                                bindings.x_pre, bindings.norm_weight, bindings.suhs[j],
                                a8_buf, norm_out_buf, scalars=(rows, limit),
                            )
                    elif kind == "dual_a8":
                        j, prog_in, a8_buf = payload
                        prog_in.launch(
                            bindings.x, bindings.suhs[j], a8_buf, bindings.routed_mixed_out,
                            scalars=(rows, limit),
                        )
                    elif kind == "plain_a8":
                        j, prog_in, src_x, a8_buf = payload
                        prog_in.launch(src_x, bindings.suhs[j], a8_buf, scalars=(rows, limit))
                    elif kind == "core_a8":
                        j, core, egress, a8_buf, out32 = payload
                        core.launch(bank[j], a8_buf, out32.flatten(), scalars=(rows, limit))
                        egress.launch(out32, bindings.svhs[j], bindings.outputs[j], scalars=(rows, limit))
                    else:
                        prog_rmix, rmix_src = payload
                        prog_rmix.launch(
                            rmix_src, bindings.routed_suh, bindings.routed_mixed_out,
                            scalars=(rows, limit),
                        )

            return GroupLaunchPlan(
                launch=launch_a8,
                launch_names=tuple(launch_names),
                removed_launches=tuple(removed_launches),
                provides_routed_mix=want_routed,
                predecessor_fusion="rms_norm" if use_norm else None,
                has_extra_rounding=False,
                scratch_buffers=tuple(scratches),
            )

        # ------------------------------------------------------------------ #
        # Mode 2: Decode K8 (shared wide ingress + single shared K8 scratch)
        # ------------------------------------------------------------------ #
        if mode == "decode" and bits == 8:
            ing_cap = 64 if use_live else 4096
            fused_cap = 64 if use_live else FUSED_K8_MAX_ROWS
            rot_bufs: dict[int, tuple[Any, Any]] = {}
            actions_k8: list[tuple[str, Any]] = []
            emitted_cls_k8: set[int] = set()

            k8_progs = [
                compile_trellis_linear_fused_prerot_aot(
                    input_features=m.k, output_features=m.n, bits=8, codebook=codebook,
                    sharded_side=1, max_rows=fused_cap, input_dtype="bf16",
                    output_dtype=m.output_dtype, live_rows=use_live,
                )
                for m in group.matrices
            ]
            max_k8_scratch = max(p.scratch["scratch"](fused_cap) for p in k8_progs)
            k8_scratch_flat = torch.empty(max_k8_scratch, dtype=torch.uint8, device=dev)
            scratches.append(k8_scratch_flat)

            for j, m in enumerate(group.matrices):
                cls_id = sign_groups[j]
                if cls_id not in rot_bufs:
                    rot_t = torch.empty((max_rows, k), dtype=torch.bfloat16, device=dev)
                    blk_t = torch.ones(k // 128, dtype=torch.float16, device=dev)
                    scratches.extend([rot_t, blk_t])
                    rot_bufs[cls_id] = (rot_t, blk_t)
                rot_t, blk_t = rot_bufs[cls_id]

                if cls_id not in emitted_cls_k8:
                    emitted_cls_k8.add(cls_id)
                    if cls_id == 0 and use_norm:
                        prog_in = compile_wide_norm_input_aot(
                            features=k, rotation=rot, epilogue="bf16", eps=bindings.norm_eps,
                            max_rows=ing_cap, block_scales=False,
                            emit_routed_mix=routed_matches_cls0, write_norm_out=write_norm_out,
                            live_rows=use_live,
                        )
                        actions_k8.append(("norm_bf16", (j, prog_in, rot_t, blk_t, routed_matches_cls0)))
                        tag = "wide_norm_dual_bf16" if routed_matches_cls0 else "wide_norm_bf16"
                        launch_names.append(f"{tag}_r{rot}{'_live' if use_live else ''}(cls0:{m.name})")
                    elif cls_id == 0 and routed_matches_cls0:
                        prog_in = compile_wide_input_dual_aot(
                            features=k, rotation=rot, epilogue="bf16", max_rows=ing_cap,
                            block_scales=False, live_rows=use_live,
                        )
                        actions_k8.append(("dual_bf16", (j, prog_in, rot_t, blk_t)))
                        launch_names.append(f"wide_dual_bf16_r{rot}{'_live' if use_live else ''}(cls0:{m.name})")
                    else:
                        prog_in = tt.compile_trellis_input_aot(
                            features=k, max_rows=ing_cap, output_dtype="bf16",
                            rotation=rot, live_rows=use_live,
                        )
                        src_x = norm_out_buf if use_norm else bindings.x
                        actions_k8.append(("plain_bf16", (j, prog_in, src_x, rot_t, blk_t)))
                        launch_names.append(f"trellis_input_r{rot}{'_live' if use_live else ''}(cls{cls_id}:{m.name})")
                else:
                    removed_launches.append(f"shared_k8_ingress({m.name})")

                p = k8_progs[j]
                s = k8_scratch_flat[:p.scratch["scratch"](fused_cap)]
                actions_k8.append(("prerot_k8", (j, p, rot_t, s)))
                launch_names.append(f"trellis_linear_fused_prerot{'_live' if use_live else ''}({m.name})")

            if fallback_rmix_prog is not None:
                rmix_src = norm_out_buf if use_norm else bindings.x
                actions_k8.append(("fallback_rmix", (fallback_rmix_prog, rmix_src)))
                launch_names.append(f"trellis_input_mix_fallback_r{rot}")

            def launch_k8(rows: int, bank_idx: int) -> None:
                bank = bindings.payload_banks[bank_idx]
                for kind, payload in actions_k8:
                    if kind == "norm_bf16":
                        j, prog_in, rot_t, blk_t, is_dual = payload
                        if is_dual:
                            if use_live:
                                prog_in.launch(
                                    bindings.x_pre, bindings.norm_weight, bindings.suhs[j],
                                    rot_t, blk_t, norm_out_buf, bindings.routed_mixed_out,
                                    bindings.live_rows_ptr, scalars=(rows, limit),
                                )
                            else:
                                prog_in.launch(
                                    bindings.x_pre, bindings.norm_weight, bindings.suhs[j],
                                    rot_t, blk_t, norm_out_buf, bindings.routed_mixed_out,
                                    scalars=(rows, limit),
                                )
                        else:
                            if use_live:
                                prog_in.launch(
                                    bindings.x_pre, bindings.norm_weight, bindings.suhs[j],
                                    rot_t, blk_t, norm_out_buf, bindings.live_rows_ptr,
                                    scalars=(rows, limit),
                                )
                            else:
                                prog_in.launch(
                                    bindings.x_pre, bindings.norm_weight, bindings.suhs[j],
                                    rot_t, blk_t, norm_out_buf, scalars=(rows, limit),
                                )
                    elif kind == "dual_bf16":
                        j, prog_in, rot_t, blk_t = payload
                        if use_live:
                            prog_in.launch(
                                bindings.x, bindings.suhs[j], rot_t, blk_t, bindings.routed_mixed_out,
                                bindings.live_rows_ptr, scalars=(rows, limit),
                            )
                        else:
                            prog_in.launch(
                                bindings.x, bindings.suhs[j], rot_t, blk_t, bindings.routed_mixed_out,
                                scalars=(rows, limit),
                            )
                    elif kind == "plain_bf16":
                        j, prog_in, src_x, rot_t, blk_t = payload
                        if use_live:
                            prog_in.launch(
                                src_x, bindings.suhs[j], rot_t, blk_t, bindings.live_rows_ptr,
                                scalars=(rows, limit),
                            )
                        else:
                            prog_in.launch(src_x, bindings.suhs[j], rot_t, blk_t, scalars=(rows, limit))
                    elif kind == "prerot_k8":
                        j, p, rot_t, s = payload
                        if use_live:
                            p.launch(
                                rot_t, bank[j], bindings.svhs[j], s, bindings.outputs[j].flatten(),
                                bindings.live_rows_ptr, scalars=(rows, limit),
                            )
                        else:
                            p.launch(
                                rot_t, bank[j], bindings.svhs[j], s, bindings.outputs[j].flatten(),
                                scalars=(rows, limit),
                            )
                    else:
                        prog_rmix, rmix_src = payload
                        prog_rmix.launch(
                            rmix_src, bindings.routed_suh, bindings.routed_mixed_out,
                            scalars=(rows, limit),
                        )

            return GroupLaunchPlan(
                launch=launch_k8,
                launch_names=tuple(launch_names),
                removed_launches=tuple(removed_launches),
                provides_routed_mix=want_routed,
                predecessor_fusion="rms_norm" if use_norm else None,
                has_extra_rounding=False,
                scratch_buffers=tuple(scratches),
            )

        # ------------------------------------------------------------------ #
        # Mode 3: Decode K6 or Prefill Exact (shared partial_flat & out32_flat)
        # ------------------------------------------------------------------ #
        cap = max(4096, max_rows)
        rotated_bufs: dict[int, tuple[Any, Any, Any]] = {}
        actions_exact: list[tuple[str, Any]] = []
        emitted_cls_ex: set[int] = set()
        max_part = max(max_rows * ((m.k + 1023) // 1024) * m.n for m in group.matrices)
        max_out = max(max_rows * m.n for m in group.matrices)
        partial_flat = torch.empty(max_part, dtype=torch.float32, device=dev)
        out32_flat = torch.empty(max_out, dtype=torch.float32, device=dev)
        scratches.extend([partial_flat, out32_flat])

        for j, m in enumerate(group.matrices):
            cls_id = sign_groups[j]
            if cls_id not in rotated_bufs:
                rot_t = torch.empty((max_rows, k), dtype=torch.bfloat16, device=dev)
                blk_t = torch.ones(k // 128, dtype=torch.float16, device=dev)
                tbl_t = torch.tensor([rot_t.data_ptr()], dtype=torch.int64, device=dev)
                scratches.extend([rot_t, blk_t])
                rotated_bufs[cls_id] = (rot_t, blk_t, tbl_t)
            rot_t, blk_t, tbl_t = rotated_bufs[cls_id]

            if cls_id not in emitted_cls_ex:
                emitted_cls_ex.add(cls_id)
                if cls_id == 0 and use_norm:
                    prog_in = compile_wide_norm_input_aot(
                        features=k, rotation=rot, epilogue="bf16", eps=bindings.norm_eps,
                        max_rows=cap, block_scales=True, emit_routed_mix=routed_matches_cls0,
                        write_norm_out=write_norm_out,
                    )
                    actions_exact.append(("norm_bf16", (j, prog_in, rot_t, blk_t, routed_matches_cls0)))
                    tag = "wide_norm_dual_bf16" if routed_matches_cls0 else "wide_norm_bf16"
                    launch_names.append(f"{tag}_r{rot}(cls0:{m.name})")
                elif cls_id == 0 and routed_matches_cls0:
                    prog_in = compile_wide_input_dual_aot(
                        features=k, rotation=rot, epilogue="bf16", max_rows=cap, block_scales=True,
                    )
                    actions_exact.append(("dual_bf16", (j, prog_in, rot_t, blk_t)))
                    launch_names.append(f"wide_dual_bf16_r{rot}(cls0:{m.name})")
                else:
                    prog_in = tt.compile_trellis_input_aot(
                        features=k, max_rows=cap, output_dtype="bf16", rotation=rot,
                    )
                    src_x = norm_out_buf if use_norm else bindings.x
                    actions_exact.append(("plain_bf16", (j, prog_in, src_x, rot_t, blk_t)))
                    launch_names.append(f"trellis_input_r{rot}(cls{cls_id}:{m.name})")
            else:
                removed_launches.append(f"shared_ingress({m.name})")

            core = tl.compile_trellis_linear_aot(
                input_features=m.k, output_features=m.n, bits=bits, codebook=codebook,
                sharded_side=1, rotation_count=1, max_rows=cap, input_dtype="bf16",
            )
            egress = tt.compile_trellis_output_aot(
                features=m.n, output_dtype=m.output_dtype, max_rows=cap,
            )
            partial = partial_flat[:max_rows * ((m.k + 1023) // 1024) * m.n]
            out32 = out32_flat[:max_rows * m.n].view(max_rows, m.n)
            actions_exact.append(("core_egress", (j, core, egress, tbl_t, blk_t, partial, out32)))
            launch_names.extend([f"trellis_linear({m.name})", f"trellis_output({m.name})"])

        if fallback_rmix_prog is not None:
            rmix_src = norm_out_buf if use_norm else bindings.x
            actions_exact.append(("fallback_rmix", (fallback_rmix_prog, rmix_src)))
            launch_names.append(f"trellis_input_mix_fallback_r{rot}")

        def launch_exact(rows: int, bank_idx: int) -> None:
            bank = bindings.payload_banks[bank_idx]
            for kind, payload in actions_exact:
                if kind == "norm_bf16":
                    j, prog_in, rot_t, blk_t, is_dual = payload
                    if is_dual:
                        prog_in.launch(
                            bindings.x_pre, bindings.norm_weight, bindings.suhs[j],
                            rot_t, blk_t, norm_out_buf, bindings.routed_mixed_out,
                            scalars=(rows, limit),
                        )
                    else:
                        prog_in.launch(
                            bindings.x_pre, bindings.norm_weight, bindings.suhs[j],
                            rot_t, blk_t, norm_out_buf, scalars=(rows, limit),
                        )
                elif kind == "dual_bf16":
                    j, prog_in, rot_t, blk_t = payload
                    prog_in.launch(
                        bindings.x, bindings.suhs[j], rot_t, blk_t, bindings.routed_mixed_out,
                        scalars=(rows, limit),
                    )
                elif kind == "plain_bf16":
                    j, prog_in, src_x, rot_t, blk_t = payload
                    prog_in.launch(src_x, bindings.suhs[j], rot_t, blk_t, scalars=(rows, limit))
                elif kind == "core_egress":
                    j, core, egress, tbl_t, blk_t, partial, out32 = payload
                    core.launch(tbl_t, bank[j], blk_t, partial, out32.flatten(), scalars=(rows, 0, limit))
                    egress.launch(out32, bindings.svhs[j], bindings.outputs[j], scalars=(rows, limit))
                else:
                    prog_rmix, rmix_src = payload
                    prog_rmix.launch(
                        rmix_src, bindings.routed_suh, bindings.routed_mixed_out,
                        scalars=(rows, limit),
                    )

        return GroupLaunchPlan(
            launch=launch_exact,
            launch_names=tuple(launch_names),
            removed_launches=tuple(removed_launches),
            provides_routed_mix=want_routed,
            predecessor_fusion="rms_norm" if use_norm else None,
            has_extra_rounding=False,
            scratch_buffers=tuple(scratches),
        )

    def build_routed_mix_plan(
        self,
        features: int,
        rotation: int,
        max_rows: int,
        x_banks: list[Any],
        suh_banks: list[Any],
        out_banks: list[Any],
        cta_limit: int,
    ) -> RoutedMixPlan:
        from b12x.integration.cuteafd import trellis_transform as tt

        prog = tt.compile_trellis_input_mix_aot(
            features=features, rotation=rotation, max_rows=max(4096, max_rows)
        )
        return RoutedMixPlan(
            launch=lambda rows, bank_idx: prog.launch(
                x_banks[bank_idx], suh_banks[bank_idx], out_banks[bank_idx], scalars=(rows, cta_limit)
            ),
            launch_names=(f"neon_trellis_input_mix_k{features}_r{rotation}",),
        )


def create_adapter(ctx: AdapterContext) -> EntrantAdapter:
    return NeonWideAdapter(ctx)
