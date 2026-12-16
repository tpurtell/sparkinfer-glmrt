"""Duel #898 Wave 2 — Duel C (Neon XHigh Round 2) Entrant Adapter.

SM120-specialized 8-slice fused ``wo_a`` (TMA-B 1-wave decode ``1..128`` + M-chunked
L2-hot prefill) and ``BM=256x128`` zero-bubble cross-stage pipelined + single-launch
hybrid Data-Parallel / Stream-K dense MUL1 prefill (Track 1 A16 + Track 2 A8) engine.
Zero spills (``STACK=0, LOCAL=0, LDL/STL=0``) across all 25 custom programs; leaves
all frozen-base SM120 non-V4.1 and ALL SM121 programs 100% SHA-256 byte-identical.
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
# Fixed L2-resident M-chunk sizes for wo_a prefill:
# - A16 rot_chunk (chunk=768): [8, 768, 4096] BF16 = 48 MiB (+ 21 MiB weights = 69 MiB << 128 MiB L2!),
#   and 3 * 64 = 192 tiles (188 DP + 4 SK capped at 24 CTAs = 98% zero-partial DP!)
# - A8  aq_chunk  (chunk=1024): [8, 1024, 4096] INT8 = 32 MiB (+ 21 MiB weights = 53 MiB << 128 MiB L2!),
#   and 8 * 64 = 512 tiles (376 DP + 136 SK = 73% zero-partial DP!)
WO_A_A16_CHUNK_ROWS = 768
WO_A_A8_CHUNK_ROWS = 1024

# Unique (bits, side, out_f32) combinations across all 25 non-wo_a V41_SHAPES:
_V41_DENSE_SPECS_UNIQUE: tuple[tuple[int, int, bool], ...] = (
    (6, 1, True),   # v41_head, v41_head_tp2
    (6, 1, False),  # v41_indexer_q_b
    (5, 1, False),  # v41_q_a/kv/q_b/o_b/shared_gate_up[_tp2]/shared_down
    (5, 2, False),  # v41_shared_down_tp2
    (4, 1, False),  # MIN MTP K4 (7 shapes)
    (3, 1, False),  # MAX MTP K3 (7 shapes)
)


def _select_prefill_policy(
    k: int, n: int, rows: int, sms: int, wo_a_mode: bool = False, is_a8: bool = False, bits: int = 5,
) -> tuple[int, int]:
    """Return ``(tile_mode, swizzle_cfg)`` for TMA-B prefill (A16 & A8).

    ``tile_mode``:
      - ``0``: ``256x128_sk`` (A16) or ``192x128_sk`` (A8 dense K5/K6)
      - ``1``: ``128x128_sk`` (A8 ``wo_a`` & K3/K4; or ``128..255`` / heavy-pad shapes)
      - ``2``: ``64x128`` (2 CTAs/SM for small ``rows < 128``)
    """
    n128 = 64 if wo_a_mode else (n >> 7)
    if rows < 128:
        return (2, 4)

    if is_a8:
        m192 = (rows + 191) // 192
        pad192_frac = (m192 * 192 - rows) / float(rows)
        t192 = m192 * n128
        if (
            (not wo_a_mode)
            and bits >= 5
            and rows >= 192
            and pad192_frac <= 0.08
            and t192 >= 2 * sms
            and (k >= 4096 or t192 >= 4 * sms)
        ):
            tile_mode = 0
            m_tiles = m192
        else:
            tile_mode = 1
            m_tiles = (rows + 127) >> 7
    else:
        m256 = (rows + 255) >> 8
        pad256_frac = (m256 * 256 - rows) / float(rows)
        t256 = m256 * n128
        m128 = (rows + 127) >> 7
        t128 = m128 * n128
        m64 = (rows + 63) >> 6
        if (
            rows >= 256
            and pad256_frac <= 0.20
            and t256 >= sms
            and (k >= 2304 or wo_a_mode or t256 >= 4 * sms)
        ):
            tile_mode = 0
            m_tiles = m256
        elif t128 < sms and n128 <= 8 and (m64 * n128) <= sms:
            # Very narrow N fitting in <=1 wave of 64x128 (e.g. v41_kv m<=2752): avoids SK partial traffic!
            return (2, -max(1, min(4, n128)))
        else:
            tile_mode = 1
            m_tiles = m128

    if wo_a_mode:
        # Keep each slice's 8 N128 tiles grouped so all M-tiles share slice weights in L2
        return (tile_mode, -8)
    if n128 <= 12:
        return (tile_mode, -max(1, min(4, n128)))
    # Wave-matched N-grouped serpentine swizzle: 1 SM wave covers all m_tiles of g N-tiles
    g = max(4, min(16, sms // max(1, m_tiles)))
    return (tile_mode, -g)


class NeonDuelCAdapter(DefaultDuelCAdapter):
    """Neon XHigh Duel C Round 2 adapter (SM120 RTX PRO 6000)."""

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

            chunk_cap = min(max(int(max_rows), 1), WO_A_A8_CHUNK_ROWS)
            quant_prog = compile_v41_wo_a_quant_a8_aot()
            gemm_prog = compile_v41_prefill_a8_aot(spec.bits, 1, False, wo_a_mode=True)
            # L2-resident M-chunk scratch: <= 32 MiB aq_chunk + <= 1 MiB asc_chunk + <= 23.5 MiB SK partials
            aq_chunk = alloc_aligned_64k((8, chunk_cap, 4096), torch.int8, dev)
            asc_chunk = alloc_aligned_64k((8, 32, chunk_cap), torch.float32, dev)
            partial_sk = (
                alloc_aligned_64k((2 * sms, 128, 128), torch.float32, dev)
                if int(max_rows) >= 128
                else alloc_aligned_64k((1,), torch.float32, dev)
            )
            counter_sk = alloc_aligned_64k((sms,), torch.int32, dev)
            counter_sk.zero_()

            def launch_a8(rows: int, bank_idx: int) -> None:
                ptrs = bindings.payload_ptr_banks[bank_idx]
                m_off = 0
                while m_off < rows:
                    cur = min(chunk_cap, rows - m_off)
                    tile_mode, sw = _select_prefill_policy(
                        4096, 8192, cur, sms, wo_a_mode=True, is_a8=True, bits=spec.bits,
                    )
                    quant_prog.launch(
                        bindings.x, bindings.frequencies, bindings.suh_ptrs, aq_chunk, asc_chunk,
                        scalars=(m_off, cur, limit),
                    )
                    gemm_prog.launch(
                        aq_chunk, asc_chunk, ptrs, bindings.svh_ptrs, bindings.output,
                        partial_sk, counter_sk,
                        scalars=(cur, 4096, 8192, m_off, sms, limit, tile_mode, sw),
                    )
                    m_off += cur

            return WoALaunchPlan(
                launch=launch_a8,
                launch_names=("neon_v41_wo_a_quant_a8", f"neon_v41_wo_a_prefill_a8_k{spec.bits}"),
                precision="a8",
                fuses_inv_rope=True,
                scratch_buffers=(aq_chunk, asc_chunk, partial_sk, counter_sk),
            )

        if precision != "a16":
            raise ValueError(f"Unsupported wo_a precision={precision!r}")

        from b12x.gemm.trellis_linear._v41_prefill_a16 import (
            compile_v41_prefill_a16_aot,
            compile_v41_wo_a_ingress_bf16_aot,
        )

        chunk_cap = min(max(int(max_rows), 1), WO_A_A16_CHUNK_ROWS)
        decode_prog = compile_v41_wo_a_decode_aot(spec.bits, splits=splits)
        # Share rot_chunk & partial/counter between decode (1..128) and M-chunked prefill (>128)!
        # - rot_chunk: [8, min(max_rows, 768), 4096] BF16 (<= 48 MiB vs R1's 256 MiB!)
        # - partial: max(decode m16 64*8*min(r,16)*128, decode m64 ceil(min(r,128)/64)*64*4*64*128,
        #                prefill 2*sms*(256|128)*128 if max_rows > 128) FP32
        rot_chunk = alloc_aligned_64k((8, chunk_cap, 4096), torch.bfloat16, dev)
        dec_m64_tiles = (min(max(int(max_rows), 1), 128) + 63) // 64
        dec_partial_elems = max(
            64 * 8 * min(max(int(max_rows), 1), 16) * 128,
            dec_m64_tiles * 64 * 4 * 64 * 128,
        )
        prefill_partial_elems = (
            (2 * sms * (256 if chunk_cap >= 256 else 128) * 128)
            if int(max_rows) > 128
            else 0
        )
        partial_buf = alloc_aligned_64k((max(dec_partial_elems, prefill_partial_elems),), torch.float32, dev)
        counter_elems = max(dec_m64_tiles * 64, sms if int(max_rows) > 128 else 64)
        counter_buf = alloc_aligned_64k((counter_elems,), torch.int32, dev)
        counter_buf.zero_()

        ingress_prog = None
        prefill_prog = None
        if int(max_rows) > 128:
            ingress_prog = compile_v41_wo_a_ingress_bf16_aot()
            prefill_prog = compile_v41_prefill_a16_aot(spec.bits, 1, False, wo_a_mode=True)

        def launch_a16(rows: int, bank_idx: int) -> None:
            ptrs = bindings.payload_ptr_banks[bank_idx]
            if rows <= 128:
                decode_prog.launch(
                    bindings.x, bindings.frequencies, ptrs,
                    bindings.suh_ptrs, bindings.svh_ptrs, bindings.output,
                    rot_chunk, partial_buf, counter_buf, scalars=(rows, limit),
                )
            else:
                assert ingress_prog is not None and prefill_prog is not None
                m_off = 0
                while m_off < rows:
                    cur = min(chunk_cap, rows - m_off)
                    tile_mode, sw = _select_prefill_policy(
                        4096, 8192, cur, sms, wo_a_mode=True, is_a8=False, bits=spec.bits,
                    )
                    ingress_prog.launch(
                        bindings.x, bindings.frequencies, bindings.suh_ptrs, rot_chunk,
                        scalars=(m_off, cur, limit),
                    )
                    prefill_prog.launch(
                        rot_chunk, ptrs, bindings.svh_ptrs, bindings.output, partial_buf, counter_buf,
                        scalars=(cur, 4096, 8192, m_off, sms, limit, tile_mode, sw),
                    )
                    m_off += cur

        names = [f"neon_v41_wo_a_decode_k{spec.bits}_s{splits}"]
        if prefill_prog is not None:
            names.extend(["neon_v41_wo_a_ingress_bf16", f"neon_v41_wo_a_prefill_a16_k{spec.bits}"])

        return WoALaunchPlan(
            launch=launch_a16,
            launch_names=tuple(names),
            precision="a16",
            fuses_inv_rope=True,
            scratch_buffers=(rot_chunk, partial_buf, counter_buf),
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
            sk_bm = 192 if (shape.bits >= 5 and int(max_rows) >= 192) else 128
            partial_sk = (
                alloc_aligned_64k((2 * sms, sk_bm, 128), torch.float32, dev)
                if int(max_rows) >= 128
                else alloc_aligned_64k((1,), torch.float32, dev)
            )

            def launch_a8(rows: int, bank_idx: int) -> None:
                tile_mode, sw = _select_prefill_policy(k, n, rows, sms, wo_a_mode=False, is_a8=True, bits=shape.bits)
                quant_prog.launch(bindings.x, bindings.suh, aq, asc, scalars=(rows, k, limit))
                gemm_prog.launch(
                    aq, asc, bindings.payload_banks[bank_idx], bindings.svh, bindings.output,
                    partial_sk, counter_sk,
                    scalars=(rows, k, n, 0, sms, limit, tile_mode, sw),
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
        sk_bm_a16 = 256 if int(max_rows) >= 256 else 128
        partial_sk = (
            alloc_aligned_64k((2 * sms, sk_bm_a16, 128), torch.float32, dev)
            if int(max_rows) >= 128
            else alloc_aligned_64k((1,), torch.float32, dev)
        )

        def launch_a16(rows: int, bank_idx: int) -> None:
            tile_mode, sw = _select_prefill_policy(k, n, rows, sms, wo_a_mode=False)
            ingress_prog.launch(bindings.x, bindings.suh, rot, scalars=(rows, k, limit))
            gemm_prog.launch(
                rot, bindings.payload_banks[bank_idx], bindings.svh, bindings.output,
                partial_sk, counter_sk,
                scalars=(rows, k, n, 0, sms, limit, tile_mode, sw),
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
