"""Cell builders: one compiled arm per (path, code, variant, shape), with its bitwise reference."""
from __future__ import annotations

import torch

from . import data
from .harness import Case, compile_timed, cute_tensor, stream


def _dev(x: torch.Tensor, device: str) -> torch.Tensor:
    return x.to(device).contiguous()


_DENSE_B: dict = {}


def build_dense(kind: str, variant: str, n: int, k: int, rows: int, *, seed: int = 1036, check: bool = True,
                smem_pad: int = 1, device: str = "cuda", sms: int = 188) -> Case:
    import cutlass

    from .dense import LaneDecode

    kern = LaneDecode(k, n, kind, variant, smem_pad=smem_pad)
    active, route = kern.bucket(rows)
    gen = torch.Generator().manual_seed(seed)
    tiles, u = data.tiles_for_variant(kind, variant, n, k, gen)
    srow = data.random_srow(n, gen)
    payload = torch.cat([data.dense_outer_order(tiles).flatten(), srow.view(torch.int32)])
    x_int = data.int_acts(rows, k, gen)
    x = _dev(x_int.to(torch.bfloat16), device)
    inputs = torch.tensor([x.data_ptr()], dtype=torch.int64, device=device)
    scales = torch.ones(k // 128, dtype=torch.float16, device=device)
    partial = torch.zeros((rows, kern.splits, n), dtype=torch.float32, device=device)
    out = torch.zeros((rows, n), dtype=torch.float32, device=device)
    pay = _dev(payload, device)
    args = (
        cute_tensor(inputs, cutlass.Int64), cute_tensor(pay, cutlass.Uint32), cute_tensor(scales, cutlass.Float16),
        cute_tensor(partial.flatten(), cutlass.Float32), cute_tensor(out.flatten(), cutlass.Float32),
        cutlass.Int32(rows), cutlass.Int32(4 * sms), stream(),
    )
    compiled, secs = compile_timed(kern.run, *args, active, route)
    want = None
    if check:
        key = (kind, variant != "mc" if kind != "plain8" else variant == "mc", n, k, seed)
        if key not in _DENSE_B:
            for old in [o for o in _DENSE_B if o[0::2] != key[0::2] or o[3] != k]:
                del _DENSE_B[old]
            _DENSE_B[key] = data.fragment_matrix(kind, variant, tiles, u)
        want = data.reference(x_int, _DENSE_B[key], data.engine_scale(kind, srow))
    case = Case(f"dense/{kind}/{variant}/{n}x{k}/r{rows}", compiled, args, out, want, compile_s=secs)
    case.weight = (1, pay, cutlass.Uint32, False)
    case.keep = (x, inputs, scales, partial, pay)
    case.meta = {"active": active, "route": list(route), "weight_bytes": int(tiles.numel() * 4)}
    return case


# ------------------------------------------------------------------------------------------------- routed / prefill
def _variant_tiles(kind: str, fv: str, experts: int, n: int, k: int, gen: torch.Generator, check: bool, device: str):
    """Per-expert tiles ``[E, K/16, N/16, W]`` in the variant's layout plus (check only) exact fragment matrices."""
    if not check:
        from .frag import TILE_WORDS

        words = experts * (k // 16) * (n // 16) * TILE_WORDS[kind]
        t = torch.randint(-(1 << 31), (1 << 31) - 1, (words,), dtype=torch.int32, device=device)
        return t, None
    tiles, mats = [], []
    for _ in range(experts):
        t, u = data.tiles_for_variant(kind, fv, n, k, gen)
        tiles.append(t.flatten())
        mats.append(data.fragment_matrix(kind, fv, t, u))
    return _dev(torch.cat(tiles), device), mats


def _act_perm(path: str, variant: str, k: int):
    if path == "a8":
        return None if variant == "c" else data.a8_mc_perm(k)
    return data.a16_perm(k) if variant == "c_ii" else None


def build_routed(kind: str, variant: str, n: int, k: int, blocks: int, valid: int, *, seed: int = 1036,
                 check: bool = True, device: str = "cuda", compiled=None) -> Case:
    import cutlass

    from .routed import RoutedDecode, frag_variant

    fv = frag_variant(variant)
    kern = RoutedDecode(kind, variant)
    gen = torch.Generator().manual_seed(seed)
    w, mats = _variant_tiles(kind, fv, blocks, n, k, gen, check, device)
    srow = torch.rand((blocks, n), generator=gen, dtype=torch.float32) + 0.5
    x_int = torch.zeros((blocks, 8, k), dtype=torch.int64)
    x_int[:, :valid] = data.int_acts(blocks * valid, k, gen).reshape(blocks, valid, k)
    perm = _act_perm("routed", variant, k)
    x_dev = (x_int[..., perm] if perm is not None else x_int).to(torch.float16)
    x = _dev(x_dev, device)
    out = torch.zeros((blocks, 8, n), dtype=torch.float32, device=device)
    # The routed producer binds the code unit into the row-scale table (``_fitq.py``): one FP32 factor per column.
    srow = torch.stack([data.engine_scale(kind, r) for r in srow])
    sr = _dev(srow, device)
    args = (cute_tensor(w, cutlass.Uint32, True), cute_tensor(sr.flatten(), cutlass.Float32, True),
            cute_tensor(x.flatten(), cutlass.Float16, True), cute_tensor(out.flatten(), cutlass.Float32, True),
            cutlass.Int32(n), cutlass.Int32(k), cutlass.Int32(valid), cutlass.Int32(blocks), stream())
    secs = 0.0
    if compiled is None:
        compiled, secs = compile_timed(kern.run, *args)
    want = None
    if check:
        want = torch.zeros((blocks, valid, n), dtype=torch.float32)
        for b in range(blocks):
            want[b] = data.reference(x_int[b, :valid], mats[b], srow[b])
    case = Case(f"routed/{kind}/{variant}/{n}x{k}/b{blocks}v{valid}", compiled, args, out, want,
                view=lambda o: o[:, :valid], compile_s=secs)
    case.keep = (w, sr, x)
    case.weight = (0, w, cutlass.Uint32, True)
    case.meta = {"weight_bytes": int(w.numel() * 4)}
    return case


def prefill_geometry(tokens: int, experts: int, topk: int) -> tuple[int, int, int]:
    """Uniform routing: ``(rows per expert, route blocks per expert, occupied M16 blocks per tile)``."""
    rows_e = -(-tokens * topk // experts)
    bpe = -(-rows_e // 64)
    active = 4 if bpe > 1 else -(-rows_e // 16)
    return rows_e, bpe, active


def build_prefill(kind: str, variant: str, n: int, k: int, experts: int, rows_e: int, bpe: int, active: int, *,
                  a8: bool = False, seed: int = 1036, check: bool = True, device: str = "cuda",
                  compiled=None) -> Case:
    import cutlass

    from .prefill import Prefill
    from .routed import frag_variant

    fv = frag_variant(variant)
    kern = Prefill(kind, variant, active, a8)
    gen = torch.Generator().manual_seed(seed)
    w, mats = _variant_tiles(kind, fv, experts, n, k, gen, check, device)
    srow = torch.rand((experts, n), generator=gen, dtype=torch.float32) + 0.5
    rows_pad = 64 * bpe
    x_int = torch.zeros((experts, rows_pad, k), dtype=torch.int64)
    for e in range(experts):
        for rb in range(bpe):
            live = min(16 * active, rows_e - 64 * rb)
            if live > 0:
                x_int[e, 64 * rb:64 * rb + live] = data.int_acts(live, k, gen)
    perm = _act_perm("a8" if a8 else "a16", variant, k)
    xp = x_int[..., perm] if perm is not None else x_int
    if a8:
        slots = torch.zeros((experts, rows_pad, k // 128, 256), dtype=torch.uint8)
        slots[..., :128] = xp.reshape(experts, rows_pad, k // 128, 128).to(torch.int8).view(torch.uint8)
        slots[..., 128:132] = torch.tensor([1.0], dtype=torch.float32).view(torch.uint8)
        x = _dev(slots, device)
        xt = cute_tensor(x.flatten(), cutlass.Uint8, True)
    else:
        x = _dev(xp.to(torch.float16), device)
        xt = cute_tensor(x.flatten(), cutlass.Float16, True)
    out = torch.zeros((experts, rows_pad, n), dtype=torch.float32, device=device)
    # The routed producer binds the code unit into the row-scale table (``_fitq.py``): one FP32 factor per column.
    srow = torch.stack([data.engine_scale(kind, r) for r in srow])
    sr = _dev(srow, device)
    args = (cute_tensor(w, cutlass.Uint32, True), cute_tensor(sr.flatten(), cutlass.Float32, True), xt,
            cute_tensor(out.flatten(), cutlass.Float32, True), cutlass.Int32(n), cutlass.Int32(k),
            cutlass.Int32(rows_e), cutlass.Int32(bpe), cutlass.Int32(experts), stream())
    secs = 0.0
    if compiled is None:
        compiled, secs = compile_timed(kern.run, *args)
    want, view = None, None
    if check:
        idx = torch.cat([torch.arange(64 * rb, 64 * rb + 16 * active) for rb in range(bpe)])
        want = torch.stack([data.reference(x_int[e, idx], mats[e], srow[e])
                            for e in range(experts)])
        view = lambda o: o[:, idx.to(o.device)]
    case = Case(f"{'a8' if a8 else 'prefill'}/{kind}/{variant}/{n}x{k}/e{experts}r{rows_e}a{active}", compiled, args,
                out, want, view=view, compile_s=secs)
    case.keep = (w, sr, x)
    case.weight = (0, w, cutlass.Uint32, True)
    case.meta = {"weight_bytes": int(w.numel() * 4)}
    return case
