# CuteAFD GQA decode: row splits and verify-burst coalescing

Contract of the i8-KV decode and speculative-verify attention programs of Muse
Spark, Inkling 2 Small/Mini and dense Qwen 3.8. Everything here is opt-in at
export time; with the split options left at their defaults (`max_splits=1`,
`split_chunk=0`) the programs, scratch sizes and ABIs are unchanged.

## What the kernels do

- **Row splits.** A row with `keys` visible keys (`position + 1`, clamped to
  `window` for sliding-window layers) is scanned by
  `n = clamp(ceil(keys / split_chunk), 1, max_splits)` CTAs per KV head
  (`row_split_count`). Key tile `t` (64 keys for Muse and Inkling 2; 32 keys
  for dense Qwen) belongs to split `t % n`. A one-split row writes BF16 output
  directly (bitwise equal to the unsplit single-scan program). A multi-split
  row writes a normalized FP32 partial and a natural-log LSE per split;
  `MimoRowSplitMerge` (Inkling: `InklingSplitMerge`) reduces them in split
  order.
- **Verify-burst coalescing.** Consecutive rows of one sequence share a CTA,
  reading each key tile once, when they lie in one aligned position block
  (Muse: 8 rows when `group <= 8`, disabled for `window <= 1024` single-split
  SWA; Inkling 2 global: 8 rows when `group <= 6`, local `window > 1024`: 2
  rows when `group <= 8`; dense Qwen: 4 rows for 27B `group == 6`, 8 rows for
  9B `group <= 4`), have equal split counts, share the same page table (or
  same SWA ring and window-start 64-key tile) and are adjacent in the launch.

`n` and the coalescing block boundaries depend only on the row's own position
and compile-time constants (plus `device_sm_count` for Inkling 2 global). Which
rows actually share a CTA depends on which neighbours are present in the launch
and never changes a row's bits: output and every split's LSE are bit-identical
for a row decoded alone and inside any verify burst
(`tests/integration/test_duel4_gqa_swa_i8.py`).

## Programs and options

| Program | Option | Kernel |
|---|---|---|
| `compile_attention_aot(kind="full", route="decode")` (Muse) | `max_splits`, `split_chunk` | coalescing + per-row splits |
| `compile_attention_aot(kind="swa", route="decode")` (Muse) | `max_splits`, `split_chunk` | coalescing + splits when `ceil(window / split_chunk) >= 2`, else single-split warp-verify (`max_chunk_tokens=1` for `window <= 1024`) |
| `compile_qwen_dense_full_gqa_aot(max_rows <= 64)` | `max_splits`, `split_chunk` | coalescing + per-row splits (i8), tiled + splits (other formats) |
| `compile_inkling2_attention_aot(kind="global", route="decode")` | `max_splits`, `split_chunk` (existing) | coalescing + per-row splits (64B-contiguous SMEM staging, KV layout unchanged) |
| `compile_inkling2_attention_aot(kind="local", route="decode")` | none | base tiled single-row kernel for `window <= 1024` (production local `window=1024` stays on base); coalesced warp-verify for `window > 1024` |

Measured policy on SM120 (RTX PRO 6000, 188 SMs):
- Muse full and SWA decode: `max_splits=32, split_chunk=1024` (Muse SWA
  `window=2048` automatically clamps compiled `max_splits` to
  `ceil(2048 / 1024) = 2`).
- Dense Qwen 3.8 decode (`max_rows <= 64`): `max_splits=32, split_chunk=512`.
- Inkling 2 global decode: `max_splits=32, split_chunk=512` (unchanged; retains
  its runtime `device_sm_count` cap in `inkling2_attention.py`).

`max_splits` is a compile constant for Muse and dense Qwen: pick it per target
build. Because Inkling 2 global derives its cap from `device_sm_count`, SM120
and SM121 bits differ for long rows while each architecture maintains strict
bitwise `spec == decode` internally.

## Launch scalar `splits` (Muse full decode, dense Qwen)

Under row splits (`split_chunk > 0`), the runtime `splits` scalar is the
**grid depth**: the number of split CTAs launched per `(row, KV head)`. The
caller must pass at least the largest `row_split_count` among the launch's
rows, computed on the host from the rows' positions with the program's
`max_splits` and `split_chunk` (both exported in program geometry). Passing
`0`, or any value outside `1..max_splits`, uses `max_splits` (safe for CUDA
graph capture).

Grid depth never changes a row's bits. A row whose `row_split_count` exceeds
the launched grid depth is written as **`NaN`** (fail-closed, never silently
truncated).

Muse SWA decode takes no `splits` scalar: its grid depth is
`min(max_splits, ceil(window / split_chunk))`, fixed at compile time and
reported in geometry as `max_splits` (e.g. `2` for `window=2048,
split_chunk=1024`).

## Scratch

With `max_splits=1`, Muse keeps its 1 KiB placeholder scratch
(`attention_scratch_bytes` returns `1024`). Split programs need
`attention_scratch_bytes` (Muse) or `full_attention_scratch_bytes` (dense Qwen)
for the launch's live row capacity:

```
partials  FP32 [rows, max_splits, heads, head_dim]   at offset 0
lse       FP32 [rows, max_splits, heads]             at align_1024(sizeof partials)
```

`rows` in the LSE byte offset is the launch's **live** row count, so scratch
must be one contiguous capacity-sized buffer:

- **Muse Spark** (`heads=128, head_dim=64, max_splits=32`):
  `1,048,576 + 16,384 = 1,064,960 B` (`~1.02 MiB` per row; size by the decode
  lane row capacity, **not** the program's `max_rows=4096` which would take
  `~4.16 GiB`).
- **Dense Qwen 3.8 27B** (`heads=24, head_dim=256, max_splits=32`):
  `786,432 + 3,072 = 789,504 B` (`~0.753 MiB` per row).

Slots of splits a row does not use, and all slots of one-split rows, are left
untouched.

## CuteAFD adoption checklist

A b12x pin bump alone with existing export flags (`max_splits=1,
split_chunk=0`) is ABI-safe and requires no engine change (Inkling 2 global
already uses the updated 64B-contiguous SMEM kernel with unchanged KV record
layout and ABI; Inkling 2 local `window=1024` stays on the base kernel).

To turn per-row splits on in CuteAFD:

1. **Export with `max_splits` / `split_chunk`** for Muse full+SWA decode
   (`max_splits=32, split_chunk=1024`; SWA `window=2048` clamps to 2 splits)
   and dense Qwen decode (`max_rows <= 64`, `max_splits=32, split_chunk=512`),
   and read both values back from exported program geometry.
2. **Allocate dedicated decode-lane scratch on Muse** (`rust/crates/cuteafd-daemon/src/families/muse_spark/device.rs:283` currently borrows the 1 KiB `router_logits` plane as attention scratch): allocate a dedicated contiguous buffer sized by the decode lane's row capacity (`attention_scratch_bytes`, `~1.02 MiB/row` for full decode; `~65 KiB/row` for 2-split SWA `window=2048`). Dense Qwen needs `full_attention_scratch_bytes` (`~0.753 MiB/row`).
3. **Pass split grid depth as `splits`:**
   - Muse (`rust/crates/cuteafd-daemon/src/families/muse_spark/device.rs:304` currently passes literal `Scalar::I32(1)`, which writes `NaN` on every row above `1024` keys once splits are enabled): pass `0` (= `max_splits`) for captured graphs, or the host-side `max(row_split_count)` for eager launches.
   - Dense Qwen (`rust/crates/cuteafd-loader/src/placement/families/qwen3_5.rs:489` requires `max_splits == 1`, and `rust/crates/cuteafd-daemon/src/families/qwen3_5/block.rs:57` asserts `self.splits == 1`): relax both checks to read `max_splits` / `split_chunk` from geometry and pass `0` or the launch's max `row_split_count`.
4. **Muse prefill vs decode parity (>1024 keys):** Muse prefill rejects splits
   (`compile_attention_aot` requires `route == "decode"` for `max_splits > 1`)
   and keeps the single ordered scan, so a prefilled row above one chunk and
   the same row decoded can differ in the last BF16 bits (same as Inkling 2
   global). Verify with an oracle-level check plus SWA `window=2048`.

## Verification gates

- `tests/integration/test_duel4_gqa_swa_i8.py`: strict independent FP64 oracle
  on K1-dequantized records (output & LSE) across short, tile-crossing SWA
  (`history=8252`), production windows (`muse-swa2048`, `inkling2-swa1024`),
  and 128K contexts; K1-vs-BF16 parity; one-split exactness; strict bitwise
  `spec == decode` including LSE and SWA `lo_tile` / split-count boundaries;
  grid-depth independence + shallow-depth `NaN` contract; CUDA graph replay
  under frozen kernel resolution; 64-bit pool offsets past `2^32` bytes.
- `tests/integration/test_duel4_sanitizer.py` (opt-in:
  `B12X_RUN_SANITIZER=1 pytest -m slow`): `compute-sanitizer` `memcheck`,
  `racecheck`, and `synccheck`.
- `benchmarks/duel4_gqa_swa_i8.py`: interleaved timing harness and CPU AOT
  export resource census (`sm_120` & `sm_121`).
