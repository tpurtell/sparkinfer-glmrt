# CuteAFD GQA decode: row splits and verify-burst coalescing

Contract of the i8-KV decode attention programs of Muse Spark, Inkling 2
Small/Mini and dense Qwen 3.8 after duel #4. Everything here is opt-in at
export time; with the options off the programs and their ABIs are unchanged.

## What the kernels do

- **Row splits.** A row with `keys` visible keys (`position + 1`, at most the
  window) is scanned by `n = clamp(ceil(keys / split_chunk), 1, max_splits)`
  CTAs per KV head (`row_split_count`). Key tile `t` (64 keys; 32 for dense
  Qwen) belongs to split `t % n`. A one-split row writes BF16 output directly.
  A split row writes a normalized FP32 partial and a natural-log LSE per
  split; `MimoRowSplitMerge` (Inkling: `InklingSplitMerge`) reduces them in
  split order.
- **Verify-burst coalescing.** Consecutive rows of one sequence share a CTA,
  reading each key tile once, when they lie in one aligned position block
  (8 rows; 4 for dense Qwen), have equal split counts, the same page table
  (same ring and window-start tile for sliding windows) and are adjacent in
  the launch.

`n` and the block boundaries are functions of the row's own position and of
compile-time constants. Which rows actually share a CTA depends on which
neighbours are present, and never changes a row's bits: output and every
split's LSE are bit-identical for a row decoded alone and inside any burst
(`tests/integration/test_duel4_gqa_swa_i8.py`).

## Programs and options

| Program | Option | Kernel |
|---|---|---|
| `compile_attention_aot(kind="full", route="decode")` (Muse) | `max_splits`, `split_chunk` | coalescing + splits |
| `compile_attention_aot(kind="swa", route="decode")` (Muse) | `max_splits`, `split_chunk` | coalescing + splits when `ceil(window / split_chunk) >= 2`, else the tiled single-row kernel |
| `compile_qwen_dense_full_gqa_aot(max_rows <= 64)` | `max_splits`, `split_chunk` | coalescing + splits (i8), tiled + splits (other formats) |
| `compile_inkling2_attention_aot(kind="global", route="decode")` | `max_splits`, `split_chunk` (existing) | coalescing + splits |
| `compile_inkling2_attention_aot(kind="local")` | none | tiled single-row kernel, unchanged |

Measured policy on SM120 (RTX PRO 6000, 188 SMs): Muse `max_splits=32,
split_chunk=1024` (full and SWA), dense Qwen `32, 512`, Inkling global
`32, 512` (unchanged). `max_splits` is a compile constant: pick it per target
build (the Inkling programs keep their runtime `device_sm_count` cap).

## Launch scalar `splits` (Muse full decode, dense Qwen)

Under row splits `splits` is the **grid depth**: the number of split CTAs
launched per (row, KV head). The caller passes at least the largest
`row_split_count` among the launch's rows, computed on the host from the
rows' positions with the program's `max_splits` and `split_chunk` (both in
the program geometry). `0`, or any value above `max_splits`, means
`max_splits`. Depth never changes a row's bits. A row that needs more splits
than the launched depth is written as NaN.

Muse SWA takes no scalar: its depth is `min(max_splits, ceil(window /
split_chunk))`, fixed at compile time and reported as geometry `max_splits`.

## Scratch

Split programs need `attention_scratch_bytes` / `full_attention_scratch_bytes`
for the launch's row capacity:

```
partials  FP32 [rows, max_splits, heads, head_dim]   at offset 0
lse       FP32 [rows, max_splits, heads]             at align_1024(sizeof partials)
```

`rows` in the offset is the launch's live row count. That is 1.0 MiB per row
for Muse (128 heads, dim 64, 32 splits) and 0.75 MiB per row for dense Qwen
3.8 (24 heads, dim 256). Slots of splits a row does not use, and all slots of
one-split rows, are left untouched.

## What an engine has to change to adopt

1. Export with `max_splits` / `split_chunk`; read both back from geometry.
2. Size the scratch operand from the program's scratch function.
3. Pass the grid depth as `splits` (dense Qwen passes 1 today and asserts it).
4. Muse prefill keeps the single ordered scan, so a prefilled row above one
   chunk and the same row decoded differ in the last bits of the attention
   output (as Inkling global already does).

## Gates

`tests/integration/test_duel4_gqa_swa_i8.py` (FP64 oracle on K1-dequantized
records with LSE, pool offsets past 2^31 bytes, bitwise spec == decode
including LSE, grid-depth independence, graph replay) and
`tests/integration/test_duel4_sanitizer.py` (compute-sanitizer memcheck,
racecheck, synccheck). `benchmarks/duel4_gqa_swa_i8.py` drives both and the
multi-arm timing table.
