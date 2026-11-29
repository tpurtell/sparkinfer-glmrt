# K3 integer attention, Duel 2 R1

CPU authoring on `work/codex/duel2-k3-gqa-r1`, based on
`309062a95d6f13078c1170939342198ce69f8a12`. GPU visibility was disabled.
Candidate latency, integer/FP8 row-curve ratios, GPU K1 attention accuracy
and CUDA graph replay are unmeasured.

Each 64-element group stages its payload in 16-byte async copies and its scale
and zero point in two aligned 4-byte copies. The existing BF16 tile has room
for all three. Eight lanes read the compressed group before overwriting their
vectors with K1's FP32 subtraction, multiplication and packed BF16 conversion.
MiMo and Muse issue V before QK and the next K before PV. Inkling2, selected
Qwen4/Step5 and MiniMax decode use their existing stage schedules. MiniMax
decode overlaps next-K ingress with current PV in one K/V slot. Inkling Mini
integer prefill uses the general relative-bias kernel. Launch ABIs, compile
keys, tile shapes, workspace and reduction orders are inherited from the base.

## Offline evidence

CUTLASS DSL 4.8.1, Torch 2.14.1+cpu, Python 3.12.3, repository SM120 AOT
target. All 14 integer and 11 native programs exported and passed C header
validation. SHA-256 comparisons of the device text sections matched the base
for all 11 native controls and all three entries of MiniMax mixed-integer
extend.

Representative HMMA entry points below use i8 keys and i4 values. Values
are base → R1. LDG and LDGSTS are static SASS instruction counts from the
exported objects. Loop trip counts and runtime stalls require device measurements.

| Route | Allocated GPRs | LDG | LDGSTS |
|---|---:|---:|---:|
| MiMo Pro full decode | 255 → 211 | 123 → 4 | 3 → 47 |
| Muse full decode | 128 → 128 | 51 → 4 | 1 → 27 |
| Inkling Small global decode | 216 → 215 | 153 → 9 | 8 → 38 |
| Qwen4 split decode | 254 → 228 | 79 → 19 | 0 → 26 |
| Step5 CSA direct | 255 → 154 | 103 → 13 | 0 → 26 |
| MiniMax MSA decode | 168 → 168 | 108 → 12 | 8 → 28 |

The rolled widen loop limits register lifetimes. MiMo full prefill's stack
frame fell from 296 to 16 bytes. Muse SWA prefill used 136 GPRs versus 128 at
base and its frame fell from 8 bytes to zero. Shared loads and synchronization
remain costs to check on hardware.

## Reproduce from the worktree

With the repository dependencies installed in `.venv`, run the ordinary CPU
numerical tests and sequential offline exports with the following commands.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=1
export TMPDIR="$PWD/.venv/r1/tmp" XDG_CACHE_HOME="$PWD/.venv/r1/cache"
export B12X_COMPILE_CACHE_DIR="$XDG_CACHE_HOME/b12x"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"

.venv/bin/python -m pytest -q tests/attention/test_gqa_int_stage.py tests/attention/test_kv_int_quant.py \
  -k 'staged_group_bytes_match_k1 or gqa_payload_first_alignment_and_disjointness or sub_mul_vs_naive_fma_precision_rationale or gqa_ambiguous_fp8_name_rejected'
.venv/bin/python validation/k3_gqa/export_attention.py .venv/r1/objects
.venv/bin/python validation/k3_gqa/export_attention.py --controls .venv/r1/controls
```

140 tests passed. The 18 staged cases evaluate the production indexing bodies
with host copies and shared-memory primitives and compare every BF16 bit to
unpacked K1 records. They cover all four head dimensions, unequal K/V widths,
planar records, packed zero points, subnormal scales, masked rows and both
absolute and relative addresses. Hardware qualification still needs the
checkpoint attention oracle, frozen-resolution replay across live row counts
and format-interleaved row curves.
