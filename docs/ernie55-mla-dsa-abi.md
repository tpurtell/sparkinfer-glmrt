# ERNIE 5.5 Flash target MLA-DSA standalone increment (E2 #25 / E3 #26)

E3 selector base: `f7bbf02cad6c7cf87ef68a245a4e65fc1b8eda60`
(the E2 standalone increment atop `947a93e410f79920016cd2ba77751cfece3c70e6`).
This is a standalone CPU-AOT candidate, not a qualified serving implementation.
The authoritative operation semantics are the pinned CuteAFD
`python/reference/families/ernie55_flash/model.py` (`dsa_select_topk`,
`mla_dsa_attention`, `hca_attention`), the RFC v2.1, and the E3 CPU report
dated 2026-11-30. No existing shared MLA, indexer, K1–K4, existing ERNIE
standalone source outside this module, shared exporter, or policy catalog was
changed. E3 changes only the ERNIE selector, its standalone export option,
CPU witnesses and this ABI document.

## Engine ABI

Import `b12x.integration.cuteafd.ernie55_mla_dsa`. Each
`compile_ernie55_*_aot` returns the existing `AotProgram` contract
(`void*...`, runtime int32 scalars, stream). The export script emits exact
ordered pointer types, shapes, roles, scalar types, geometry, scratch sizes,
symbols, object hashes and CUDA ELF flags. The names below all have the
`ernie55_` prefix. BF = BF16, F = F32, I = I32, U = U8. Inputs and outputs
are contiguous in the specified order. BF pointers require 16-byte alignment;
F/I/U require 4-byte alignment. All allocations are owned by the caller.

| Program | Pointer operands in order (shapes omit leading live rows unless noted) |
|---|---|
| `mla_phase` | phase: F [position_capacity,64] out |
| `mla_rank_pack_bf16` / `mla_rank_pack_fp8` (+ `_s640` variants) | q_a BF [1024], kv_a BF [576 or 640], q_weight BF [1024] shared, kv_weight BF [512] shared, positions I [rows], slots I [rows], phase F [position_capacity,64], q_c BF [1024] out, cache BF [pool_tokens,576] or U [pool_tokens,656] inout |
| `mla_q_absorb` | q BF [64,256], w_uk BF [64,512,192] shared, positions I, phase F, query BF [64,576] out |
| `index_project` | x BF [4096], q_c BF [1024], w_iq BF [8192,1024] shared, w_ik BF [128,4096] shared, w_iw BF [64,4096] shared, iq BF [64,128] out, ik BF [128] out, iw BF [64] out |
| `index_post` | iq BF [64,128], ik BF [128], iw BF [64], k_weight BF [128] shared, k_bias BF [128] shared, positions I, slots I, phase F, query BF [64,128] out, weights F [64] out, cache U [pool_tokens,132] inout |
| `index_select` | query BF [64,128], weights F [64], cache U [pool_tokens,132], positions I, sequence_ids I, pages I [sequences,table_stride], logits F [rows,2048] scratch, prefix I [rows] scratch, values F [rows,2048] scratch, indices I [rows,2048] scratch, values_alt F [rows,2048] scratch, indices_alt I [rows,2048] scratch, selected I [rows,2176] out, lengths I [rows] out |
| `mla_attention_bf16` / `mla_attention_fp8` | query BF [64,576], cache BF [pool_tokens,576] or U [pool_tokens,656], selected I [2176], lengths I [rows], sink BF [64] shared, latent BF [64,512] out, lse F [64] out |
| `mla_uv` | latent BF [64,512], w_uv BF [64,256,512] shared, out BF [64,256] |
| `hca_query_h64` / `hca_query_h32` | raw BF [local_heads,512], positions I, phase F [position_capacity,64], query BF [local_heads,512] out |

Scalars: `mla_phase(positions)` uses the table length; `index_select(rows,
width, table_stride)` uses live rows and scan width (all in elements, not
bytes); every other program takes `rows` only. Stream is last in every ABI.
Use nonempty ordinary launches with fully allocated visible records. `slots`
are flattened physical token slots; -1 skips a producer write. E3 ordinary
padding must still have valid nonnegative position IDs within the bound phase
table and allocated visible records for any executed attention row. A producer
write-suppression slot does not suppress phase reads: never encode padding in
`positions` with a negative sentinel. Ordinary
attention always has at least the current record and `lengths[row]` valid
leading selected slots. The suffix of the selected array is -1, not read.
Position IDs and page/slot IDs are I32; pool address arithmetic is Int64.

### Binding and order

1. At model load build the plain theta=8e6 F32 [cos32,sin32] table with
   `mla_phase`. Existing `ernie55_phase_target` supplies the HCA YaRN table
   (theta=160000, factor 16, original length 65536, beta fast/slow 32/1).
   The MLA query/key rotations use interleaved pairs on the trailing 64;
   the index query/key use the same plain frequencies but split-half pairs
   on the leading 64.
2. Project q_a and KV-A with the actual checkpoint-native dense path. The
   rank-pack stage accepts either logical 576 or original 640 projection
   row stride, reading only latent [0:512] and RoPE [512:576]. It produces
   q_c by weighted RMSNorm (epsilon 1e-6) and writes the matching FP8 or BF16
   native latent record. No checkpoint width change is needed.
3. Project q_b from q_c with the actual checkpoint-native dense path.
   Bind BF16 original kv_b weight, reshaped [64,448,512]: W_UK is
   `weight[:, :192, :].transpose(1,2).contiguous()` in [64,512,192] order;
   W_UV is `weight[:, 192:, :].contiguous()` in [64,256,512] order.
   These are one-time owned BF16 derived weight views/copies (not input
   weight quantization, and not a runtime projection repack). The caller
   owns their loading, allocation and byte accounting. Q absorption
   and UV reuse the shared configurable BF16 batched GEMM.
4. `index_project` binds native independent BF16 wq_b, wk and
   weights_proj tensors without checkpoint concatenation. `index_post`
   takes the projected key, applies weighted LayerNorm with bias and eps
   1e-6, applies leading NeoX64 RoPE, and writes the 132-byte K record.
   Index queries remain BF16 (no FP8 query quantization or head pruning).
   Scores use all 64 heads with signed head weights scaled by
   128^-0.5 * 64^-0.5, F32 dot/ReLU/weighted sum accumulation.
5. Every 256-token physical page contains contiguous records, in both cache
   banks, matching E3's ordinary prefix tail copies. Each index record is
   128 E4M3 bytes followed by one F32 amax/448 scale (zero block scale=1).
   Each FP8 MLA record contains 512 E4M3 bytes, 4 F32 amax/448 scales (one
   per 128 latent dims), and 64 BF16 interleaved RoPE values. BF16 MLA is
   512 BF16 latent + 64 BF16 RoPE. The shared 64-row *planar* index cache is
   not a compatible layout; the ERNIE indexer never reads it.
6. For position p, prefix length is max(0,p+1-128). When prefix <=2048,
   select every causal token directly, including current. Otherwise
   exact deterministic row top-k over the FP8-cache-dequantized scores,
   only in [0,p+1-128), then append the 128 chronological SWA positions.
   The ERNIE scorer streams consecutive 2048-token chunks through one
   row-local logits buffer. The native shared first/carry selector
   (linear, deterministic, logical IDs) folds each chunk into the running
   exact top-2048, using disjoint ping-pong value/index banks. The scorer and
   physical index layout remain ERNIE-specific. Finite F32 score ties favor
   smaller logical IDs, not unspecified Torch tie ordering. Each fold emits
   surviving carry IDs before new IDs, each in ascending logical order;
   the union consequently emits the selected prefix in ascending logical
   ID order, followed by chronological SWA, before translating to physical
   slots. No duplicate SWA overlap. For an ordinary dense row the union is
   unchanged and reads no candidate IDs.
   Both cache banks must use the same page mapping. Write all visible
   producer records on the owning stream before this stage.
7. Attention scores absorbed 576-wide query against the selected latent
   records at scale 256^-0.5. Include BF16 checkpoint softmax_offset as
   one extra logit, with zero V, in the denominator only; LSE is natural
   log including sink. V is the first 512 latent dims. The eight split
   warps merge in shared memory without external partial scratch.
   UV projects the normalized latent to [64,256]. Existing E2 MLA VHA
   (no inverse RoPE), gate and output projection follow separately.
8. For HCA bind the weighted q-down RMSNorm and subsequent q-up projection
   from the engine's native projection seams. `hca_query_h{64,32}`
   applies unweighted per-head 512-wide RMSNorm and forward trailing-64
   YaRN rotation; bind the existing target phase, not MLA plain phase.
   Existing HCA SWA/pool/read/commit, VHA and grouped output follow.

### Capacity / qualification boundary

Selector factory takes immutable `max_rows,max_context` (1..4096 rows,
1..1048576 context tokens). The following is an **ABI change** for E3:
`ernie55_index_select` keeps its symbol and scalar order, but inserts
`values_alt, indices_alt` immediately before `selected, lengths` and changes
`logits` from `[rows,width]` to `[rows,2048]`. The old E2 wrapper and scratch
layout are not interchangeable with this one. The caller must supply all
14 pointers in the table order, then I32 `rows,width,table_stride`, then
stream (the generated C wrapper additionally takes the module handle).

Immutable model geometry: 64 BF16 index query heads of width 128, F32 signed
head weights, 132-byte index records, 256 records/page, top-k 2048, SWA 128,
union 2176. The compile geometry also fixes score chunk C=2048, two carry
banks, deterministic selection, and shared selector candidate capacity 8192.
The cache key includes the chunk-fold ABI tag and planned capacities; no live
row, width, sequence or page count enters resolution. Let R=`max_rows`,
K=2048. All six scratch arrays are disjoint, caller-allocated at capacity:

| Scratch | Bytes |
|---|---:|
| logits | 4 R C |
| prefix (full pruned-prefix lengths or zero) | 4 R |
| values, indices, values_alt, indices_alt | 4 R K each |
| **Total** | **4 R (C + 1 + 4 K) = 40964 R** |

For R=1 this is 40,964 bytes; R=64 is 2,621,696 bytes; R=4096 is
167,788,544 bytes. The total is independent of max_context and excludes
inputs, selected/lengths outputs and other components' scratch. The fixed
row stride removes the old `max_rows*max_context < 2^31` restriction on
selector scratch; the two native row-selection extents are bounded by
C+K=4096, with the shared canonical bitmap covering the entire extent.
This is a capacity accounting statement, not execution qualification at the
largest geometry.

Ordinary launch invariants: `1 <= rows <= max_rows`, `1 <= width <= max_context`,
`0 <= positions[row] < max_context`; width must cover the largest pruned
prefix (`position+1-128` for rows with prefix >2048), not the SWA suffix.
For all-dense rows width=1 suffices. A wider width may be used without changing
any row's selected order: the shared selector clips each chunk to that row's
actual prefix; a subsequent empty chunk copies the carry unchanged. Page
stride must cover every selected logical token, with valid sequence IDs,
allocated initialized visible records, matching index/MLA mappings and
representable physical slot IDs. Output lengths are min(position+1,2176);
the remaining output slots are -1. No CPU/Torch runtime selection or fallback.

The mathematical fold is exact: a token outside the best K of an earlier
prefix cannot enter the best K after more tokens are added under the same
(score descending, logical ID ascending) total order. Because chunk IDs are
strictly increasing and the shared selector emits canonical carried/local
order at this extent, every intermediate result is canonical as well.
The host AOT entry launches ceil(width/C) score and selector pairs, alternating
carry banks, then one union kernel. It uses the same compiled callable for
all ordinary widths/rows within capacity; no launch-time kernel resolution or
device allocation. Live width controls launch topology, so a captured graph
must use a preplanned covering width and fixed launch grid/row extent on replay
(or a separately captured graph). CUDA graph capture/replay and workspace
binding remain coordinator-owned validation, not established by CPU AOT.

AOT and CPU tests do not demonstrate executable GPU correctness,
native launcher linking, same-row decode/prefill equality, FP8 selected
ID agreement against the unquantized F32 golden, CUDA graph replay,
allocation/address stability, GPU TP2 collectives, or model fidelity.
The intended native BF16/FP8 boundaries necessarily round; no
FlashIndexer approximation, compressed C4 indexer, CPU/Torch execution
fallback, checkpoint storage widening or reference serving path was added.
Full target projection/loading, package table import, actual engine
binding and GPU qualification (including the existing E2 pieces) are
coordinator/E3 follow-ups. No performance claims.

## Historical E2 CPU replayable receipts (before the chunked ABI)

`scripts/export_ernie55_mla_dsa.py --arch {120,121} --rows {1,64}
--context {4096,8192} --output <task-local-directory>`
uses the canonical offline target descriptions, empty CUDA visibility
and `exportable_compilation`, validates every header and checks embedded
CUDA ELF SM flags plus object SHA256. The paired cases are (1,4096)
and (64,8192) for each arch. No GPU kernel loads or launches.

`ERNIE55_REFERENCE_ROOT=<pinned python/reference> PYTHONPATH=. python -m
pytest -q -p no:cacheprovider tests/integration/test_cuteafd_ernie55_mla_dsa_cpu.py`
uses generated initialized fixtures, the exact pinned reference for
prefix selection after the SWA boundary, independent absorbed vs
unabsorbed numerical algebra with trained sink, native record geometry and
ordinary physical page permutation, and the plain/YaRN frequency tables.
The original E2 tests were CPU contract/oracle witnesses, not execution of CuTe
kernels. The reference fixture uses reduced input projection widths,
but actual head, latent, RoPE, index and V geometry.

Final local receipts (CUTLASS DSL 4.8.1, torch 2.12.0a0+5aff3928d8.nv26.05,
local cuteafd-coordinator-dev image, network disabled, CUDA visibility
empty), at task cache
`peerswarm.state/caches/builds/ernie55-e2-dsa-fork/`:

| Case directory | Programs | SHA256 of objects/receipt.json |
|---|---:|---|
| sm120-r1-c4096 | 14 | 78ffe598cc8092aa8548fd8fd50a5051fbb40a0533c3f74197a24dc9c8d0b17d |
| sm120-r64-c8192 | 14 | f1f0f60b2e8a8f902ae7e7530474255b38b53f64aa3e467e3ee318d97ac4c40f |
| sm121-r1-c4096 | 14 | 6d0dcce0c43e679f4ccfc81b969ae6bf847ff602d37d85048769b0c213d10265 |
| sm121-r64-c8192 | 14 | 9929ccc777c54ebdf671e66bf70cbdc7ac57b56e62da61db7fcecb84cfab8cd0 |

All 56 object hashes and embedded SM flags verified on disk against the
receipts. Shared row top-k emits the existing CUTLASS intentional bit-mask
truncation warnings during compile; no compile/export failure. CPU tests:
4 passed. No GPU, remotes, shared pin changes, external messages or live
PeerSwarm tests. Source SHA256:
`910dceb1dbd2a577a81ddb403eeb0a035a8bd25c145abcc3e64451cd674b93b5`.
## E3 selector-only CPU receipts (new ABI)

The existing `ernie55-dsa-real-qualification.md` report (2026-11-30)
qualifies the **E2** selector on initialized 2304-token ordinary inputs,
SM120/121, positions 127, 2175, 2176 and 2303. Its exact ID-set and
single/batch attention results are prior-version evidence only. The E3
candidate is not GPU-qualified. The reference file read for E3 was
`python/reference/families/ernie55_flash/model.py` in the local CuteAFD
checkout at `8bd6a3925a6027a9440bd782cbc621005127b459`, SHA256
`74d485645860778356d9b4ded3f33582d7beae1ea143570d5b5173fcb44a6b6d`.

Commands executed from the isolated `ernie55-e3-selector-fork` worktree
(equivalent loop notation for the four individual local container runs):

```bash
cache=/home/tj/Developer/cuteafd/peerswarm.state/caches/builds/ernie55-e3-selector-fork
for arch in 120 121; do
  for rows in 1 64; do
    context=4096
    if [ "$rows" = 64 ]; then context=8192; fi
    case_dir="$cache/sm${arch}-r${rows}-c${context}"
    mkdir -p "$case_dir"
    docker run --rm --init --pull never --network none --user "$(id -u):$(id -g)" \
      -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=none -e PYTHONPATH=/src \
      -e HOME=/cache -e XDG_CACHE_HOME=/cache -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$PWD:/src:ro" -v "$case_dir:/cache" -w /src --entrypoint python3 \
      cuteafd-coordinator-dev /src/scripts/export_ernie55_mla_dsa.py \
      --selector-only --arch "$arch" --output /cache/objects \
      --rows "$rows" --context "$context" > "$case_dir.log" 2>&1
done
done
mkdir -p "$cache/cpu"
docker run --rm --init --pull never --network none --user "$(id -u):$(id -g)" \
  -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=none -e PYTHONPATH=/src \
  -e HOME=/cache -e XDG_CACHE_HOME=/cache -e PYTHONDONTWRITEBYTECODE=1 \
  -e ERNIE55_REFERENCE_ROOT=/reference -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -v "$PWD:/src:ro" -v /home/tj/Developer/cuteafd/python/reference:/reference:ro \
  -v "$cache/cpu:/cache" -w /src --entrypoint python3 cuteafd-coordinator-dev \
  -m pytest -q -p no:cacheprovider tests/integration/test_cuteafd_ernie55_mla_dsa_cpu.py \
  > "$cache/cpu-tests.log" 2>&1
```

Local image ID `sha256:50e4378b51e430889d7d002135f8792d28ae2565eddf6552256df0007ce686a8`,
CUTLASS DSL 4.8.1, torch 2.12.0a0+5aff3928d8.nv26.05. Four selector-only
exports passed exact wrapper signature/order and embedded CUDA ELF SM flag
checks; object SHA256 values were rechecked against each receipt. Source
SHA256 `bd57c991c1cf8966d679144d53b75010774f3214fc697cda69e54a0ef791fb46`.
The same object was exported at the two capacities on each architecture;
capacity changes only the receipt's planned geometry and scratch sizes.

| Case | Scratch bytes | CUDA ELF flags | SHA256 of objects/receipt.json |
|---|---:|---|---|
| sm120-r1-c4096 | 40964 | 0x6007802 | c6e52b746e706b8762631914ce4b4fbb117edd90acf4cf020d3cef71b1532766 |
| sm120-r64-c8192 | 2621696 | 0x6007802 | 0bada72955628631e6e8cfc5369656deeadfb281d037d2af6c2c9e8c6429e68f |
| sm121-r1-c4096 | 40964 | 0x6007902 | be877d068f01154a49b483589bc28f7763e36bd7e8fa9d463a50fd34aaef162c |
| sm121-r64-c8192 | 2621696 | 0x6007902 | 4ea41b6e49f009413296519774696c27caeea7adb1cf724da491c1510389388f |

Object SHA256: SM120
`53ab63e094ff3a65766e19728b3968147617e245eb6ecb7ca49392f5735aa008`;
SM121 `fa420366a852af3d8f1c9ae0ebe76f43d2d638c26dafca3bc78e40ed23e14320`.
Existing shared radix bit-mask truncation compile warnings occurred, as in
E2. No shared selector changes.

Final CPU result: **8 passed, 6 existing deprecation warnings**. The existing
reference prefix fixture now exercises 2304 tokens; additional initialized
native-record fixtures exercise 2304, 4096 and 8192 tokens, both random and
equal-score keys, logical-ID tie preference, ordinary physical page
permutations, dense/pruned boundary, SWA order and uniqueness, and the same
row under its own width versus a larger covering width. The first CPU run
revealed shape-dependent Torch GEMM rounding at the equal-key tail; the
witness now uses fixed per-token reductions rather than shape-dependent
GEMM. The CPU factory metadata test checks pointer/scalar ordering and
capacity scratch independent of context and live row count. These are
numerical contract and allocation-metadata witnesses, not executable GPU
fold/replay tests or bitwise attention qualification.

No GPU execution, high-offset or poisoned-memory tests, invalid-input
probes, live PeerSwarm tests, remote commands, shared source or pin changes.
Unchanged programs were not re-exported in this selector-only increment.
Full combined capacity export/launch, native package linkage, E3 runtime
integration and scratch inventory, graph capture/replay, actual GPU ID/order
and bitwise attention comparisons, and performance qualification are omitted
and coordinator-owned. No serving claim.
