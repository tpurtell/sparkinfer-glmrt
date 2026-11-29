# ERNIE 5.5 Flash target MLA-DSA standalone increment (E2 #25)

Base: `947a93e410f79920016cd2ba77751cfece3c70e6`.
This is a standalone CPU-AOT candidate, not a qualified serving implementation.
The authoritative operation semantics are the pinned CuteAFD
`python/reference/families/ernie55_flash/model.py` (`dsa_select_topk`,
`mla_dsa_attention`, `hca_attention`), the RFC v2.1, and the E3 CPU report
dated 2026-11-30. No existing shared MLA, indexer, K1–K4, existing ERNIE
standalone source, exporter, or policy catalog was changed.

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
| `index_select` | query BF [64,128], weights F [64], cache U [pool_tokens,132], positions I, sequence_ids I, pages I [sequences,table_stride], logits F [rows,width] scratch, prefix I [rows] scratch, values F [rows,2048] scratch, indices I [rows,2048] scratch, selected I [rows,2176] out, lengths I [rows] out |
| `mla_attention_bf16` / `mla_attention_fp8` | query BF [64,576], cache BF [pool_tokens,576] or U [pool_tokens,656], selected I [2176], lengths I [rows], sink BF [64] shared, latent BF [64,512] out, lse F [64] out |
| `mla_uv` | latent BF [64,512], w_uv BF [64,256,512] shared, out BF [64,256] |
| `hca_query_h64` / `hca_query_h32` | raw BF [local_heads,512], positions I, phase F [position_capacity,64], query BF [local_heads,512] out |

Scalars: `mla_phase(positions)` uses the table length; `index_select(rows,
width, table_stride)` uses live rows and scan width (all in elements, not
bytes); every other program takes `rows` only. Stream is last in every ABI.
Use nonempty ordinary launches with fully allocated visible records. `slots`
are flattened physical token slots; -1 skips a producer write. Ordinary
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
   The shared selector is used for top-k, not the incompatible shared
   scorer or physical index layout. Equal-score ties use its deterministic
   logical-ID order, not a promise to reproduce unspecified Torch tie
   ordering. The output is physical slots with no duplicate SWA overlap.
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

Selector factory takes immutable `max_rows,max_context` and charges
`4*max_rows*max_context` logits bytes, `4*max_rows` prefix bytes and
two `4*max_rows*2048` candidate arrays. Width must cover the largest
pruned prefix in the launch, be >=1 and <= max_context. For all-dense rows
width=1 suffices (the selector consumes zero logits). Row count must be
<= max_rows. Page table stride must cover all positions; the caller must
bind matching fully allocated pages. For a given capacity the same
compiled callable accepts different live widths/rows; no allocation or
kernel resolution occurs in any launch. The shared row selector uses
I32 offsets inside dense scratch, hence `max_rows*max_context < 2^31`.
The dense scan is an initial exact implementation, not a claimed
latency/long-context leader. Full combined 4096x1048576 capacity is NOT
exportable with this selector; bounded chunked score/top-k fold and
complete serving scratch/inventory integration remain work. Normal
representative capacity receipts do not constitute a full ladder.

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

## CPU replayable receipts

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
Those tests are CPU contract/oracle witnesses, not execution of CuTe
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
