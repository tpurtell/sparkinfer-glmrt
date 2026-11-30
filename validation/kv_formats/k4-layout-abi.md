# K4 physical layout and ABI inventory (item #12)

Source inventory before edits: K2 `240d1bc682e5ab5158cedf87ec05fede1e79f535`, K1 freeze `b61817af` with K2 follow-ups, K3 read-only `309062a95d6f13078c1170939342198ce69f8a12`. Execution plan v2.4, section K4. No branch combination. The physical layout authority is K1's `b12x/attention/_shared/kv_int_quant.py`, not a new K4 codec.

## MLA token and page records

All offsets in bytes, half-open intervals; each page is 64 complete token records. FP8 is native E4M3 with four FP32 scales (one per 128 latent values); BF16 is two bytes per coordinate. Integer latents use unsigned asymmetric per-64 groups (8 FP16 scales, 8 u8 or 4 packed u4 zero-point bytes). i8 RoPE uses 64 unsigned bytes and FP32 scale/offset. K1 owns rounding, gap and padding semantics.

| Format | Latent payload | RoPE payload | Latent scales | RoPE metadata | Latent zp | Padding | Record B | Page B |
|---|---|---|---|---|---|---|---:|---:|
| bf16 | 0:1024 | 1024:1152 | — | — | — | — | 1152 | 73728 |
| fp8 | 0:512 | 528:656 | 512:528 | — | — | — | 656 | 41984 |
| i8:bf16 | 0:512 | 512:640 | 640:656 | — | 656:664 | 664:672 | 672 | 43008 |
| i8:i8 | 0:512 | 512:576 | 576:592 | 592:600 | 600:608 | — | 608 | 38912 |
| i4:bf16 | 0:256 | 256:384 | 384:400 | — | 400:404 | 404:416 | 416 | 26624 |
| i4:i8 | 0:256 | 256:320 | 320:336 | 336:344 | 344:348 | 348:352 | 352 | 22528 |
| NoPE bf16 | 0:1024 | — | — | — | — | — | 1024 | 65536 |
| NoPE fp8 | 0:512 | — | 512:528 | — | — | — | 528 | 33792 |
| NoPE i8 | 0:512 | — | 512:528 | — | 528:536 | 536:544 | 544 | 34816 |
| NoPE i4 | 0:256 | — | 256:272 | — | 272:276 | 276:288 | 288 | 18432 |

RoPE-bearing index names “NoPE” for Kimi K3.1 refer to its **indexer**, not the target MLA cache. Kimi target records include 64 RoPE coordinates. Bare i8/i4 mean BF16 RoPE where present; native :bf16 aliases canonicalize; explicit RoPE on NoPE or native :i8 is rejected. Hy4-flash SWA-512 uses the same 512+64 record, not GQA (SWA controls latent, MLA controls RoPE; plan allows BF16/i8 SWA).

## Target partials and ownership

| Production seam | Full query BF16 | Output BF16 | Selected list | Score scale | Sink |
|---|---|---|---|---|---|
| GLM53 context_split._Partial | [R,64,576] | [R,32,512] | 2048 local token slots | 256^-0.5 | none |
| GLMF | [R,64,512] | [R,32,512] | 2112 padded slots (open tail pool) | 256^-0.5 | none |
| ML4 RoPE / NoPE | [R,64,576/512] | [R,32,512] | 2048 local slots | 128^-0.5 | none |
| Kimi K3 dense context (_ContextPartial) | [R,96,576] | [R,48,512] | compact local page IDs, page_size=64 | 192^-0.5 | none |
| Kimi K3.1 sparse (kimi_dsa) | [R,96,576] | [R,48,512] | 2048 local token slots, page_size=1 | 192^-0.5 | none |
| Hy4 / Hy4-flash DSA | [R,32/64,576] | [R,16/32,512] | local token slots, page_size=1 | 256^-0.5 | combine once |

GLM53, ML4, Kimi and Hy4 own alternating *logical pages* (not alternating tokens): logical page `p` belongs to `p % 2`; local table index `p // 2`; physical token slot `64 * table[p//2] + t%64`. GLMF is the exception: ownership is by 256-token allocation unit (four 64-token record pages and one 64-key index page), so owner = (t // 256) % 2 and local token slot = 256 * local_unit_id + t % 256. The record gather uses a full logical page table with -1 for foreign units and (stride=1, offset=0), while index gather interleaves compact local-unit lists with (2, rank). Source: cuteafd `glm5_flash/engine/context.rs` (read-only). Both head ranges are computed on each context owner; each output rank combines both context owners for its own head range. For ordinary TP2 head split, compressed MLA record remains full-width and replicated; no dividing the latent or record width by two. Writers receive physical slots (negative suppresses a write), not logical ranks. Rank-normalization is head-independent: GLM stage rank_pack / GLMF rank_norm / ML4 rank_pack / Kimi rank_norm / Hy4 rank_norm_pack already call format-dependent K2 packers. GLMF exporter already deduplicates the head-independent writer. No new writer math needed here.

Partial outputs are normalized BF16, base-2 FP32 LSE [R,local heads], zero/negative infinity for empty lists. Fixed order combine uses two partials; Hy4's natural-log sink is applied once after the rank partials. GLM partial ABI: q, cache u8 [P,page_bytes], indices i32 [R,K], lengths i32 [R], extra_cache/indices/lengths (ignored for GLM), out, lse, scratch; rows runtime i32. Kimi sparse uses cache as u8 [pool_tokens,record_bytes] even for native BF16 (opaque byte descriptor); Hy4 uses BF16 [pool_tokens,576] or u8 [pool_tokens,record_bytes]. Kimi/Hy4 signature: query, kv_cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse, scratch; rows i32, page_table_width i64, active_splits i32. Kimi/Hy4 use fixed 16 split scratch capacity, runtime active splits and bounded row chunking. GLM splits fixed at plan time. All offsets scale in Int64.

## Staging gather

Existing gather copies entire allocated pages, including final partial-live page, metadata and padding, via 16-byte vectors. `pool [P,page_bytes]`, `table i32 [local_pages]`, `staging [logical_pages,page_bytes]`; runtime i32 rows, page_stride, page_offset. Destination page = local column * page_stride + page_offset; (2,rank) interleaves, (1,0) gathers contiguous pages. Invalid negative table entries are skipped. MLA widths are table above; no re-quantization. Existing GLM/GLMF/ML4/Kimi indexer native planar 8448 B/page (8192 E4M3 key bytes + 256 FP32 scales), row_bytes=128, page_rows=64: unchanged. GLMF index keys represent 4-token pools, thus one index page per 256-token unit. Hy4/Hy4-flash separate grouped index gather is 2112 B/page (16 groups of 132 bytes), exporter row_bytes=132, page_rows=16; unchanged. The native index cache contracts are not derived from MLA cache formats. DeepSeek native planar formats and its 149760 / 37440 page byte contracts remain out of scope.

## K3 read-only contract (no GQA policy changes here)

Generic integer GQA plane uses all rank-local heads' payloads then all FP16 scales then all zp bytes, padded to 16B. Per plane of H heads and D divisible by 64, i8 = align16(H*(D+3D/64)); i4 = align16(H*(D/2+2D/64+ceil(D/128))). Combined record uses K payload, V payload, K scales, V scales, K zp, V zp then single final alignment (not sum of aligned independent planes). D=64/128/192/256 i8 payload + metadata per head = 67/134/201/268; i4 = 35/69/104/138 (packed zero points rounded per head). BF16 planes = H*2D; combined BF16 = 2H*(Dk+Dv). MiMo native FP8 uses g64 FP32 scales, K=192,V=128 (340 B/head combined before alignment); legacy MiMo signed i8 g32 is distinct. Qwen4 combined native FP8 is K payload [H,D], V payload [H,D], K FP32 scales [H], V FP32 scales [H], exactly 2H(D+4) bytes; separate-plane consumers (e.g. MiniMax) use align16(H(D+4)) per plane with one FP32 scale per head. Neither is the generic integer record. These native contracts must not be reinterpreted as K1. For a head-sharded GQA cache use local KV head count; for MLA use the whole latent record. For the frozen integer combined record, K/V metadata offsets are derived from the two payload sizes (and 2-byte scale alignment), not a BF16/FP8 row-width multiplier. K3 owns GQA/SWA reader/writer integration; K4 raw gather accepts explicit complete aligned physical page width and does not infer GQA layout from logical format labels.

Combined pin must reconcile F4 split-export worklists, K2/K3 code overlap and K1b/U0 runtime physical-layout IDs and select the appropriate format-specific exported partial/gather/writer. This document does not change Rust/runtime allocation or host storage.
