# K4 CPU/AOT handoff — Item #12, master #550

## Scope and disposition

Base: `240d1bc682e5ab5158cedf87ec05fede1e79f535` (K2). K1 freeze `b61817af`; K3 `309062a95d6f13078c1170939342198ce69f8a12` inspected read-only. Execution plan v2.4. The [layout/ABI inventory](k4-layout-abi.md) was prepared first, then checked against the sibling runtime's ownership and export descriptors. No merge/cherry-pick, Rust/runtime edits, pin, push, host-cache migration, new drafter acceleration, full forward or PeerSwarm integration tests.

- GLM/GLMF/ML4 sparse partial selects the physical K1 layout through K2's existing traits and derives the page width instead of assuming native FP8. Integer and raw BF16 use the existing BF16 reader; the original native-FP8 precision and record-ring options remain unchanged. DeepSeek V4 remains fixed-native. Format tags disambiguate the compile key, aliases reuse the same key. Live rows remain a runtime scalar.
- Hy4/Hy4-flash DSA partial replaces the K2 temporary integer rejection with the same shared dense-MLA record reader used by Kimi. Canonical tags, physical byte widths, existing h32/h64 range, 16 split capacity, runtime active splits, base2 LSE and BF16 output are preserved. No changes to SWA, rank-norm writers or attention kernels elsewhere in the overlapping file.
- Kimi K3.1 sparse partial already accepts the K2 format-bearing geometry and shared reader; export geometry now explicitly records the physical byte width. Native opaque byte operand remains unchanged.
- Typed MLA gather adapter computes aligned record/page bytes from the frozen layout and delegates to the unchanged whole-page, 16-byte-vector gather. No packing/repacking path. Indexer and other native planar gathers remain unchanged.
- Existing K2 TP2 writers were checked rather than duplicated: full record widths, head-independent latent, rank-local geometry, native and integer format descriptors. End-to-end byte identity on actual GPU writers remains a later gate; CPU oracle byte identity is not that gate.

## Actual CPU results

All used CUDA visibility disabled. Final toolchain: PyTorch 2.13.0+cu130, CUTLASS DSL and four matching library packages 4.8.1. No CUDA kernel launches. First attempt with locally available 4.6.1 compiled a partial but could not export because its HostTarget API predates the repo's 4.8.1 pin; resolved using a task-local dependency directory under work/data (no modification to the shared venv).

| Qualification | Result |
|---|---|
| CPU tests (new layout contracts, GLMF scratch contract, Kimi DSA ABI, Hy4 K4 seam and format validation) | **100 passed**, 1 opt-in Hy4 GPU row-band test skipped, 47 deselected |
| SM120 CPU-only CuTe compile + C export + generated wrapper validation | **48 passed** (20 GLM/GLMF/ML4 partials, 10 gather widths, 6 Kimi and 12 Hy4 partials) |
| SM121 CPU-only CuTe compile + C export + generated wrapper validation | **30 passed** (20 GLM/GLMF/ML4 partials, 10 gather widths) |
| SM120 CPU-only existing TP2 rank writer compile + C export + generated wrapper validation | **38 passed** |
| CPU K1 byte oracle | All six integer record layouts; exact row-batch byte comparisons, parity reassembly, finite/nonzero decoded values, split/combined vs full softmax |
| CPU whole-page gather model | All ten native/integer MLA widths, parity interleave and GLMF masked 256-token-unit ownership, exact bytes |
| GPU numerical, graph, strict spec==decode, speed | **Not run / not claimed** |

AOT uses the repository's canonical offline target description (synthetic SM120 188 SM and SM121 48 SM), not live hardware. GLM-family AOT matrix is capacity 64, 4 planned splits, first head range; Kimi/Hy4 capacity 128, chunks of 64, second head range. CPU descriptor tests cover both head ranges and all formats; Kimi chunked and unchunked. AOT writer matrix uses capacity 64 where applicable; latter is compile/header evidence only. No claim that these are every exported split specialization or that GPU numerics have passed.

## Reproduction and artifacts

From the isolated fork root (with the pinned dependencies in the indicated task-local directory):

```bash
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
k4_data=/home/tj/Developer/cuteafd/peerswarm.state/work/data
k4_python=/home/tj/Developer/glmrt/.venv/bin/python
k4_toolchain="$k4_data/k4-cpu-toolchain"
export PYTHONPATH="$PWD:$k4_toolchain:$k4_toolchain/nvidia_cutlass_dsl/dsl_packages"

"$k4_python" -m pytest -q \
  tests/integration/test_k4_context_layout.py \
  tests/integration/test_glmf_sparse_partial_contract.py \
  tests/test_kimi_dsa_contract.py \
  tests/test_hy4_context_row_band.py \
  tests/integration/test_cuteafd_hy4_mla_int.py \
  -k 'not big_pid and (k4_context_layout or glmf_sparse_partial_contract or kimi_dsa_contract or hy4_context_split_row_band or hy4_dsa_partial_uses_frozen_int_layout or hy4_rejects_unsupported_rope_formats)'

"$k4_python" validation/kv_formats/k4_cpu_aot.py --arch sm120 --out "$k4_data/k4-cpu-aot-sm120"
"$k4_python" validation/kv_formats/k4_cpu_aot.py --arch sm121 --out "$k4_data/k4-cpu-aot-sm121"
"$k4_python" validation/kv_formats/k4_cpu_aot.py --arch sm120 --writers-only --out "$k4_data/k4-cpu-aot-writers-sm120"
```

Output directories are local working data (raw exported objects, headers, JSON ABI and geometry); no large artifacts tracked. Each report observed `cuda_initialized: false`. SHA256 of the reports:

| Relative to work/data | SHA256 |
|---|---|
| k4-cpu-aot-sm120/report.json | d7cd2ff94957e5f8a3f816e1283fa6a93d427ae3c8aa23d26e2d46ef5029f7e1 |
| k4-cpu-aot-sm121/report.json | 8c63f47a98380f62e85bf021bc99a0928efd8e7041e7e409fc015653b2f51304 |
| k4-cpu-aot-writers-sm120/report.json | 24de2e0d03dbccfbd3d7bfb365fd9b28985752d0dbc1bd13b5f57c48783c48d0 |

## Remaining combined-pin gates (master owns)

1. Reconcile F4/K2/K3 overlap in the master-owned integration; rerun this CPU/AOT harness on exactly that source. Add format-tagged target partial/gather exports to the existing GLM/GLMF/ML4/Kimi/Hy4 worklists using K1b physical widths, preserve existing native suffixes and indexer programs. Select the matching typed layout and program at planning/load time; retain fixed workspace sizing, head/parity ownership and runtime launch scalars. Runtime/Rust changes await K1b/U0.
2. After master grants GPU time, qualify actual target partials and gathers versus the unpacked K1 FP32/FP64 reference and existing whole-target baselines (including each head range, empty shard, unbalanced shard, boundary and prefill tail), exact gather bytes for complete allocated pages, and actual TP2 writer prefill/decode/verify bytes and oracle. Existing target numerical patterns: `test_cuteafd_context_split_aot.py`, `test_cuteafd_kimi_dsa.py`, `test_hy4_kernels.py`, and K2 writer suites. CPU reference alone cannot satisfy these GPU gates.
3. Combined pin qualification: strict lossless spec==decode bitwise invariance, graph capture/replay with stable workspace and addresses, and authorized row-band curves (including Hy4 2048/2688/2752/4096). Record real target hardware mode and raw timings; do not infer speed from CPU export. No pin or push in K4 fork.
