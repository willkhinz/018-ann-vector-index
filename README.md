# ann — graph-based approximate nearest neighbor search with measured ground truth

`ann` is a from-scratch Rust implementation of an HNSW-family approximate nearest neighbor (ANN) vector index — multi-layer proximity graph, diversity-preserving neighbor selection, incremental insertion, and *true* deletion with graph-connectivity repair — paired with a benchmark harness that measures recall, QPS, latency percentiles, build time, and resident memory against exact brute-force ground truth rather than quoted numbers. It supports L2/cosine/inner-product metrics with SIMD kernels, predicate-aware (ACORN-style) filtered search, a compact binary index format (`ANVIDX01`) with both in-RAM reload and zero-copy memory-mapped querying, and safe concurrent reads during writes. Everything the harness reports is computed in-process against exact k-NN baselines on synthetic distributions and real embeddings (MNIST).

## Features

- **HNSW-family construction**: multi-layer proximity graph with geometric layer assignment (`floor(-ln U / ln M)`, capped at level 32), greedy descent above the insertion layer, beam search (`ef_construction`) below, and Malkov–Yashunin Algorithm 4 diversity-preserving neighbor selection with `keep_pruned` backfill and optional `extend_candidates` neighbor-of-neighbor pool enrichment.
- **Incremental insertion** without rebuild; freed slots are recycled after deletion (`free_ids`).
- **True deletion with connectivity repair**: deletes tombstone immediately (readers stop returning them at once), then batched physical repair (threshold 64 pending) strips dead edges, chains each dead node's surviving neighborhood in distance order, lazily trims over-capacity lists, recycles slots, and finally patches any stragglers so the invariant *every alive node is reachable from the entry point* holds (`unreachable_after == 0`).
- **Filtered k-NN search** (ACORN-style): beam traversal expands through all nodes regardless of predicate; only alive, predicate-passing nodes enter the result heap. Measured side-by-side against naive search-then-postfilter, which collapses under selective predicates.
- **Three distance semantics**, all lower-is-better: squared L2, cosine (vectors unit-normalized at insert/query time, stored normalized), and negated inner product (max-IP).
- **Runtime-selected SIMD kernels**: NEON on aarch64, AVX2+FMA on x86_64 (feature-detected), scalar fallback that doubles as the correctness oracle in tests.
- **Persistence**: `ANVIDX01` little-endian binary format (header + levels + alive bitmap + record-offset table + packed adjacency records + 16-byte-aligned vector region). Reload into RAM exactly (`load_index`, no re-insertion), or open a read-only `MmapIndex` that serves searches straight from the page cache with no copy of vectors or edges.
- **Concurrency-safe reads**: writes serialize on a writer mutex; readers take short-lived shared locks plus atomic aliveness flags and copy-on-write edge lists, so queries proceed concurrently with inserts/deletes and observe either old or new topology, never torn state. Search retries with fresh snapshots if the entry point dies mid-flight.
- **Exact ground truth service**: rayon-parallel brute-force k-NN (optionally filtered by row predicate), cached on disk keyed by a content fingerprint.
- **Dataset support**: deterministic synthetic generators (well-separated Gaussian clusters, isotropic Gaussian, hypercube-uniform) cached in `ANVDSET1` format, plus MNIST raw-pixel loading (60k×784) with download/decompress/caching via system `curl`+`gzip`.
- **Measurement CLI (`annctl`)**: six benchmark suites — recall/QPS frontier (RAM + mmap), long-horizon insert/delete churn vs. from-scratch rebuild, filtered recall across selectivities, build-time/memory scaling, connectivity audits under heavy deletion, and a concurrency stress test validating result structure and distance consistency on every query — each writing CSV artifacts.
- **Graph diagnostics**: `audit()` reports alive count, entry-reachability, weak component count, degree-0 mean/max histogram, pending tombstones; `RepairStats` reports chain edges added, patches applied, and repair elapsed time.

## Architecture

Library crate (`src/lib.rs`) plus a thin binary (`src/main.rs`). Modules:

| Module | Role |
|---|---|
| `src/index/mod.rs` | Core `Hnsw` type, construction/search/deletion/repair, `Snapshot` abstraction, generic search routines |
| `src/distance.rs` | `Metric` enum, runtime kernel selection, NEON/AVX2/scalar kernels, `normalize()` |
| `src/persist.rs` | `ANVIDX01` writer/parser, `load_index` (RAM rebuild), `MmapIndex` (zero-copy read-only view) |
| `src/data.rs` | `Dataset` (row-major `f32`), `GenKind` generators, `ANVDSET1` cache, MNIST loader |
| `src/groundtruth.rs` | Exact brute-force k-NN (rayon), GT disk cache |
| `src/harness.rs` | All benchmark suites and their CSV schemas |
| `src/util.rs` | `OrdF32` NaN-total-order heap key, `peak_rss_bytes` (getrusage), `CsvWriter`, `splitmix_seed` |
| `src/main.rs` | clap CLI (`annctl`): subcommands + `selftest` |

**Key data structures**

- Vectors live in `RwLock<Vec<Arc<[f32]>>>`; nodes in `RwLock<Vec<Arc<NodeCell>>>` where `NodeCell = { alive: AtomicBool, layers: RwLock<Vec<EdgeList>> }` and an `EdgeList` is an immutable `Arc<[u32]>` replaced wholesale on update (copy-on-write). Slot ids are `u32`; deleted slots go onto a free list.
- `MetaState` behind a `Mutex` holds the construction RNG, free list, pending-repair queue, and alive count — the single serialization point for writers. Entry point and max level are atomics.
- A `Snapshot` trait (`distance_from`, `for_each_edge`, `is_alive`, `entry`, `max_level`) has two implementations: `LiveSnap` (shared locks over the live tables) and `MmapSnap` (raw pointer casts into the page-aligned mmap). One search implementation — `greedy_descent` (ef=1 walk on upper layers) + `search_layer` (beam with min-heap candidates/max-heap results, hnswlib termination rule) + `knn_search` — serves both.
- Visited-set dedup uses a thread-local scratch vector with wrapping epoch stamps instead of clearing between queries.
- Deletion repair (`flush_repairs`) runs five passes: strip dead ids recording in-neighborhoods → chain each dying node's neighborhood sorted by distance to it → lazy trim of over-cap lists → slot recycling/entry replacement → `patch_connectivity()`, which stitches any still-unreachable node to its globally nearest reachable anchor (scan capped at 4096 anchors; counted in `patches_total`).

**Why this shape**: the COW edge lists let readers hold only momentary guards while writers replace whole adjacency arrays, avoiding lock-held traversals; the `Snapshot` trait keeps the hot search loop monomorphic over storage backend; ground-truth and dataset caches make repeated harness invocations comparable.

## Requirements

- Rust toolchain, edition 2021. Verified building with **rustc/cargo 1.94.1** (any recent 1.7x+ should work; `div_ceil` requires ≥ 1.73).
- Crates (see `Cargo.toml`): `anyhow 1`, `clap 4` (derive), `rand 0.8` (`small_rng`), `rand_distr 0.4`, `rayon 1`, `memmap2 0.9`, `libc 0.2`.
- OS/arch notes: NEON path targets aarch64; AVX2+FMA runtime-detected on x86_64; scalar elsewhere. `save_index` assumes a little-endian host. `peak_rss_bytes` handles macOS (bytes) vs Linux (KiB) `ru_maxrss`. First-time MNIST use needs network access plus system `curl` and `gzip`.

## Build & Setup

Verified commands (this machine: Apple M5, macOS, rustc 1.94.1):

```sh
cargo build --release          # -> target/release/ann   (~7 s clean deps warm)
cargo test --release           # 16 passed; 0 failed
```

The release profile uses `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`.

## Usage

Binary name is `ann` (clap displays it as `annctl`). Global flags: `--results-dir` (default `results`), `--cache-dir` (default `cache`).

Fast end-to-end smoke of every suite at reduced sizes:

```sh
cargo run --release -- selftest
```

Recall@k vs QPS frontier against exact brute force (synthetic clustered data; `--mmap` also saves, reopens via mmap, and re-sweeps):

```sh
cargo run --release -- frontier --kind clustered --n 20000 --dim 8 --clusters 50 \
    --seed 7 --metric l2 --k 10 --queries 200 --m 16 --efc 200 \
    --efs 8,16,24,32,48,64,96,128,192,256 --mmap
```

Same frontier on real MNIST pixel vectors (auto-downloads once into `cache/`):

```sh
cargo run --release -- frontier --real mnist --n 10000 --k 10 --queries 200
```

Filtered recall: ACORN traversal vs naive post-filter at selectivities 0.5/0.1/0.01:

```sh
cargo run --release -- filter --n 12000 --dim 32 --clusters 60 --k 10 \
    --queries 300 --selectivities 0.5,0.1,0.01 --efs 64,128,256
```

Long-horizon insert/delete churn with periodic recall checkpoints, compared at the end against a from-scratch rebuild of identical content:

```sh
cargo run --release -- churn --base-n 8000 --dim 32 --ops 80000 --checkpoints 4
```

Build-time/memory scaling:

```sh
cargo run --release -- scaling --sizes 500,5000,50000 --dim 64
```

Connectivity audit under progressive deletion:

```sh
cargo run --release -- connectivity --n 6000 --dim 16 --fractions 0.3,0.6,0.9
```

Concurrency stress (parallel readers validated every query while a writer interleaves inserts/deletes/repairs):

```sh
cargo run --release -- stress --readers 4 --secs 30 --window 4000 --dim 32 --ef 48
```

Library API sketch (as exercised by the tests):

```rust
use ann::distance::Metric;
use ann::index::{Hnsw, Params};

let idx = Hnsw::new(16, Metric::L2, Params { m: 16, ef_construction: 200, ..Default::default() });
let id = idx.insert(&vec);
let hits = idx.search(&query, /*k*/ 10, /*ef*/ 64);            // Vec<(id, dist)> ascending
idx.delete(id);                                                 // instant tombstone
let stats = idx.flush_repairs();                                // physical repair; stats.unreachable_after == 0
let hits = idx.search_filtered(&q, 10, 256, &|id| passes[id]);  // ACORN-style
ann::persist::save_index(&idx, "idx.bin")?;
let ram = ann::persist::load_index("idx.bin")?;                 // exact reload, no re-insertion
let mm  = ann::persist::MmapIndex::open("idx.bin")?;            // zero-copy read-only search
```

Each benchmark writes a CSV under `results/` (e.g. `frontier_<dataset>.csv` with columns `dataset,n,dim,metric,k,m,efc,mode,ef,recall,qps,p50_us,p99_us`). Datasets and ground truth cache under `cache/`.

## Running Tests & Benchmarks

Commands actually run in the session that produced the numbers below:

```sh
cargo test --release                                   # correctness suite
cargo run --release -- selftest                        # miniature run of all six suites
cargo run --release -- frontier --kind clustered --n 20000 --dim 8 --clusters 50 --seed 7 --k 10 --queries 200 --m 16 --efc 200 --mmap
cargo run --release -- frontier --real mnist --n 10000 --k 10 --queries 200 --m 16 --efc 200
cargo run --release -- filter --n 12000 --dim 32 --clusters 60 --k 10 --queries 300
cargo run --release -- churn --base-n 3000 --dim 32 --clusters 40 --ops 6000 --checkpoints 3
cargo run --release -- scaling --sizes 1000,10000 --dim 64
cargo run --release -- connectivity --n 6000 --dim 16
cargo run --release -- stress --readers 4 --secs 10 --window 4000 --dim 32 --ef 48
```

## Measured Results

All numbers below were produced by the author of this README on an Apple M5 (10 cores, NEON kernel active), macOS, rustc 1.94.1, release profile, during the documentation session. Anything not reproduced here is labeled *unmeasured*.

**Tests**: `cargo test --release`: **16 passed, 0 failed** (5 distance-kernel, 2 util, 8 index-core, 1 persistence roundtrip), ~1.2 s wall.

**Frontier, clustered L2** (`n=19800 train`, d=8, k=10, M=16, efc=200, 200 queries): build 1.14 s, peak RSS 44 MB, index ≈ 5.7 MB, mean deg₀ 32, ≤ 4 levels. Selected points:

| mode | ef | recall@10 | QPS | p50 | p99 |
|---|---|---|---|---|---|
| ram | 8 | 0.9930 | 409,301 | 2.4 µs | 3.6 µs |
| ram | 16 | 1.0000 | 285,585 | 3.4 µs | 5.5 µs |
| ram | 96 | 1.0000 | 72,605 | 13.6 µs | 18.7 µs |
| ram | 256 | 1.0000 | 31,509 | 31.4 µs | 39.2 µs |
| mmap | 8 | 0.9930 | 539,284 | 1.8 µs | 3.0 µs |
| mmap | 64 | 1.0000 | 128,061 | 7.6 µs | 11.8 µs |
| mmap | 256 | 1.0000 | 46,656 | 21.2 µs | 27.8 µs |

Index file on disk: 3.3 MB (vectors + graph).

**Frontier, MNIST raw pixels** (n=9800, d=784, L2, k=10, M=16, efc=200, 200 queries): build 3.31 s, peak RSS 122 MB, index ≈ 31.8 MB, ≤ 3 levels. Selected points (RAM):

| ef | recall@10 | QPS | p50 | p99 |
|---|---|---|---|---|
| 8 | 0.9870 | 43,235 | 21.8 µs | 48.6 µs |
| 32 | 0.9985 | 21,816 | 43.6 µs | 90.7 µs |
| 64 | 0.9990 | 13,693 | 67.4 µs | 143.0 µs |
| 256 | 1.0000 | 4,551 | 209.0 µs | 411.1 µs |

**Filtered search** (clustered, n=11700 train, d=32, k=10, 300 queries; actual selectivities shown):

| selectivity | method | ef | recall | QPS |
|---|---|---|---|---|
| 0.4973 | postfilter | 64 | 1.0000 | 95,802 |
| 0.0964 | ACORN traversal | 64 | 1.0000 | 13,593 |
| 0.0964 | postfilter | 64 | 0.6203 | 95,610 |
| 0.0097 | ACORN traversal | 64 | 1.0000 | 1,464 |
| 0.0097 | ACORN traversal | 256 | 1.0000 | 869 |
| 0.0097 | postfilter | 64 | 0.0627 | 95,541 |

At ~1% selectivity, ACORN traversal reaches full recall where naive post-filter collapses below 0.08.

**Deletion/connectivity** (clustered n=6000, d=16, M=16, efc=200): after deleting 30% / 60% / 90% of nodes (with repairs flushed), unreachable-from-entry stayed **0** and weak components **1** at every checkpoint; mean deg₀ fell 32.00 → 17.88 at 90% deleted.

**Churn vs fresh rebuild** (base 3000, d=32, 40 clusters, 6000 alternating delete/insert ops, ef_q=64): initial recall 0.8975 → final churned recall **0.9180** vs fresh rebuild on identical content **0.9575** (delta −0.0395; fresh build 0.2 s); unreachable = 0 throughout.

**Scaling** (uniform Gaussian, d=64, M=16, efc=200): n=1000 → build 0.08 s, 12,261 inserts/s, peak RSS 4 MB, index est. 0.5 MB, recall@10 = 1.000; n=10000 → build 1.30 s, 7,668 inserts/s, peak RSS 13 MB (Δ ≈ 5 MB), index est. 5.0 MB vs 2.4 MB raw vectors, recall@10 = 0.988 at ef_q=64.

**Concurrency stress** (4 readers, 10 s, window ≈ 4000, d=32, ef 48): 894,558 reader queries, 7,762 inserts, 4,425 deletes, 362 repair flushes, **0 violations** (result ordering, size, and top-hit distance consistency checked on every query), final unreachable = 0.

**Selftest**: prints `SELFTEST OK` (all six suites green at reduced sizes; its own numbers appear in the console transcript above and are superseded by the full-size runs listed here).

*Unmeasured here*: x86_64/AVX2 kernel performance, Linux behavior, the default-size churn run (`--ops 80000`) and 50k-point scaling run, cosine/dot frontiers, `extend_candidates` ablation, and the historical logs already present in `logs/` (not regenerated in this session).

## Fixed during documentation

One minimal fix was required to make the documented commands work:

1. **`src/index/tests.rs:253`** — `assert!(stats.components_after <= 1)` referenced a field `components_after` that does not exist on `RepairStats` (available fields: `removed`, `chain_edges_added`, `unreachable_after`, `patches_applied`, `elapsed_us`), failing compilation of the test target with E0609. Replaced with `assert_eq!(stats.unreachable_after, 0)`, which preserves (and sharpens) the assertion's intent: the repair pass must leave every alive node reachable from the entry point. No production source was changed.

## Limitations & Known Issues

- **Single writer**: all mutations serialize on one mutex; there is no sharded or lock-free write path. Readers scale, writers do not.
- **Compiler warnings**: the crate builds with 13 warnings (dead code such as `harness::parse_list`, the never-read `Header.rec_off_tbl` field, and assorted unused imports). Cosmetic; left untouched per documentation-only scope.
- **Endianness**: `save_index` asserts a little-endian host; big-endian machines cannot write (or correctly read) `ANVIDX01`/`ANVDSET1`.
- **Ground-truth cache fingerprint** is a sampled FNV-style hash over ~512 floats, not a content-addressed checksum; adversarially distinct datasets sharing a prefix could collide (practically irrelevant for the harness).
- **`patch_connectivity` quality heuristic**: the nearest-reachable-anchor scan caps at 4096 candidates, so patched edges may be suboptimal shortcuts on very large graphs (patch count is exposed via `patches_total`).
- **Churn cost**: long churn can trail a fresh rebuild (measured −0.04 at moderate scale; −0.14 on the tiny selftest-sized run where per-node repair overhead dominates). There is no periodic background re-embedding/rebuild mechanism.
- **mmap index is read-only**: `MmapIndex` supports search only — no inserts, deletes, or repairs over a mapped file.
- **Dataset coverage**: only synthetic generators and MNIST are wired in; no fvecs/ivecs/HDF5 loaders and no integration with the standard `ann-benchmarks` harness.
- **`memory_estimate()`** is a rough structural estimate (ids + amortized Arc headers), not an allocator-accurate measurement; peak RSS comes from `getrusage`, which includes transient scratch and allocator slack.
- **MNIST ingestion** shells out to system `curl` and `gzip` and fails clearly offline; there is no built-in HTTP client.
- **Cosine storage**: vectors are stored unit-normalized, so `get_vector` returns normalized copies, not the originals.
