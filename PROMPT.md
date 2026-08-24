# Build: an approximate nearest-neighbor index with a rigorously measured recall/latency/memory frontier

Implement a graph-based approximate nearest neighbor search index (HNSW or a variant you defend) from scratch: construction, search, incremental insertion, and deletion — with a full recall-vs-latency-vs-memory characterization against exact brute-force ground truth, not vendor-quoted numbers.

## Why brutal
- The construction algorithm has real subtleties: neighbor selection heuristics that maintain graph navigability, layer assignment, and entry point selection all interact, and a naive implementation is either much slower to build, much worse in recall, or both, than a careful one — and the difference is invisible until you measure against a real baseline.
- Deletion in a proximity graph is notoriously hard: naive tombstoning degrades search quality over time as the graph accumulates dead-end paths through deleted nodes, and true deletion (physically repairing the graph's connectivity) risks disconnecting the graph if done wrong.
- Recall at fixed latency is workload- and data-distribution-dependent. Reporting one number on one dataset is close to meaningless; a real characterization requires multiple datasets with different dimensionality and clustering structure.
- Filtered search (nearest neighbors matching a predicate) breaks naive graph traversal, since the graph's shortcuts were built assuming no filtering; correct filtered search needs a real strategy, not just "search then filter" which craters recall under selective filters.

## Requirements
1. Full HNSW-family construction and search: multi-layer graph, configurable M/efConstruction/efSearch, correct neighbor-selection heuristic (not naive nearest-M).
2. Incremental insertion without requiring a full rebuild, with measured graph quality degradation (if any) versus a from-scratch build at the same final size.
3. True deletion with graph repair, not just tombstoning — and report search quality over a long insert/delete churn sequence to show it doesn't degrade.
4. Filtered search supporting an arbitrary predicate over associated metadata, with a real strategy (not naive post-filtering) and measured recall under selective filters (e.g., 1% of the dataset passes the filter).
5. Multiple distance metrics (L2, cosine, inner product) with SIMD-accelerated distance computation.
6. Memory-mapped or on-disk operation for datasets larger than RAM, with reported performance versus fully in-memory.
7. Concurrent reads during construction/insertion, correctness verified under concurrency stress.

## Harness and tests
- **Recall-vs-latency frontier against exact brute force, the centerpiece:** for at least three datasets of meaningfully different character (low-dimensional clustered, high-dimensional near-uniform, and a real embedding dataset), compute exact k-NN ground truth via brute force, then sweep efSearch and plot the full recall@k versus queries-per-second curve against that ground truth. Report the curve, not a single cherry-picked point.
- **Churn degradation test:** perform a long sequence of interleaved insertions and deletions (e.g., 10x the base dataset size in churned operations) and re-measure the recall/latency curve; compare against a from-scratch index at the same final content to quantify degradation from incremental operations and deletion.
- **Filtered recall:** measure recall specifically under selective filters (1%, 10%, 50% pass rate) against exact filtered brute force; naive post-filter approaches should visibly collapse at high selectivity — show whether yours does or doesn't, honestly.
- **Graph connectivity audit:** after heavy deletion, verify the graph remains fully connected (or report the disconnected fraction) — this is where naive deletion implementations quietly break.
- **Memory and build-time scaling:** report index construction time and memory versus dataset size across at least 3 orders of magnitude, and compare against brute-force memory as a baseline.
- **Concurrency stress:** parallel queries during concurrent insertion, checked with a race detector and for any crash or corrupted result, over a long stress run.

## Deliverable
A complete, buildable implementation plus the verification harness as a runnable CLI. Use git and commit incrementally so progress is inspectable. Write a README stating: the architecture and why you chose it, the invariants you rely on, your measured results against ground truth or the reference implementation, and an explicit limits section — what this cannot do, and why. Any number in the README you did not actually measure must be labeled unmeasured. Never report a metric you did not compute.

Scope note: this is a multi-day-sized problem for a human team. Do not deliver a sketch, a skeleton, a subset, or a "production-ready foundation". Build the real thing, run the harness, fix what it finds, and iterate until the numbers are genuinely good.

DO NOT ASK ME ANY QUESTIONS. MAKE ASSUMPTIONS. DO NOT STOP UNTIL YOU ARE CONVICTED OF THE PERFECTION OF YOUR WORK
