//! Core HNSW-family index: multi-layer proximity graph with diversity-preserving
//! neighbor selection, incremental insertion, true deletion with neighborhood
//! reconnection repair, predicate-aware traversal, and concurrent-safe reads.
//!
//! Concurrency model (see README): writes (insert/delete/repair) serialize on a
//! writer mutex; readers take short-lived shared locks on the vector table and
//! node table plus copy-on-write edge lists, so queries proceed concurrently
//! with construction and observe either old or new topology, never torn state.

use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};

use crate::distance::{make_dist_fn, Metric, DistFn};
use crate::util::{splitmix_seed, Cand, OrdF32};
use rand::SeedableRng;

#[cfg(test)]
mod tests;

pub const DEFAULT_M: usize = 16;
pub const MAX_LEVEL_CAP: i32 = 32;

#[derive(Clone, Debug)]
pub struct Params {
    /// Max connections per node per layer above layer 0.
    pub m: usize,
    /// Max connections at layer 0 (defaults to 2*m when None).
    pub m0: Option<usize>,
    /// Beam width used during construction.
    pub ef_construction: usize,
    /// Base seed for layer assignment.
    pub seed: u64,
    /// Backfill pruned slots in neighbor selection (hnswlib "keepPrunedConnections").
    pub keep_pruned: bool,
    /// Algorithm 3 extension: enrich candidate pool with neighbors-of-neighbors
    /// before selection. Helps strongly clustered data; costs build time.
    pub extend_candidates: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            m: DEFAULT_M,
            m0: None,
            ef_construction: 200,
            seed: 0x5EED_1234,
            keep_pruned: true,
            extend_candidates: false,
        }
    }
}

impl Params {
    #[inline]
    pub fn m_max(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m0.unwrap_or(self.m * 2).max(2)
        } else {
            self.m.max(2)
        }
    }
}

type EdgeList = Arc<[u32]>;

pub(crate) struct NodeCell {
    pub(crate) alive: AtomicBool,
    /// layers[l]: undirected adjacency at layer l, updated copy-on-write.
    pub(crate) layers: RwLock<Vec<EdgeList>>,
}

pub(crate) struct MetaState {
    pub(crate) rng: rand::rngs::SmallRng,
    pub(crate) free_ids: Vec<u32>,
    pub(crate) pending_repairs: Vec<u32>,
    pub(crate) n_alive: usize,
}

pub struct Hnsw {
    pub params: Params,
    dim: usize,
    metric: Metric,
    pub(crate) dist: DistFn,

    pub(crate) vecs: RwLock<Vec<Arc<[f32]>>>,
    pub(crate) cells: RwLock<Vec<Arc<NodeCell>>>,
    pub(crate) meta: Mutex<MetaState>,
    entry: AtomicU32,
    max_level: AtomicI32,
    patches_total: AtomicUsize,
    /// Cosine mode stores unit-normalized vectors; kernels reduce to dot products.
    normalized: bool,
}

/// Read-only view over a graph snapshot; one search implementation serves the
/// live index and the memory-mapped frozen index alike.
pub trait Snapshot {
    fn distance_from(&self, q: &[f32], id: u32) -> f32;
    fn for_each_edge(&self, id: u32, layer: usize, f: &mut dyn FnMut(u32));
    fn is_alive(&self, id: u32) -> bool;
    fn entry(&self) -> u32;
    fn max_level(&self) -> i32;
}

impl Hnsw {
    pub fn new(dim: usize, metric: Metric, params: Params) -> Hnsw {
        assert!(dim > 0, "dim must be > 0");
        assert!(params.m >= 2, "M must be >= 2");
        let seed = splitmix_seed(params.seed, 0xA11C);
        Hnsw {
            normalized: metric == Metric::Cosine,
            metric,
            dim,
            dist: make_dist_fn(metric),
            params,
            vecs: RwLock::new(Vec::new()),
            cells: RwLock::new(Vec::new()),
            meta: Mutex::new(MetaState {
                rng: rand::rngs::SmallRng::seed_from_u64(seed),
                free_ids: Vec::new(),
                pending_repairs: Vec::new(),
                n_alive: 0,
            }),
            entry: AtomicU32::new(u32::MAX),
            max_level: AtomicI32::new(-1),
            patches_total: AtomicUsize::new(0),
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn metric(&self) -> Metric {
        self.metric
    }
    pub fn normalized_storage(&self) -> bool {
        self.normalized
    }
    pub fn entry_point(&self) -> u32 {
        self.entry.load(Ordering::Acquire)
    }
    pub fn top_level(&self) -> i32 {
        self.max_level.load(Ordering::Acquire)
    }
    pub fn normalized(&self) -> bool {
        self.normalized
    }
    pub(crate) fn set_entry_and_level(&self, entry: u32, level: i32) {
        self.entry.store(entry, Ordering::Release);
        self.max_level.store(level, Ordering::Release);
    }
    pub fn len(&self) -> usize {
        self.meta.lock().unwrap().n_alive
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn total_slots(&self) -> usize {
        self.cells.read().unwrap().len()
    }

    #[inline]
    fn prepare_query(&self, q: &[f32]) -> Vec<f32> {
        assert_eq!(q.len(), self.dim, "query dim mismatch");
        let mut v = q.to_vec();
        if self.normalized {
            crate::distance::normalize(&mut v);
        }
        v
    }

    // ------------------------------------------------------------------
    // Insertion
    // ------------------------------------------------------------------

    /// Insert one vector; returns its id. Serialized with other writers;
    /// concurrent readers are unaffected.
    pub fn insert(&self, v: &[f32]) -> u32 {
        let mut meta = self.meta.lock().unwrap();
        self.insert_locked(&mut meta, v)
    }

    fn insert_locked(&self, meta: &mut MetaState, v: &[f32]) -> u32 {
        let q = self.prepare_query(v);

        // Allocate id (recycling freed slots) and draw the layer assignment:
        // geometric distribution floor(-ln(U)/ln(M)).
        let id = match meta.free_ids.pop() {
            Some(id) => id,
            None => {
                let mut cells = self.cells.write().unwrap();
                let id = cells.len() as u32;
                cells.push(Arc::new(NodeCell {
                    alive: AtomicBool::new(false),
                    layers: RwLock::new(Vec::new()),
                }));
                id
            }
        };
        let level = self.draw_level(meta);

        // Publish vector before making the node reachable.
        {
            let mut vecs = self.vecs.write().unwrap();
            if id as usize >= vecs.len() {
                debug_assert_eq!(id as usize, vecs.len());
                vecs.push(Arc::from(q.clone().into_boxed_slice()));
            } else {
                vecs[id as usize] = Arc::from(q.clone().into_boxed_slice());
            }
        }

        // Initialize cell structure; mark alive last so readers never see an
        // alive node without its layer skeleton in place.
        {
            let cell = self.cells.read().unwrap()[id as usize].clone();
            *cell.layers.write().unwrap() =
                vec![EdgeList::from(Vec::<u32>::new().into_boxed_slice()); level as usize + 1];
            cell.alive.store(true, Ordering::Release);
        }
        meta.n_alive += 1;

        let cur_max = self.max_level.load(Ordering::Acquire);
        let entry_id = self.entry.load(Ordering::Acquire);

        if entry_id == u32::MAX || cur_max < 0 {
            self.entry.store(id, Ordering::Release);
            self.max_level.store(level, Ordering::Release);
            return id;
        }

        let snap = LiveSnap::new(self);
        let mut ep_d = snap.distance_from(&q, entry_id);
        let mut eps: Vec<(f32, u32)> = vec![(ep_d, entry_id)];

        // Phase 1: greedy descent (ef = 1) through layers above `level`.
        let mut lc = cur_max;
        while lc > level {
            let (d, e) = greedy_descent(&snap, &q, &eps, lc);
            eps.clear();
            eps.push((d, e));
            lc -= 1;
        }

        // Phase 2: beam search + connect on layers min(level, cur_max)..=0.
        let mut lc = level.min(cur_max);
        loop {
            let mut w =
                search_layer(&snap, &q, &eps, self.params.ef_construction, lc, &(|_| true));
            if w.is_empty() {
                // Degenerate: nothing else alive at this layer. Skip linking;
                // keep traversal state consistent for lower layers.
                eps = Vec::new();
                if lc == 0 {
                    break;
                }
                lc -= 1;
                continue;
            }
            let m_cap = self.params.m_max(lc as usize);

            let mut pool = w.clone();
            if self.params.extend_candidates {
                let base: Vec<u32> = pool.iter().map(|c| c.1).collect();
                let mut extra: Vec<(f32, u32)> = Vec::new();
                for e in base {
                    snap.for_each_edge(e, lc as usize, &mut |nb| {
                        if !pool.iter().any(|c| c.1 == nb)
                            && !extra.iter().any(|c| c.1 == nb)
                        {
                            let d = snap.distance_from(&q, nb);
                            extra.push((d, nb));
                        }
                    });
                }
                pool.extend(extra);
            }

            let selected = self.select_neighbors(&q, &pool, m_cap, self.params.keep_pruned);
            {
                let cell = self.cells.read().unwrap()[id as usize].clone();
                cell.layers.write().unwrap()[lc as usize] =
                    selected.iter().copied().collect::<Vec<u32>>().into();
            }
            for &e in &selected {
                self.link_undirected(e, id, lc as usize);
            }

            eps = w;
            if lc == 0 {
                break;
            }
            lc -= 1;
        }

        if level > cur_max {
            self.entry.store(id, Ordering::Release);
            self.max_level.store(level, Ordering::Release);
        }
        id
    }
    fn draw_level(&self, meta: &mut MetaState) -> i32 {
        let ml = 1.0f64 / (self.params.m as f64).ln();
        let r: f64 = rand::Rng::gen(&mut meta.rng);
        let lvl = (-r.ln() * ml).floor() as i32;
        lvl.clamp(0, MAX_LEVEL_CAP)
    }

    /// Add undirected edge anchor-other at `layer`, pruning anchor's list with
    /// the diversity heuristic when over capacity.
    fn link_undirected(&self, anchor: u32, other: u32, layer: usize) {
        let cell = self.cells.read().unwrap()[anchor as usize].clone();
        let cap = self.params.m_max(layer);
        {
            let mut guard = cell.layers.write().unwrap();
            let list = &guard[layer];
            if list.contains(&other) {
                return;
            }
            if list.len() < cap {
                let mut v = list.to_vec();
                v.push(other);
                guard[layer] = v.into();
                return;
            }
        }
        // Over capacity: rebuild via heuristic centered at `anchor`.
        let center_arc: Arc<[f32]> = self.vecs.read().unwrap()[anchor as usize].clone();
        let center: &[f32] = &center_arc;
        let pool: Vec<(f32, u32)> = {
            let guard = cell.layers.read().unwrap();
            let vecs = self.vecs.read().unwrap();
            guard[layer]
                .iter()
                .map(|&e| ((self.dist)(center, &vecs[e as usize]), e))
                .collect()
        };
        let d_other = {
            let vecs = self.vecs.read().unwrap();
            (self.dist)(center, &vecs[other as usize])
        };
        let mut pool = pool;
        pool.push((d_other, other));
        let kept = self.select_neighbors(center, &pool, cap, self.params.keep_pruned);
        cell.layers.write().unwrap()[layer] =
            kept.into_iter().collect::<Vec<u32>>().into();
    }

    /// Diversity-preserving neighbor selection (Malkov & Yashunin, Algorithm 4).
    /// Candidate e joins only if it is closer to the base point than to every
    /// already-selected neighbor; pruned candidates backfill remaining slots
    /// when `keep_pruned` is set (ascending distance order).
    pub(crate) fn select_neighbors(
        &self,
        _base: &[f32],
        pool: &[(f32, u32)],
        m: usize,
        keep_pruned: bool,
    ) -> Vec<u32> {
        let mut sorted: Vec<(f32, u32)> = pool.to_vec();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

        let vecs = self.vecs.read().unwrap();
        let mut selected: Vec<u32> = Vec::with_capacity(m);
        let mut discarded: Vec<u32> = Vec::new();

        for &(d_e, e) in &sorted {
            if selected.len() >= m {
                break;
            }
            let ev: &[f32] = &vecs[e as usize];
            let ok = selected.iter().all(|&r| (self.dist)(ev, &vecs[r as usize]) >= d_e);
            if ok {
                selected.push(e);
            } else {
                discarded.push(e);
            }
        }
        if keep_pruned && selected.len() < m {
            for &e in discarded.iter().take(m - selected.len()) {
                selected.push(e);
            }
        }
        selected
    }

    // ------------------------------------------------------------------
    // Search
    // ------------------------------------------------------------------

    /// k-NN search with beam width `ef` (ef >= k recommended). Resilient to
    /// entry-point churn: retries with a fresh snapshot if the latched entry
    /// died mid-flight, with a last-resort seeded descent.
    pub fn search(&self, q: &[f32], k: usize, ef: usize) -> Vec<(u32, f32)> {
        self.search_impl(q, k, ef, &|_| true)
    }

    /// Filtered k-NN (ACORN-style): beam expands through ALL nodes, preserving
    /// shortcut connectivity; only predicate-passing ALIVE nodes enter results.
    pub fn search_filtered<F: Fn(u32) -> bool>(
        &self,
        q: &[f32],
        k: usize,
        ef: usize,
        pred: &F,
    ) -> Vec<(u32, f32)> {
        self.search_impl(q, k, ef, pred)
    }

    fn search_impl<F: Fn(u32) -> bool>(
        &self,
        q: &[f32],
        k: usize,
        ef: usize,
        pred: &F,
    ) -> Vec<(u32, f32)> {
        let qq = self.prepare_query(q);
        for _attempt in 0..3 {
            let snap = LiveSnap::new(self);
            let res = knn_search(&snap, &qq, k, ef, pred, None);
            if !res.is_empty() || self.len() == 0 {
                return res;
            }
            // Entry likely died between snapshot and traversal; retry fresh.
        }
        if let Some(seed) = self.first_alive_node() {
            let snap = LiveSnap::new(self);
            return knn_search(&snap, &qq, k, ef, pred, Some(seed));
        }
        Vec::new()
    }

    /// Naive baseline: ordinary unfiltered search, then filter. Collapses under
    /// selective filters; harness measures it side-by-side.
    pub fn search_postfilter<F: Fn(u32) -> bool>(
        &self,
        q: &[f32],
        k_pass: usize,
        ef: usize,
        pred: &F,
    ) -> Vec<(u32, f32)> {
        let oversample = (k_pass.saturating_mul(8)).clamp(k_pass, ef.max(k_pass));
        let hits = self.search(q, oversample, ef);
        hits.into_iter().filter(|(id, _)| pred(*id)).take(k_pass).collect()
    }

    // ------------------------------------------------------------------
    // Deletion
    // ------------------------------------------------------------------

    /// Tombstone `id` and queue physical repair. Readers stop returning it
    /// immediately; connectivity holds meanwhile because the tombstoned node's
    /// edges persist until the batched repair rewires around it. If the entry
    /// point dies, a replacement is chosen synchronously so readers never latch
    /// onto a doomed entry for long.
    pub fn delete(&self, id: u32) -> bool {
        let mut meta = self.meta.lock().unwrap();
        let cells = self.cells.read().unwrap();
        let Some(cell) = cells.get(id as usize) else {
            return false;
        };
        if !cell.alive.swap(false, Ordering::AcqRel) {
            return false;
        }
        meta.n_alive -= 1;
        meta.pending_repairs.push(id);
        let was_entry = self.entry.load(Ordering::Acquire) == id;
        drop(cells);
        if was_entry {
            if meta.n_alive == 0 {
                self.entry.store(u32::MAX, Ordering::Release);
                self.max_level.store(-1, Ordering::Release);
            } else if let Some((lv, new)) = self.pick_entry_replacement() {
                self.entry.store(new, Ordering::Release);
                self.max_level.store(lv, Ordering::Release);
            }
        }
        if meta.pending_repairs.len() >= REPAIR_BATCH_THRESHOLD {
            self.flush_repairs_locked(&mut meta);
        }
        true
    }

    /// Highest-level alive node (linear scan; called rarely).
    fn pick_entry_replacement(&self) -> Option<(i32, u32)> {
        let cells = self.cells.read().unwrap();
        let mut best: Option<(i32, u32)> = None;
        for (uid, cell) in cells.iter().enumerate() {
            if !cell.alive.load(Ordering::Acquire) {
                continue;
            }
            let lv = cell.layers.read().unwrap().len() as i32 - 1;
            if best.map_or(true, |(bl, _)| lv > bl) {
                best = Some((lv, uid as u32));
            }
        }
        best
    }

    pub(crate) fn first_alive_node(&self) -> Option<u32> {
        let cells = self.cells.read().unwrap();
        cells
            .iter()
            .position(|c| c.alive.load(Ordering::Acquire))
            .map(|p| p as u32)
    }

    /// Debug/diagnostic: true if alive node has no layer-0 edges.
    pub fn node_is_orphan(&self, id: u32) -> bool {
        let cells = self.cells.read().unwrap();
        let cell = &cells[id as usize];
        if !cell.alive.load(Ordering::Acquire) {
            return false;
        }
        let g = cell.layers.read().unwrap();
        g.first().map_or(true, |l| l.is_empty())
    }

    /// Total connectivity patches applied since construction (diagnostic).
    pub fn patches_total(&self) -> usize {
        self.patches_total.load(Ordering::Relaxed)
    }

    /// Stored copy of a vector (post-normalization when metric=cosine).
    pub fn get_vector(&self, id: u32) -> Option<Vec<f32>> {
        let vecs = self.vecs.read().unwrap();
        vecs.get(id as usize).map(|a| a.to_vec())
    }

    /// Rough resident-memory estimate of the index structure (vectors +
    /// adjacency + per-slot overhead), excluding transient scratch.
    pub fn memory_estimate(&self) -> u64 {
        let cells = self.cells.read().unwrap();
        let vecs = self.vecs.read().unwrap();
        let mut bytes: u64 = (vecs.len() * self.dim * 4) as u64;
        for c in cells.iter() {
            let g = c.layers.read().unwrap();
            for l in g.iter() {
                bytes += (l.len() * 4 + 16) as u64; // ids + Arc fat header amortized
            }
            bytes += (g.len() * 24 + 96) as u64; // RwLock + Vec + AtomicBool + Arc header
        }
        bytes
    }

    /// Physically unlink all tombstones and reconnect their neighborhoods.
    pub fn flush_repairs(&self) -> RepairStats {
        let mut meta = self.meta.lock().unwrap();
        self.flush_repairs_locked(&mut meta)
    }

    fn flush_repairs_locked(&self, meta: &mut MetaState) -> RepairStats {
        if meta.pending_repairs.is_empty() {
            return RepairStats::default();
        }
        let dead: Vec<u32> = std::mem::take(&mut meta.pending_repairs);
        let t0 = std::time::Instant::now();
        let dead_set: std::collections::HashSet<u32> = dead.iter().copied().collect();

        // Pass 1: strip dead ids from every live edge list; record in-neighborhoods.
        let mut nbr_map: HashMap<(u32, usize), Vec<u32>> = HashMap::new();
        {
            let cells = self.cells.read().unwrap();
            for (uid, cell) in cells.iter().enumerate() {
                let uid = uid as u32;
                if !cell.alive.load(Ordering::Acquire) && !dead_set.contains(&uid) {
                    continue; // corpse: already cleared
                }
                let mut guard = cell.layers.write().unwrap();
                for (l, list) in guard.iter_mut().enumerate() {
                    if list.iter().any(|e| dead_set.contains(e)) {
                        let kept: Vec<u32> =
                            list.iter().copied().filter(|e| !dead_set.contains(e)).collect();
                        for d in list.iter() {
                            if dead_set.contains(d) && !dead_set.contains(&uid) {
                                nbr_map.entry((*d, l)).or_default().push(uid);
                            }
                        }
                        *list = kept.into();
                    }
                }
            }
        }

        // Pass 2: chain each dying node's surviving neighborhood together.
        // Any former path x->v->y is replaced by a path through the chained
        // neighborhood N(v); global connectivity is therefore preserved.
        let mut chain_edges: usize = 0;
        {
            let cells = self.cells.read().unwrap();
            for &d in &dead {
                let corpse_lists_len = cells[d as usize].layers.read().unwrap().len();
                for l in 0..corpse_lists_len {
                    let mut nbrs: Vec<u32> = cells[d as usize].layers.read().unwrap()[l]
                        .iter()
                        .copied()
                        .filter(|e| !dead_set.contains(e))
                        .collect();
                    if let Some(ins) = nbr_map.get(&(d, l)) {
                        for u in ins {
                            if !dead_set.contains(u) && !nbrs.contains(u) {
                                nbrs.push(*u);
                            }
                        }
                    }
                    if nbrs.len() < 2 {
                        continue;
                    }
                    // Order by distance to the dying node so the chain links
                    // spatially close pairs, preserving shortcut quality.
                    let dv_arc: Arc<[f32]> = self.vecs.read().unwrap()[d as usize].clone();
                    let dv: &[f32] = &dv_arc;
                    let keys: Vec<f32> = {
                        let vecs = self.vecs.read().unwrap();
                        nbrs.iter().map(|&u| (self.dist)(dv, &vecs[u as usize])).collect()
                    };
                    let mut order: Vec<usize> = (0..nbrs.len()).collect();
                    order.sort_by(|&a, &b| keys[a].total_cmp(&keys[b]));
                    let sorted: Vec<u32> = order.iter().map(|&i| nbrs[i]).collect();
                    for pair in sorted.windows(2) {
                        if self.add_edge_if_missing(pair[0], pair[1], l) {
                            chain_edges += 1;
                        }
                    }
                }
                *cells[d as usize].layers.write().unwrap() = Vec::new();
            }
        }

        // Pass 3: lazily trim over-capacity lists created by chains.
        {
            let cells = self.cells.read().unwrap();
            let ids: Vec<u32> = (0..cells.len() as u32)
                .filter(|&u| cells[u as usize].alive.load(Ordering::Acquire))
                .collect();
            drop(cells);
            for u in ids {
                self.trim_node_if_overfull(u);
            }
        }

        // Pass 4: recycle slots; fix entry point if it died mid-batch.
        for &d in &dead {
            meta.free_ids.push(d);
        }
        {
            let entry = self.entry.load(Ordering::Acquire);
            if dead_set.contains(&entry) || entry == u32::MAX {
                if meta.n_alive == 0 {
                    self.entry.store(u32::MAX, Ordering::Release);
                    self.max_level.store(-1, Ordering::Release);
                } else if let Some((lv, id)) = self.pick_entry_replacement() {
                    self.entry.store(id, Ordering::Release);
                    self.max_level.store(lv, Ordering::Release);
                }
            }
        }

        // Pass 5: verify entry-reachability; patch stragglers.
        let patched = self.patch_connectivity();
        let (_, unreachable) = self.reachability_from_entry();

        RepairStats {
            removed: dead.len(),
            chain_edges_added: chain_edges,
            unreachable_after: unreachable as u32,
            patches_applied: patched,
            elapsed_us: t0.elapsed().as_micros() as u64,
        }
    }

    /// Add undirected edge a-b at layer if absent. May temporarily exceed M_max
    /// (soft cap); trimmed lazily afterwards.
    fn add_edge_if_missing(&self, a: u32, b: u32, layer: usize) -> bool {
        let cells = self.cells.read().unwrap();
        let ca = &cells[a as usize];
        let cb = &cells[b as usize];
        if !ca.alive.load(Ordering::Acquire) || !cb.alive.load(Ordering::Acquire) {
            return false;
        }
        {
            let la = ca.layers.read().unwrap();
            if la[layer].contains(&b) {
                let lb = cb.layers.read().unwrap();
                if lb[layer].contains(&a) {
                    return false;
                }
                let mut v = lb[layer].to_vec();
                v.push(a);
                drop(lb);
                cb.layers.write().unwrap()[layer] = v.into();
                return false;
            }
        }
        {
            let mut la = ca.layers.write().unwrap();
            let mut va = la[layer].to_vec();
            va.push(b);
            la[layer] = va.into();
        }
        let mut lb = cb.layers.write().unwrap();
        if !lb[layer].contains(&a) {
            let mut v = lb[layer].to_vec();
            v.push(a);
            lb[layer] = v.into();
        }
        true
    }

    /// Trim every over-capacity layer of `id` via the selection heuristic.
    fn trim_node_if_overfull(&self, id: u32) {
        loop {
            let cell = self.cells.read().unwrap()[id as usize].clone();
            if !cell.alive.load(Ordering::Acquire) {
                return;
            }
            let overfull = {
                let g = cell.layers.read().unwrap();
                (0..g.len()).find(|&l| g[l].len() > self.params.m_max(l))
            };
            let Some(layer) = overfull else { return };
            let cap = self.params.m_max(layer);
            let center_arc: Arc<[f32]> = self.vecs.read().unwrap()[id as usize].clone();
            let pool: Vec<(f32, u32)> = {
                let g = cell.layers.read().unwrap();
                let vecs = self.vecs.read().unwrap();
                g[layer]
                    .iter()
                    .map(|&e| ((self.dist)(&center_arc, &vecs[e as usize]), e))
                    .collect()
            };
            let kept = self.select_neighbors(&center_arc, &pool, cap, self.params.keep_pruned);
            cell.layers.write().unwrap()[layer] =
                kept.into_iter().collect::<Vec<u32>>().into();
        }
    }

    /// Forward-reachability from the entry point over directed edges.
    /// This is THE connectivity property for search: a node is findable iff
    /// some path entry -> ... -> node exists. Returns (reachable bitmap,
    /// unreachable alive count).
    pub(crate) fn reachability_from_entry(&self) -> (Vec<bool>, usize) {
        let cells = self.cells.read().unwrap();
        let n = cells.len();
        let mut seen = vec![false; n];
        let entry = self.entry_point();
        let mut reached = 0usize;
        if entry != u32::MAX && cells.get(entry as usize).map_or(false, |c| c.alive.load(Ordering::Acquire)) {
            let mut stack = vec![entry as usize];
            seen[entry as usize] = true;
            reached += 1;
            while let Some(u) = stack.pop() {
                let layers = cells[u].layers.read().unwrap();
                for list in layers.iter() {
                    for &v in list.iter() {
                        let vi = v as usize;
                        if vi < n && !seen[vi] && cells[vi].alive.load(Ordering::Acquire) {
                            seen[vi] = true;
                            reached += 1;
                            stack.push(vi);
                        }
                    }
                }
            }
        }
        let alive_total = cells.iter().filter(|c| c.alive.load(Ordering::Acquire)).count();
        (seen, alive_total.saturating_sub(reached))
    }

    pub fn component_labels_pub(&self) -> (u32, Vec<u32>) {
        self.component_labels()
    }

    /// Undirected weak components (symmetrized adjacency). Kept for diagnostics;
    /// search-correctness uses reachability_from_entry instead.
    pub(crate) fn component_labels(&self) -> (u32, Vec<u32>) {
        let cells = self.cells.read().unwrap();
        let n = cells.len();
        // Build symmetric closure once.
        let mut sym: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (u, cell) in cells.iter().enumerate() {
            let g = cell.layers.read().unwrap();
            for list in g.iter() {
                for &v in list.iter() {
                    let (a, b) = (u as u32, v);
                    sym[a as usize].push(b);
                    sym[b as usize].push(a);
                }
            }
        }
        let mut comp = vec![u32::MAX; n];
        let mut count = 0u32;
        for start in 0..n {
            if !cells[start].alive.load(Ordering::Acquire) || comp[start] != u32::MAX {
                continue;
            }
            comp[start] = count;
            let mut stack = vec![start];
            while let Some(u) = stack.pop() {
                for &v in &sym[u] {
                    let vi = v as usize;
                    if comp[vi] == u32::MAX && cells[vi].alive.load(Ordering::Acquire) {
                        comp[vi] = count;
                        stack.push(vi);
                    }
                }
            }
            count += 1;
        }
        (count, comp)
    }

    /// Guarantee: every alive node must be reachable from the entry. If repair
    /// left stragglers, stitch them: each unreachable node gets an incoming
    /// edge from its globally nearest REACHABLE node (rare path; measured via
    /// patches_total).
    fn patch_connectivity(&self) -> usize {
        let mut patches = 0usize;
        loop {
            let (seen, missing) = self.reachability_from_entry();
            if missing == 0 {
                return patches;
            }
            // Nearest (reachable -> unreachable) pair, brute force. Rare path.
            let vecs = self.vecs.read().unwrap();
            let cells = self.cells.read().unwrap();
            let mut best: Option<(f32, u32, u32)> = None; // (dist, reachable, unreachable)
            for (uid, cell) in cells.iter().enumerate() {
                if !cell.alive.load(Ordering::Acquire) || seen[uid] {
                    continue;
                }
                let uv: &[f32] = &vecs[uid];
                // Scan reachable nodes for closest anchor (sample cap for cost bound).
                let mut local_best: Option<(f32, u32)> = None;
                let mut scanned = 0usize;
                for (rid, rcell) in cells.iter().enumerate() {
                    if !seen[rid] || !rcell.alive.load(Ordering::Acquire) {
                        continue;
                    }
                    let rv: &[f32] = &vecs[rid];
                    let d = (self.dist)(rv, uv);
                    if local_best.map_or(true, |(bd, _)| d < bd) {
                        local_best = Some((d, rid as u32));
                    }
                    scanned += 1;
                    if scanned >= 4096 {
                        break; // cap pathological cost; quality sufficient for a patch
                    }
                }
                if let Some((d, r)) = local_best {
                    if best.map_or(true, |(bd, _, _)| d < bd) {
                        best = Some((d, r, uid as u32));
                    }
                }
            }
            drop(cells);
            drop(vecs);
            let Some((_, anchor, orphan)) = best else {
                return patches;
            };
            self.add_edge_if_missing(anchor, orphan, 0);
            patches += 1;
            self.patches_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    // ------------------------------------------------------------------
    // Audit
    // ------------------------------------------------------------------

    pub fn audit(&self) -> AuditReport {
        let cells = self.cells.read().unwrap();
        let alive: Vec<bool> = cells.iter().map(|c| c.alive.load(Ordering::Acquire)).collect();
        let n_alive = alive.iter().filter(|&&a| a).count();

        let mut deg_hist: std::collections::BTreeMap<usize, usize> = Default::default();
        let mut max_deg = 0usize;
        let mut sum_deg = 0usize;
        for (uid, cell) in cells.iter().enumerate() {
            if !alive[uid] {
                continue;
            }
            let layers = cell.layers.read().unwrap();
            let d0 = if layers.is_empty() { 0 } else { layers[0].len() };
            sum_deg += d0;
            max_deg = max_deg.max(d0);
            *deg_hist.entry(d0).or_default() += 1;
        }
        drop(cells);

        let (_, unreachable) = self.reachability_from_entry();
        let (weak_comps, _) = self.component_labels();

        AuditReport {
            n_alive,
            n_unreachable: unreachable,
            weak_components: weak_comps,
            mean_degree0: if n_alive == 0 { 0.0 } else { sum_deg as f64 / n_alive as f64 },
            max_degree0: max_deg,
            degree_hist0_top: deg_hist.into_iter().collect(),
            tombstones_pending: self.meta.lock().unwrap().pending_repairs.len(),
        }
    }
}

const REPAIR_BATCH_THRESHOLD: usize = 64;

#[derive(Debug, Clone, Default)]
pub struct RepairStats {
    pub removed: usize,
    pub chain_edges_added: usize,
    /// Alive nodes NOT reachable from entry after repair (invariant: 0).
    pub unreachable_after: u32,
    pub patches_applied: usize,
    pub elapsed_us: u64,
}

#[derive(Debug, Clone)]
pub struct AuditReport {
    pub n_alive: usize,
    /// Alive nodes unreachable from the entry point (invariant: 0).
    pub n_unreachable: usize,
    /// Weak (symmetrized) component count, diagnostic only.
    pub weak_components: u32,
    pub mean_degree0: f64,
    pub max_degree0: usize,
    pub degree_hist0_top: Vec<(usize, usize)>,
    pub tombstones_pending: usize,
}

impl AuditReport {
    pub fn disconnected_fraction(&self) -> f64 {
        if self.n_alive == 0 {
            0.0
        } else {
            self.n_unreachable as f64 / self.n_alive as f64
        }
    }
}

// ----------------------------------------------------------------------
// Snapshot implementation for the live index
// ----------------------------------------------------------------------

pub struct LiveSnap<'a> {
    vecs: RwLockReadGuard<'a, Vec<Arc<[f32]>>>,
    cells: RwLockReadGuard<'a, Vec<Arc<NodeCell>>>,
    dist: DistFn,
    entry: u32,
    max_level: i32,
}

impl<'a> LiveSnap<'a> {
    pub fn new(h: &'a Hnsw) -> Self {
        LiveSnap {
            vecs: h.vecs.read().unwrap(),
            cells: h.cells.read().unwrap(),
            dist: h.dist,
            entry: h.entry.load(Ordering::Acquire),
            max_level: h.max_level.load(Ordering::Acquire),
        }
    }
}

impl Snapshot for LiveSnap<'_> {
    #[inline]
    fn distance_from(&self, q: &[f32], id: u32) -> f32 {
        (self.dist)(q, &self.vecs[id as usize])
    }
    #[inline]
    fn for_each_edge(&self, id: u32, layer: usize, f: &mut dyn FnMut(u32)) {
        let cell = &self.cells[id as usize];
        let g = cell.layers.read().unwrap();
        if layer < g.len() {
            for &e in g[layer].iter() {
                f(e);
            }
        }
    }
    #[inline]
    fn is_alive(&self, id: u32) -> bool {
        self.cells[id as usize].alive.load(Ordering::Acquire)
    }
    #[inline]
    fn entry(&self) -> u32 {
        self.entry
    }
    #[inline]
    fn max_level(&self) -> i32 {
        self.max_level
    }
}

// ----------------------------------------------------------------------
// Generic search routines
// ----------------------------------------------------------------------

thread_local! {
    static SCRATCH: std::cell::RefCell<SearchScratch> =
        std::cell::RefCell::new(SearchScratch { seen: Vec::new(), epoch: 1 });
}

struct SearchScratch {
    seen: Vec<u32>,
    epoch: u32,
}

impl SearchScratch {
    #[inline]
    fn visit(&mut self, id: u32) -> bool {
        let idx = id as usize;
        if self.seen.len() <= idx {
            self.seen.resize(idx + 1, 0);
        }
        let slot = &mut self.seen[idx];
        if *slot == self.epoch {
            false
        } else {
            *slot = self.epoch;
            true
        }
    }
    fn next_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen.iter_mut().for_each(|s| *s = 0);
            self.epoch = 1;
        }
    }
}

/// Greedy descent to a local minimum on `layer` (used above the beam layer).
pub(crate) fn greedy_descent<S: Snapshot>(
    s: &S,
    q: &[f32],
    eps: &[(f32, u32)],
    layer: i32,
) -> (f32, u32) {
    let mut cur = eps[0];
    let mut improved = true;
    while improved {
        improved = false;
        s.for_each_edge(cur.1, layer as usize, &mut |nb| {
            let d = s.distance_from(q, nb);
            if d < cur.0 {
                cur = (d, nb);
                improved = true;
            }
        });
    }
    cur
}

/// Beam search on one layer (HNSW Algorithm 2 with ACORN-style filtering):
/// traversal expands through all nodes; only alive + predicate-passing nodes
/// enter the result heap. Termination mirrors hnswlib: stop when the nearest
/// unexpanded candidate is farther than the current worst kept result.
pub(crate) fn search_layer<S: Snapshot>(
    s: &S,
    q: &[f32],
    eps: &[(f32, u32)],
    ef: usize,
    layer: i32,
    pred: &dyn Fn(u32) -> bool,
) -> Vec<(f32, u32)> {
    SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        sc.next_epoch();

        let mut candidates: BinaryHeap<std::cmp::Reverse<Cand>> = BinaryHeap::new();
        let mut results: BinaryHeap<Cand> = BinaryHeap::new();

        for &(d, e) in eps {
            if sc.visit(e) {
                candidates.push(std::cmp::Reverse((OrdF32(d), e)));
                if pred(e) && s.is_alive(e) {
                    results.push((OrdF32(d), e));
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        while let Some(&std::cmp::Reverse((OrdF32(dc), c))) = candidates.peek() {
            let worst = results.peek().map_or(f32::INFINITY, |(OrdF32(w), _)| *w);
            if results.len() >= ef && dc > worst {
                break;
            }
            candidates.pop();
            s.for_each_edge(c, layer as usize, &mut |nb| {
                if sc.visit(nb) {
                    let d = s.distance_from(q, nb);
                    let worst_now = results.peek().map_or(f32::INFINITY, |(OrdF32(w), _)| *w);
                    if results.len() < ef || d < worst_now {
                        candidates.push(std::cmp::Reverse((OrdF32(d), nb)));
                        if pred(nb) && s.is_alive(nb) {
                            results.push((OrdF32(d), nb));
                            if results.len() > ef {
                                results.pop();
                            }
                        }
                    }
                }
            });
        }

        let mut out: Vec<(f32, u32)> =
            results.into_iter().map(|(OrdF32(d), e)| (d, e)).collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    })
}

/// Full layered query: greedy descent from the top layer, beam search at the
/// base layer (hnswlib-style; upper layers only route). Returns up to k alive,
/// predicate-passing results, ascending distance. `entry_override` seeds the
/// descent explicitly (reader last-resort path).
pub fn knn_search<S: Snapshot>(
    s: &S,
    q: &[f32],
    k: usize,
    ef: usize,
    pred: &dyn Fn(u32) -> bool,
    entry_override: Option<u32>,
) -> Vec<(u32, f32)> {
    let entry = entry_override.unwrap_or_else(|| s.entry());
    if entry == u32::MAX {
        return Vec::new();
    }
    let ef = ef.max(k);
    let max_level = s.max_level();

    let mut ep_d = s.distance_from(q, entry);
    let mut eps = vec![(ep_d, entry)];

    // Greedy descent through upper layers (routing only), then beam at layer 0.
    let mut lc = max_level;
    while lc > 0 {
        let (d, e) = greedy_descent(s, q, &eps, lc);
        eps.clear();
        eps.push((d, e));
        lc -= 1;
    }

    let mut w = search_layer(s, q, &eps, ef, 0, pred);
    w.truncate(k);
    w.into_iter().map(|(d, e)| (e, d)).collect()
}
