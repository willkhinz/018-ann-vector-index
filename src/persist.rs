//! Index persistence: binary format "ANVIDX01" plus a zero-copy memory-mapped
//! read-only view for datasets larger than RAM.
//!
//! Layout (little-endian; vector region 16-byte aligned so raw `&[f32]` casts
//! are sound):
//!
//! ```text
//! magic[8]="ANVIDX01"
//! u32 dim | u32 metric_code | u32 m | u32 m0 (0=default) | u32 ef_construction
//! u64 seed | u8 keep_pruned | u8 extend_candidates | u16 _pad
//! u32 n_slots | u32 n_alive | u32 entry | i32 max_level
//! u8 levels[n_slots]
//! u8 alive_bitmap[ceil(n/8)]
//! u64 rec_off[n_slots+1]        // byte offsets into the records region
//! records: per node: per layer: u16 len ++ len*u32 ids
//! (pad to 16)
//! f32 vectors[n*dim]            // already unit-normalized when metric=cosine
//! ```
//!
//! The mmap view implements `Snapshot`, so the exact same search routines run
//! over page-cache-backed storage. Vectors and adjacency are never copied into
//! RAM in mmap mode.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use anyhow::{ensure, Context};

use crate::distance::{make_dist_fn, Metric, DistFn};
use crate::index::{NodeCell, Params, Snapshot};
use crate::util::splitmix_seed;

const MAGIC: &[u8; 8] = b"ANVIDX01";

fn metric_code(m: Metric) -> u32 {
    match m {
        Metric::L2 => 0,
        Metric::Cosine => 1,
        Metric::Dot => 2,
    }
}

fn metric_from_code(c: u32) -> anyhow::Result<Metric> {
    Ok(match c {
        0 => Metric::L2,
        1 => Metric::Cosine,
        2 => Metric::Dot,
        other => anyhow::bail!("unknown metric code {other}"),
    })
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

pub fn save_index(idx: &crate::index::Hnsw, path: &str) -> anyhow::Result<()> {
    assert!(cfg!(target_endian = "little"), "writer assumes LE host");
    let cells = idx.cells.read().unwrap();
    let vecs = idx.vecs.read().unwrap();
    let n = cells.len();

    let mut buf: Vec<u8> = Vec::new();
    let mut put32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
    let mut put64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());

    buf.extend_from_slice(MAGIC);
    put32(&mut buf, idx.dim() as u32);
    put32(&mut buf, metric_code(idx.metric()));
    put32(&mut buf, idx.params.m as u32);
    put32(&mut buf, idx.params.m0.unwrap_or(0) as u32);
    put32(&mut buf, idx.params.ef_construction as u32);
    put64(&mut buf, splitmix_seed(idx.params.seed, 0));
    buf.push(idx.params.keep_pruned as u8);
    buf.push(idx.params.extend_candidates as u8);
    buf.extend_from_slice(&0u16.to_le_bytes());

    {
        let meta = idx.meta.lock().unwrap();
        put32(&mut buf, n as u32);
        put32(&mut buf, meta.n_alive as u32);
        put32(&mut buf, idx.entry_point());
        buf.extend_from_slice(&idx.top_level().to_le_bytes());
    }

    // Levels + alive bitmap.
    let mut levels: Vec<u8> = Vec::with_capacity(n);
    for c in cells.iter() {
        levels.push(c.layers.read().unwrap().len() as u8);
    }
    buf.extend_from_slice(&levels);
    let bitmap: Vec<u8> = cell_alive_bitmap(&cells);
    buf.extend_from_slice(&bitmap);

    // Record offsets (two-pass).
    let mut rec_off: Vec<u64> = Vec::with_capacity(n + 1);
    rec_off.push(0);
    for c in cells.iter() {
        let g = c.layers.read().unwrap();
        let sz: u64 = g.iter().map(|l| (2 + 4 * l.len()) as u64).sum();
        let last = *rec_off.last().unwrap();
        rec_off.push(last + sz);
    }
    for v in &rec_off {
        put64(&mut buf, *v);
    }

    // Records.
    for c in cells.iter() {
        let g = c.layers.read().unwrap();
        for list in g.iter() {
            buf.extend_from_slice(&(list.len() as u16).to_le_bytes());
            for &id in list.iter() {
                buf.extend_from_slice(&id.to_le_bytes());
            }
        }
    }

    // Vectors, 16-aligned.
    while buf.len() % 16 != 0 {
        buf.push(0);
    }
    debug_assert_eq!(buf.len() % 4, 0);
    for v in vecs.iter() {
        for x in v.iter() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    drop(cells);
    drop(vecs);

    if let Some(dir) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, &buf)?;
    Ok(())
}

fn cell_alive_bitmap(cells: &[Arc<NodeCell>]) -> Vec<u8> {
    let mut bitmap = vec![0u8; cells.len().div_ceil(8)];
    for (i, c) in cells.iter().enumerate() {
        if c.alive.load(Ordering::Acquire) {
            bitmap[i / 8] |= 1 << (i % 8);
        }
    }
    bitmap
}

// ---------------------------------------------------------------------------
// In-RAM reconstruction
// ---------------------------------------------------------------------------

/// Rebuild an Hnsw exactly from a saved file without re-insertion.
pub fn load_index(path: &str) -> anyhow::Result<crate::index::Hnsw> {
    let raw = std::fs::read(path)?;
    let hdr = parse_header(&raw)?;

    let idx = crate::index::Hnsw::new(
        hdr.dim,
        hdr.metric,
        Params {
            m: hdr.m,
            m0: hdr.m0,
            ef_construction: hdr.ef_construction,
            seed: hdr.seed,
            keep_pruned: hdr.keep_pruned,
            extend_candidates: hdr.extend_candidates,
        },
    );

    let dim = hdr.dim;
    let n = hdr.n_slots;
    let vec_region = &raw[hdr.vectors_off..];
    ensure!(
        vec_region.len() >= n * dim * 4,
        "truncated vector region"
    );

    // Edge lists.
    let mut edge_lists: Vec<Vec<Arc<[u32]>>> = Vec::with_capacity(n);
    for i in 0..n {
        let start = hdr.records_off + hdr.rec_off[i] as usize;
        let end = hdr.records_off + hdr.rec_off[i + 1] as usize;
        let lv = raw[hdr.levels_off + i] as usize;
        let mut p = start;
        let mut layers: Vec<Arc<[u32]>> = Vec::with_capacity(lv);
        for l_i in 0..lv {
            ensure!(p + 2 <= end, "corrupt records at node {i} layer {l_i}: p={p} end={end}");
            let len = u16::from_le_bytes(raw[p..p + 2].try_into().unwrap()) as usize;
            p += 2;
            ensure!(p + 4 * len <= end, "corrupt records at node {i} layer {l_i}: len={len} p={p} end={end}");
            let mut ids = Vec::with_capacity(len);
            for k in 0..len {
                let o = p + 4 * k;
                ids.push(u32::from_le_bytes(raw[o..o + 4].try_into().unwrap()));
            }
            p += 4 * len;
            layers.push(Arc::from(ids.into_boxed_slice()));
        }
        edge_lists.push(layers);
    }

    {
        let mut vc = idx.vecs.write().unwrap();
        vc.clear();
        vc.reserve(n);
        for i in 0..n {
            let off = i * dim * 4;
            let mut v = vec![0f32; dim];
            for (j, slot) in v.iter_mut().enumerate() {
                *slot = f32::from_le_bytes(
                    vec_region[off + 4 * j..off + 4 * j + 4].try_into().unwrap(),
                );
            }
            vc.push(Arc::from(v.into_boxed_slice()));
        }
    }
    {
        let mut cc = idx.cells.write().unwrap();
        cc.clear();
        for (i, layers) in edge_lists.into_iter().enumerate() {
            let alive = raw[hdr.bitmap_off + i / 8] & (1 << (i % 8)) != 0;
            cc.push(Arc::new(NodeCell {
                alive: std::sync::atomic::AtomicBool::new(alive),
                layers: std::sync::RwLock::new(layers),
            }));
        }
    }
    {
        let mut mt = idx.meta.lock().unwrap();
        mt.n_alive = hdr.n_alive;
        mt.free_ids.clear();
        mt.pending_repairs.clear();
        for i in 0..n as u32 {
            if raw[hdr.bitmap_off + i as usize / 8] & (1 << (i % 8)) == 0 {
                mt.free_ids.push(i);
            }
        }
    }
    idx.set_entry_and_level(hdr.entry, hdr.max_level);
    Ok(idx)
}

// ---------------------------------------------------------------------------
// Memory-mapped read-only view
// ---------------------------------------------------------------------------

struct Header {
    dim: usize,
    metric: Metric,
    m: usize,
    m0: Option<usize>,
    ef_construction: usize,
    seed: u64,
    keep_pruned: bool,
    extend_candidates: bool,
    n_slots: usize,
    n_alive: usize,
    entry: u32,
    max_level: i32,
    levels_off: usize,
    bitmap_off: usize,
    rec_off_tbl: usize,
    rec_off: Vec<u64>,
    records_off: usize,
    vectors_off: usize,
}

fn parse_header(raw: &[u8]) -> anyhow::Result<Header> {
    ensure!(raw.len() > 64, "file too small");
    ensure!(&raw[..8] == MAGIC, "bad magic");
    let le32 = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    let le64 = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());

    let dim = le32(8) as usize;
    let metric = metric_from_code(le32(12))?;
    let m = le32(16) as usize;
    let m0raw = le32(20);
    let ef_c = le32(24) as usize;
    let seed = le64(28);
    let kp = raw[36] != 0;
    let ec = raw[37] != 0;
    let n = le32(40) as usize;
    let n_alive = le32(44) as usize;
    let entry = le32(48);
    let max_level = i32::from_le_bytes(raw[52..56].try_into().unwrap());

    let base = 56usize;
    let levels_off = base;
    let bitmap_off = levels_off + n;
    let rec_off_tbl = bitmap_off + n.div_ceil(8);
    let mut rec_off = Vec::with_capacity(n + 1);
    for i in 0..=n {
        rec_off.push(le64(rec_off_tbl + 8 * i));
    }
    let records_off = rec_off_tbl + 8 * (n + 1);
    let vectors_region = records_off + rec_off[n] as usize;
    let pad = (16 - (vectors_region % 16)) % 16;
    let vectors_off = vectors_region + pad;
    ensure!(
        raw.len() >= vectors_off + n * dim * 4,
        "truncated file (want {} bytes, have {})",
        vectors_off + n * dim * 4,
        raw.len()
    );

    Ok(Header {
        dim,
        metric,
        m,
        m0: if m0raw == 0 { None } else { Some(m0raw as usize) },
        ef_construction: ef_c,
        seed,
        keep_pruned: kp,
        extend_candidates: ec,
        n_slots: n,
        n_alive,
        entry,
        max_level,
        levels_off,
        bitmap_off,
        rec_off_tbl,
        rec_off,
        records_off,
        vectors_off,
    })
}

pub struct MmapIndex {
    map: memmap2::Mmap,
    hdr: Header,
    dist: DistFn,
    normalized: bool,
}

impl MmapIndex {
    pub fn open(path: &str) -> anyhow::Result<MmapIndex> {
        let f = std::fs::File::open(path).context("open index file")?;
        let map = unsafe { memmap2::Mmap::map(&f)? };
        let hdr = parse_header(&map)?;
        let normalized = hdr.metric == Metric::Cosine;
        let dist = make_dist_fn(hdr.metric);
        Ok(MmapIndex { map, hdr, dist, normalized })
    }

    pub fn n_slots(&self) -> usize {
        self.hdr.n_slots
    }
    pub fn n_alive(&self) -> usize {
        self.hdr.n_alive
    }
    pub fn dim(&self) -> usize {
        self.hdr.dim
    }
    pub fn metric(&self) -> Metric {
        self.hdr.metric
    }
    pub fn file_bytes(&self) -> usize {
        self.map.len()
    }

    #[inline]
    fn vec_at(&self, id: u32) -> &[f32] {
        let d = self.hdr.dim;
        let off = self.hdr.vectors_off + id as usize * d * 4;
        assert!(off + d * 4 <= self.map.len(), "vec_at oob id={id} off={off} len={}", self.map.len());
        // SAFETY: vector region is 16-byte aligned within a page-aligned mmap,
        // length checked at parse time; lifetime tied to self.map.
        unsafe { std::slice::from_raw_parts(self.map.as_ptr().add(off) as *const f32, d) }
    }

    #[inline]
    fn is_alive(&self, id: u32) -> bool {
        let i = id as usize;
        self.map[self.hdr.bitmap_off + i / 8] & (1 << (i % 8)) != 0
    }

    #[inline]
    fn level_of(&self, id: u32) -> usize {
        self.map[self.hdr.levels_off + id as usize] as usize
    }

    #[inline]
    fn edges_of(&self, id: u32, layer: usize, f: &mut dyn FnMut(u32)) {
        if id as usize >= self.hdr.n_slots {
            return;
        }
        let start = self.hdr.records_off + self.hdr.rec_off[id as usize] as usize;
        let end = self.hdr.records_off + self.hdr.rec_off[id as usize + 1] as usize;
        assert!(end <= self.map.len(), "edges_of oob id={id} end={end}");
        let mut p = start;
        let lv = self.level_of(id);
        for l in 0..lv {
            if p + 2 > end {
                return;
            }
            let len = u16::from_le_bytes(self.map[p..p + 2].try_into().unwrap()) as usize;
            p += 2;
            if l == layer {
                for k in 0..len {
                    if p + 4 > end {
                        return;
                    }
                    f(u32::from_le_bytes(self.map[p..p + 4].try_into().unwrap()));
                    p += 4;
                }
                return;
            }
            p += 4 * len;
        }
    }

    fn prepare_query(&self, q: &[f32]) -> Vec<f32> {
        assert_eq!(q.len(), self.hdr.dim);
        let mut v = q.to_vec();
        if self.normalized {
            crate::distance::normalize(&mut v);
        }
        v
    }

    pub fn search(&self, q: &[f32], k: usize, ef: usize) -> Vec<(u32, f32)> {
        self.search_impl(q, k, ef, &|_| true)
    }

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
        let snap = MmapSnap { m: self };
        crate::index::knn_search(&snap, &qq, k, ef.max(k), pred, None)
    }
}

struct MmapSnap<'a> {
    m: &'a MmapIndex,
}

impl Snapshot for MmapSnap<'_> {
    #[inline]
    fn distance_from(&self, q: &[f32], id: u32) -> f32 {
        (self.m.dist)(q, self.m.vec_at(id))
    }
    #[inline]
    fn for_each_edge(&self, id: u32, layer: usize, f: &mut dyn FnMut(u32)) {
        if layer < self.m.level_of(id) {
            self.m.edges_of(id, layer, f);
        }
    }
    #[inline]
    fn is_alive(&self, id: u32) -> bool {
        self.m.is_alive(id)
    }
    #[inline]
    fn entry(&self) -> u32 {
        self.m.hdr.entry
    }
    #[inline]
    fn max_level(&self) -> i32 {
        self.m.hdr.max_level
    }
}

#[cfg(test)]
mod tests {
    use super::{load_index, save_index, MmapIndex};
    use crate::distance::Metric;
    use crate::index::{Hnsw, Params};
    use rand::{Rng, SeedableRng};

    fn clustered(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
        use rand::SeedableRng;
        use rand_distr::{Distribution, Normal};
        let normal = Normal::new(0.0, 0.4).unwrap();
        let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
        let centers: Vec<Vec<f32>> = (0..12)
            .map(|_| (0..dim).map(|_| rng.gen_range(-3.0..3.0)).collect())
            .collect();
        (0..n)
            .map(|i| {
                let c = &centers[i % centers.len()];
                c.iter().map(|&x| x + normal.sample(&mut rng)).collect()
            })
            .collect()
    }

    #[test]
    fn save_load_and_mmap_roundtrip() {
        let dir = std::env::temp_dir().join("ann_persist_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("idx.bin");
        let path_s = path.to_str().unwrap();

        let data = clustered(500, 16, 9);
        let idx = Hnsw::new(16, Metric::L2, Params { ef_construction: 80, ..Default::default() });
        for v in &data {
            idx.insert(v);
        }
        // Delete a few so bitmap/free-list paths are exercised.
        for i in (0..data.len()).step_by(37) {
            idx.delete(i as u32);
        }
        idx.flush_repairs();

        let qs = &data[data.len() - 30..];
        let base: Vec<Vec<(u32, f32)>> = qs.iter().map(|q| idx.search(q, 10, 64)).collect();

        save_index(&idx, path_s).unwrap();
        let loaded = load_index(path_s).unwrap();
        let mmapped = MmapIndex::open(path_s).unwrap();

        assert_eq!(loaded.len(), idx.len());
        assert_eq!(mmapped.n_alive(), idx.len());

        for (i, q) in qs.iter().enumerate() {
            let l = loaded.search(q, 10, 64);
            assert_eq!(
                base[i].iter().map(|r| r.0).collect::<Vec<_>>(),
                l.iter().map(|r| r.0).collect::<Vec<_>>(),
                "loaded index diverged on query {i}"
            );
            let m = mmapped.search(q, 10, 64);
            assert_eq!(
                base[i].iter().map(|r| r.0).collect::<Vec<_>>(),
                m.iter().map(|r| r.0).collect::<Vec<_>>(),
                "mmap index diverged on query {i}"
            );
        }

        // Filtered search parity too.
        let pred = |id: u32| id % 5 == 0;
        for q in qs.iter().take(10) {
            let a: Vec<u32> =
                idx.search_filtered(q, 5, 96, &pred).into_iter().map(|r| r.0).collect();
            let b: Vec<u32> =
                mmapped.search_filtered(q, 5, 96, &pred).into_iter().map(|r| r.0).collect();
            assert_eq!(a, b);
        }
        let _ = std::fs::remove_file(&path);
    }
}
