//! Exact brute-force ground truth (optionally filtered), rayon-parallel, with
//! on-disk caching keyed by dataset content hash.

use anyhow::ensure;
use rayon::prelude::*;

use crate::data::Dataset;
use crate::distance::Metric;

fn dist_fn_for(metric: Metric) -> fn(&[f32], &[f32]) -> f32 {
    crate::distance::make_dist_fn(metric)
}

/// Exact k-NN ids (ascending distance) of each query against `pool` rows.
/// `filter` optionally restricts the candidate set by row index.
pub fn exact_knn<F>(
    ds: &Dataset,
    queries: &[Vec<f32>],
    k: usize,
    filter: F,
) -> Vec<Vec<u32>>
where
    F: Fn(usize) -> bool + Sync,
{
    let df = dist_fn_for(ds.metric);
    let normalize_q = |v: &[f32]| -> Vec<f32> {
        if ds.metric == Metric::Cosine {
            let n2: f32 = v.iter().map(|x| x * x).sum();
            let inv = if n2 > 0.0 { 1.0 / n2.sqrt() } else { 1.0 };
            v.iter().map(|x| x * inv).collect()
        } else {
            v.to_vec()
        }
    };
    // Pre-normalize pool rows for cosine once.
    let pool_norm: Vec<f32> = if ds.metric == Metric::Cosine {
        ds.rows()
            .flat_map(|r| normalize_q(r).into_iter())
            .collect()
    } else {
        ds.data.clone()
    };
    let dim = ds.dim;

    queries
        .par_iter()
        .map(|q| {
            let qq = normalize_q(q);
            let mut scored: Vec<(f32, u32)> = Vec::with_capacity(ds.n() / 4 + 16);
            for i in 0..ds.n() {
                if !filter(i) {
                    continue;
                }
                let r = &pool_norm[i * dim..(i + 1) * dim];
                scored.push((df(&qq, r), i as u32));
            }
            scored.sort_by(|a, b| a.0.total_cmp(&b.0));
            scored.truncate(k);
            scored.into_iter().map(|(_, i)| i).collect()
        })
        .collect()
}

pub fn gt_cache_path(dir: &str, ds: &Dataset, k: usize, tag: &str) -> String {
    use std::fmt::Write;
    // Cheap content fingerprint: n, dim, metric, first/last few floats.
    let mut h: u64 = 1469598103934665603;
    for x in ds.data.iter().step_by((ds.data.len() / 97).max(1)).take(512) {
        let bits = x.to_bits();
        h ^= bits as u64;
        h = h.wrapping_mul(1099511628211);
    }
    let mut tag_s = String::new();
    let _ = write!(tag_s, "{}_k{}_n{}_d{}_{:016x}_{}", ds.name, k, ds.n(), ds.dim, h, tag);
    format!("{dir}/gt_{tag_s}.bin")
}

pub fn save_gt(path: &str, gt: &[Vec<u32>]) -> anyhow::Result<()> {
    let mut buf = Vec::with_capacity(12 + gt.len() * gt.first().map_or(0, |g| g.len()) * 4);
    buf.extend_from_slice(b"ANVGT0001");
    buf.extend_from_slice(&(gt.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(gt.first().map_or(0, |g| g.len()) as u32).to_le_bytes());
    for row in gt {
        for id in row {
            buf.extend_from_slice(&id.to_le_bytes());
        }
    }
    if let Some(d) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(path, buf)?;
    Ok(())
}

pub fn load_gt(path: &str) -> anyhow::Result<Option<Vec<Vec<u32>>>> {
    if !std::path::Path::new(path).exists() {
        return Ok(None);
    }
    let raw = std::fs::read(path)?;
    if raw.len() < 16 || &raw[..8] != b"ANVGT0001" {
        return Ok(None);
    }
    let nq = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let k = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    ensure!(raw.len() >= 16 + nq * k * 4, "truncated gt");
    let mut out = Vec::with_capacity(nq);
    let mut off = 16;
    for _ in 0..nq {
        let mut row = Vec::with_capacity(k);
        for _ in 0..k {
            row.push(u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        out.push(row);
    }
    Ok(Some(out))
}
