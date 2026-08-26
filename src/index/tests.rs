//! Correctness tests for the HNSW core: recall against exact brute force,
//! deletion repair, filtered search, metrics, and basic concurrency.

use rand::{Rng, SeedableRng};

use crate::distance::Metric;
use crate::index::{Hnsw, Params};

fn gaussian_data(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    use rand_distr::{Distribution, Normal};
    let normal = Normal::new(0.0, 1.0).unwrap();
    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    (0..n)
        .map(|_| (0..dim).map(|_| normal.sample(&mut rng)).collect())
        .collect()
}

fn clustered_data(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<Vec<f32>> {
    use rand_distr::{Distribution, Normal};
    let normal = Normal::new(0.0, 0.35).unwrap();
    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    let centers: Vec<Vec<f32>> = (0..clusters)
        .map(|_| (0..dim).map(|_| rng.gen_range(-4.0..4.0)).collect())
        .collect();
    (0..n)
        .map(|i| {
            let c = &centers[i % clusters];
            c.iter().map(|&x| x + normal.sample(&mut rng)).collect()
        })
        .collect()
}

/// Exact kNN via linear scan with the same lower-is-better semantics as the
/// index kernels (cosine handled by explicit normalization here).
fn brute_force(
    data: &[Vec<f32>],
    alive: &[bool],
    q: &[f32],
    k: usize,
    metric: Metric,
) -> Vec<u32> {
    let normalize = |v: &[f32]| -> Vec<f32> {
        if metric == Metric::Cosine {
            let n2: f32 = v.iter().map(|x| x * x).sum();
            let inv = if n2 > 0.0 { 1.0 / n2.sqrt() } else { 1.0 };
            v.iter().map(|x| x * inv).collect()
        } else {
            v.to_vec()
        }
    };
    let qq = normalize(q);
    let dist = |a: &[f32], b: &[f32]| -> f32 {
        match metric {
            Metric::L2 => a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum(),
            Metric::Cosine => 1.0 - a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>(),
            Metric::Dot => -a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>(),
        }
    };
    let mut scored: Vec<(f32, u32)> = data
        .iter()
        .zip(alive.iter())
        .enumerate()
        .filter(|(_, (_, a))| **a)
        .map(|(i, (v, _))| (dist(&qq, &normalize(v)), i as u32))
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    scored.truncate(k);
    scored.into_iter().map(|(_, i)| i).collect()
}

fn recall_at_k(got: &[u32], truth: &[u32]) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let hitset: std::collections::HashSet<u32> = got.iter().copied().collect();
    truth.iter().filter(|t| hitset.contains(t)).count() as f64 / truth.len() as f64
}

struct Built {
    idx: Hnsw,
    data: Vec<Vec<f32>>,
    alive: Vec<bool>,
}

fn build(data: Vec<Vec<f32>>, metric: Metric, params: Params) -> Built {
    let dim = data[0].len();
    let idx = Hnsw::new(dim, metric, params);
    for v in &data {
        idx.insert(v);
    }
    let alive = vec![true; data.len()];
    Built { idx, data, alive }
}

#[test]
fn recall_on_clustered_l2() {
    let data = clustered_data(600, 8, 25, 1);
    let b = build(data.clone(), Metric::L2, Params { ef_construction: 100, ..Default::default() });
    let qs = &data[..50];
    let mut r = 0.0;
    for q in qs {
        let got: Vec<u32> = b.idx.search(q, 10, 64).into_iter().map(|(id, _)| id).collect();
        r += recall_at_k(&got, &brute_force(&b.data, &b.alive, q, 10, Metric::L2));
    }
    let avg = r / qs.len() as f64;
    assert!(avg >= 0.97, "clustered L2 recall too low: {avg}");
}

#[test]
fn recall_on_uniform_highdim() {
    let data = gaussian_data(800, 64, 2);
    let b = build(data.clone(), Metric::L2, Params { ef_construction: 150, ..Default::default() });
    let qs = &data[..40];
    let mut r = 0.0;
    for q in qs {
        let got: Vec<u32> = b.idx.search(q, 10, 128).into_iter().map(|(id, _)| id).collect();
        r += recall_at_k(&got, &brute_force(&b.data, &b.alive, q, 10, Metric::L2));
    }
    let avg = r / qs.len() as f64;
    assert!(avg >= 0.90, "uniform high-dim recall too low: {avg}");
}

#[test]
fn cosine_metric_recall() {
    let data = gaussian_data(500, 32, 3);
    let b = build(data.clone(), Metric::Cosine, Params::default());
    let qs = &data[..40];
    let mut r = 0.0;
    for q in qs {
        let got: Vec<u32> = b.idx.search(q, 10, 96).into_iter().map(|(id, _)| id).collect();
        r += recall_at_k(&got, &brute_force(&b.data, &b.alive, q, 10, Metric::Cosine));
    }
    assert!(r / 40.0 >= 0.95, "cosine recall too low: {}", r / 40.0);
}

#[test]
fn inner_product_recall() {
    // Non-negative data so max-IP has meaningful structure.
    let mut data: Vec<Vec<f32>> = gaussian_data(500, 16, 4)
        .into_iter()
        .map(|v| v.into_iter().map(|x| x.abs() + 0.01).collect())
        .collect();
    let queries: Vec<Vec<f32>> = gaussian_data(30, 16, 44)
        .into_iter()
        .map(|v| v.into_iter().map(|x| x.abs()).collect())
        .collect();
    let b = build(std::mem::take(&mut data), Metric::Dot, Params::default());
    let mut r = 0.0;
    for q in &queries {
        let got: Vec<u32> = b.idx.search(q, 10, 128).into_iter().map(|(id, _)| id).collect();
        r += recall_at_k(&got, &brute_force(&b.data, &b.alive, q, 10, Metric::Dot));
    }
    assert!(r / 30.0 >= 0.9, "IP recall too low: {}", r / 30.0);
}

#[test]
fn deletion_maintains_connectivity_and_recall() {
    let data = clustered_data(800, 12, 30, 5);
    let b = build(data.clone(), Metric::L2, Params { ef_construction: 120, ..Default::default() });

    // Delete every 3rd point (33%), flushing repairs along the way.
    let mut deleted = 0usize;
    for i in (0..data.len()).step_by(3) {
        assert!(b.idx.delete(i as u32));
        deleted += 1;
    }
    b.idx.flush_repairs();
    let audit = b.idx.audit();
    assert_eq!(audit.n_unreachable, 0, "graph has unreachable nodes after repair: {audit:?}");
    assert_eq!(audit.n_alive, data.len() - deleted);

    let mut alive = vec![true; data.len()];
    for i in (0..data.len()).step_by(3) {
        alive[i] = false;
    }

    let mut r = 0.0;
    for q in data.iter().skip(data.len() - 60) {
        let got: Vec<u32> = b.idx.search(q, 10, 96).into_iter().map(|(id, _)| id).collect();
        r += recall_at_k(&got, &brute_force(&b.data, &alive, q, 10, Metric::L2));
    }
    let avg = r / 60.0;
    assert!(avg >= 0.85, "post-deletion recall too low: {avg} (audit={audit:?})");
}

#[test]
fn churn_does_not_degrade() {
    let base = clustered_data(500, 10, 20, 7);
    let params = Params { ef_construction: 100, ..Default::default() };
    let idx = Hnsw::new(10, Metric::L2, params.clone());
    for v in &base {
        idx.insert(v);
    }
    // Exact mirror of index content.
    let mut content: Vec<Vec<f32>> = base.clone();
    let mut alive: Vec<bool> = vec![true; base.len()];

    let mut rng = rand::rngs::SmallRng::seed_from_u64(99);
    use rand_distr::{Distribution, Normal};
    let normal = Normal::new(0.0, 0.35).unwrap();
    let centers: Vec<Vec<f32>> = (0..20)
        .map(|c| (0..10).map(|j| ((c as f32) * 0.37) - 3.0 + j as f32 * 0.05).collect())
        .collect();

    let churn_ops = 5000usize;
    for step in 0..churn_ops {
        if step % 2 == 0 {
            // Delete a uniformly random LIVE point.
            let live_ids: Vec<u32> =
                alive.iter().enumerate().filter(|(_, &a)| a).map(|(i, _)| i as u32).collect();
            if live_ids.is_empty() {
                continue;
            }
            let victim = live_ids[rng.gen_range(0..live_ids.len())];
            if idx.delete(victim) {
                alive[victim as usize] = false;
            }
        } else {
            let c = rng.gen_range(0..centers.len());
            let v: Vec<f32> = centers[c]
                .iter()
                .map(|&x| x + normal.sample(&mut rng))
                .collect();
            let id = idx.insert(&v);
            if id as usize == content.len() {
                content.push(v);
                alive.push(true);
            } else {
                // Recycled slot: overwrite mirrored content.
                content[id as usize] = v;
                alive[id as usize] = true;
            }
        }
    }
    let stats = idx.flush_repairs();
    eprintln!("flush stats: {stats:?}");
    #[allow(clippy::let_unit_value)]
    {
        let audit = idx.audit();
        eprintln!("audit: alive={} unreachable={} weak={} mean_deg={:.2} max_deg={}",
            audit.n_alive, audit.n_unreachable, audit.weak_components,
            audit.mean_degree0, audit.max_degree0);
        // Count degree-0 orphans.
        let mut orphans = 0usize;
        let cells_guard = idx.total_slots();
        let _ = cells_guard;
        for i in 0..idx.total_slots() as u32 {
            if idx.node_is_orphan(i) { orphans += 1; }
        }
        eprintln!("degree-0 orphans: {orphans}");
        eprintln!("patches applied across run: {}", idx.patches_total());
    }
    assert_eq!(stats.unreachable_after, 0);

    // From-scratch reference on the identical final content.
    let live_slots: Vec<usize> =
        alive.iter().enumerate().filter(|(_, &a)| a).map(|(i, _)| i).collect();
    let final_data: Vec<Vec<f32>> =
        live_slots.iter().map(|&s| content[s].clone()).collect();
    let fresh = build(final_data.clone(), Metric::L2, params);

    let queries = clustered_data(60, 10, 20, 555);
    let mut r_churn = 0.0;
    let mut r_fresh = 0.0;
    let efq = 96;
    for q in &queries {
        let truth = brute_force(&final_data, &vec![true; final_data.len()], q, 10, Metric::L2);
        let g1: Vec<u32> = idx
            .search(q, 10, efq)
            .into_iter()
            .filter_map(|(i, _)| {
                live_slots
                    .iter()
                    .position(|&s| s == i as usize)
                    .map(|p| p as u32)
            })
            .collect();
        let g2: Vec<u32> =
            fresh.idx.search(q, 10, efq).into_iter().map(|(i, _)| i).collect();
        r_churn += recall_at_k(&g1, &truth);
        r_fresh += recall_at_k(&g2, &truth);
    }
    let rc = r_churn / queries.len() as f64;
    let rf = r_fresh / queries.len() as f64;
    eprintln!("churn recall={rc:.3} fresh recall={rf:.3}");
    assert!(
        rc >= rf - 0.08,
        "churn degraded recall vs from-scratch: churned={rc:.3} fresh={rf:.3}"
    );
    assert!(rc >= 0.80, "absolute churned recall too low: {rc}");
    let a = idx.audit();
    assert_eq!(a.n_unreachable, 0, "post-churn unreachable nodes: {a:?}");
}

#[test]
fn filtered_beats_postfilter_under_selectivity() {
    let data = clustered_data(1500, 16, 40, 11);
    let b = build(data.clone(), Metric::L2, Params { ef_construction: 120, ..Default::default() });

    // Predicate: ~1% pass rate, deterministic.
    let mut rng = rand::rngs::SmallRng::seed_from_u64(123);
    let passes: Vec<bool> = (0..data.len()).map(|_| rng.gen::<f32>() < 0.01).collect();
    let pred = |id: u32| passes[id as usize];

    let qs = &data[1400..1450];
    let mut r_acorn = 0.0;
    let mut r_post = 0.0;
    for q in qs {
        let truth = {
            let mut s: Vec<(f32, u32)> = b
                .data
                .iter()
                .zip(passes.iter())
                .enumerate()
                .filter(|(_, (_, p))| **p)
                .map(|(i, (v, _))| {
                    let d: f32 =
                        v.iter().zip(q).map(|(x, y)| (x - y) * (x - y)).sum();
                    (d, i as u32)
                })
                .collect();
            s.sort_by(|a, b2| a.0.total_cmp(&b2.0));
            s.truncate(10);
            s.into_iter().map(|(_, i)| i).collect::<Vec<_>>()
        };
        let g1: Vec<u32> = b
            .idx
            .search_filtered(q, 10, 256, &pred)
            .into_iter()
            .map(|(i, _)| i)
            .collect();
        let g2: Vec<u32> = b
            .idx
            .search_postfilter(q, 10, 256, &pred)
            .into_iter()
            .map(|(i, _)| i)
            .collect();
        r_acorn += recall_at_k(&g1, &truth);
        r_post += recall_at_k(&g2, &truth);
    }
    let a = r_acorn / qs.len() as f64;
    let p = r_post / qs.len() as f64;
    assert!(a >= 0.75, "ACORN-style filtered recall too low at 1%: {a}");
    assert!(
        p < a - 0.15,
        "post-filter expected to collapse below ACORN at 1% selectivity: post={p} acorn={a}"
    );
}

#[test]
fn concurrent_search_while_inserting() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    let data = clustered_data(400, 8, 15, 21);
    let idx = Arc::new(Hnsw::new(8, Metric::L2, Params::default()));
    for v in &data {
        idx.insert(v);
    }

    let stop = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();
    for t in 0..4 {
        let idx = Arc::clone(&idx);
        let stop = Arc::clone(&stop);
        let data = data.clone();
        handles.push(std::thread::spawn(move || {
            let mut checked = 0u64;
            let mut i = t as usize;
            while !stop.load(Ordering::Relaxed) {
                let q = &data[i % data.len()];
                let res = idx.search(q, 5, 48);
                assert!(res.len() <= 5 && !res.is_empty());
                for w in res.windows(2) {
                    assert!(w[0].1 <= w[1].1 + 1e-5, "results not sorted");
                }
                checked += 1;
                i += 1;
            }
            checked
        }));
    }

    // Writer churns while readers hammer searches.
    use rand_distr::{Distribution, Normal};
    let mut rng = rand::rngs::SmallRng::seed_from_u64(31);
    let normal = Normal::new(0.0, 1.0).unwrap();
    for step in 0..2000 {
        let v: Vec<f32> = (0..8).map(|_| normal.sample(&mut rng)).collect();
        idx.insert(&v);
        if step % 7 == 0 && idx.len() > 420 {
            // delete some early node
            let victim = (step % 380) as u32;
            idx.delete(victim);
        }
        if step % 64 == 63 {
            idx.flush_repairs();
        }
    }
    idx.flush_repairs();
    stop.store(true, Ordering::Relaxed);
    for h in handles {
        let n = h.join().expect("reader panicked");
        assert!(n > 0);
    }
    let audit = idx.audit();
    assert_eq!(audit.n_unreachable, 0, "concurrent churn left unreachable nodes");
}
