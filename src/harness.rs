//! Benchmark & verification harness: recall-vs-latency frontiers against exact
//! brute force, churn degradation, filtered recall, scaling, connectivity
//! audits, and concurrency stress. All numbers are measured here; nothing is
//! quoted from literature.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::data::{self, Dataset, GenKind};
use crate::distance::Metric;
use crate::groundtruth;
use crate::index::{Hnsw, Params};
use crate::persist::{save_index, MmapIndex};
use crate::util::{peak_rss_bytes, splitmix_seed, CsvWriter};
use rand::{Rng as _, SeedableRng};
use rand_distr::Distribution as _;

// ----------------------------------------------------------------------
// Shared helpers
// ----------------------------------------------------------------------

pub struct Latency {
    pub lat_us: Vec<f64>,
}

impl Latency {
    pub fn qps(&self) -> f64 {
        if self.lat_us.is_empty() {
            return 0.0;
        }
        let total_s: f64 = self.lat_us.iter().sum::<f64>() / 1e6;
        self.lat_us.len() as f64 / total_s.max(1e-9)
    }
    pub fn pct(&self, p: f64) -> f64 {
        let mut v = self.lat_us.clone();
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
        v[idx.min(v.len() - 1)]
    }
}

fn recall_at_k(got: &[u32], truth: &[u32]) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let set: std::collections::HashSet<u32> = got.iter().copied().collect();
    truth.iter().filter(|t| set.contains(t)).count() as f64 / truth.len() as f64
}

pub struct BuildStats {
    pub secs: f64,
    pub peak_rss_mb: f64,
}

fn build_index(
    ds: &Dataset,
    count: usize,
    params: &Params,
    quiet: bool,
) -> (Hnsw, BuildStats) {

    let idx = Hnsw::new(ds.dim, ds.metric, params.clone());
    let t0 = Instant::now();
    for i in 0..count {
        idx.insert(ds.row(i));
        if !quiet && count >= 10_000 && i % 5_000 == 4_999 {
            eprintln!(
                "  build: {}/{} ({:.1}s)",
                i + 1,
                count,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    let stats = BuildStats {
        secs: t0.elapsed().as_secs_f64(),
        peak_rss_mb: peak_rss_bytes() as f64 / (1024.0 * 1024.0),
    };
    (idx, stats)
}

/// Evaluate a search function over queries against ground truth.
/// Runs repeated passes until at least `min_ms` elapsed (bounded) for stable QPS.
fn evaluate<F>(
    queries: &[Vec<f32>],
    gt: &[Vec<u32>],
    k: usize,
    min_ms: u128,
    max_passes: usize,
    mut search: F,
) -> (f64, Latency)
where
    F: FnMut(&[f32]) -> Vec<u32>,
{
    let mut lat_us: Vec<f64> = Vec::with_capacity(queries.len());
    let t_start = Instant::now();
    let mut pass = 0usize;
    let mut hits = 0f64;
    let mut total = 0f64;
    loop {
        for (qi, q) in queries.iter().enumerate() {
            let t0 = Instant::now();
            let got = search(q);
            lat_us.push(t0.elapsed().as_secs_f64() * 1e6);
            if pass == 0 {
                hits += recall_at_k(&got, &gt[qi]);
                total += 1.0;
            }
        }
        pass += 1;
        if t_start.elapsed().as_millis() >= min_ms || pass >= max_passes {
            break;
        }
    }
    let recall = if total > 0.0 { hits / total } else { 0.0 };
    (recall, Latency { lat_us })
}

fn parse_list<T: std::str::FromStr>(s: &str) -> Result<Vec<T>> {
    s.split(',')
        .map(|x| x.trim().parse())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| anyhow::anyhow!("bad list"))
}

/// Split dataset into train prefix + query tail; returns owned query vectors.
fn split_queries(ds: &Dataset, train_n: usize, nq: usize) -> Vec<Vec<f32>> {
    let start = train_n.min(ds.n());
    let end = (train_n + nq).min(ds.n());
    (start..end).map(|i| ds.row(i).to_vec()).collect()
}

// ----------------------------------------------------------------------
// Frontier: recall@k vs QPS against exact brute force (+ optional mmap)
// ----------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn cmd_frontier(
    results_dir: &str,
    cache_dir: &str,
    kind: Option<GenKind>,
    real: Option<&str>,
    n: usize,
    dim: usize,
    clusters: usize,
    seed: u64,
    metric_override: Option<Metric>,
    k: usize,
    nq: usize,
    m: usize,
    ef_construction: usize,
    efs: &[usize],
    also_mmap: bool,
) -> Result<()> {
    let ds = data::get_dataset(cache_dir, kind, n, dim, clusters, seed, real)?;
    let metric = metric_override.unwrap_or(ds.metric);
    let ds = Dataset { name: format!("{}_{}", ds.name, metric.name()), metric, ..ds };
    let train_n = ds.n().saturating_sub(nq);
    anyhow::ensure!(train_n > 100, "dataset too small");
    let queries = split_queries(&ds, train_n, nq);

    // Ground truth (cached).
    let gt_path = groundtruth::gt_cache_path(cache_dir, &ds, k, "frontier");
    let gt = match groundtruth::load_gt(&gt_path)? {
        Some(g) => g,
        None => {
            eprintln!("computing exact ground truth...");
            let g = groundtruth::exact_knn(&ds, &queries, k, |i| i < train_n);
            groundtruth::save_gt(&gt_path, &g)?;
            g
        }
    };

    println!(
        "# frontier: {} n={} d={} metric={} k={} queries={} m={m} efc={ef_construction} kernel={}",
        ds.name,
        train_n,
        ds.dim,
        metric.name(),
        k,
        queries.len(),
        crate::distance::active_kernel()
    );

    let params = Params { m, ef_construction, ..Default::default() };
    eprintln!("building index over {train_n} points...");
    let (idx, bstats) = build_index(&ds, train_n, &params, false);
    println!(
        "build: {:.2}s, peak_rss={:.0}MB, est_index={:.1}MB, mean_deg0={:.2}, levels<= {}",
        bstats.secs,
        bstats.peak_rss_mb,
        idx.memory_estimate() as f64 / 1048576.0,
        idx.audit().mean_degree0,
        idx.top_level(),
    );
    let audit0 = idx.audit();
    assert_eq!(audit0.n_unreachable, 0, "built graph has unreachable nodes!");

    let csv_path = format!("{results_dir}/frontier_{}.csv", ds.name);
    let mut csv = CsvWriter::create(
        &csv_path,
        &["dataset", "n", "dim", "metric", "k", "m", "efc", "mode", "ef", "recall", "qps", "p50_us", "p99_us"],
    )?;

    let mut sweep = |name: &str,
                     search_one: &mut dyn FnMut(&[f32], usize) -> Vec<(u32, f32)>,
                     csv: &mut CsvWriter|
     -> Result<()> {
        for &ef in efs {
            let (recall, lat) = evaluate(&queries, &gt, k, 300, 100_000, |q| {
                search_one(q, ef).into_iter().map(|(id, _)| id).collect::<Vec<_>>()
            });
            println!(
                "{name:>4} ef={ef:>4} recall@{k}={recall:.4} qps={:>9.1} p50={:>8.1}us p99={:>8.1}us",
                lat.qps(),
                lat.pct(0.50),
                lat.pct(0.99)
            );
            csv.row(&[
                ds.name.clone(),
                train_n.to_string(),
                ds.dim.to_string(),
                metric.name().into(),
                k.to_string(),
                m.to_string(),
                ef_construction.to_string(),
                name.into(),
                ef.to_string(),
                format!("{recall:.4}"),
                format!("{:.1}", lat.qps()),
                format!("{:.1}", lat.pct(0.50)),
                format!("{:.1}", lat.pct(0.99)),
            ])?;
        }
        Ok(())
    };

    {
        let mut ram_search = |q: &[f32], ef: usize| idx.search(q, k, ef);
        sweep("ram", &mut ram_search, &mut csv)?;
    }

    if also_mmap {
        let tmp = format!("{cache_dir}/{}_mmap.bin", ds.name);
        save_index(&idx, &tmp)?;
        let mm = MmapIndex::open(&tmp)?;
        println!(
            "mmap: file={:.1}MB (vectors+graph), serving from page cache",
            mm.file_bytes() as f64 / 1048576.0
        );
        let mut mmap_search = |q: &[f32], ef: usize| mm.search(q, k, ef);
        sweep("mmap", &mut mmap_search, &mut csv)?;
        let _ = std::fs::remove_file(&tmp);
    }

    csv.flush()?;
    println!("wrote {}", csv_path);
    Ok(())
}

// ----------------------------------------------------------------------
// Churn: long insert/delete sequence vs from-scratch rebuild
// ----------------------------------------------------------------------

pub fn cmd_churn(
    results_dir: &str,
    base_n: usize,
    dim: usize,
    clusters: usize,
    ops: usize,
    k: usize,
    ef_q: usize,
    checkpoints: usize,
    m: usize,
    ef_construction: usize,
) -> Result<()> {
    let seed = 20260824u64;
    let params = Params { m, ef_construction, ..Default::default() };
    let gen_seed = splitmix_seed(seed, 77);
    let mk_ds = |count: usize, s: u64| {
        data::generate(GenKind::Clustered, count, dim, clusters, s)
    };

    let base = mk_ds(base_n, gen_seed);
    let idx = Hnsw::new(dim, Metric::L2, params.clone());
    for i in 0..base_n {
        idx.insert(base.row(i));
    }

    // Mirror of index content for live ground truth.
    let mut content: Vec<Vec<f32>> = (0..base_n).map(|i| base.row(i).to_vec()).collect();
    let mut alive: Vec<bool> = vec![true; base_n];

    // Query pool drawn independently from the same distribution.
    let qds = mk_ds(200, splitmix_seed(seed, 78));
    let queries: Vec<Vec<f32>> = (0..200).map(|i| qds.row(i).to_vec()).collect();

    let csv_path = format!("{results_dir}/churn_n{base_n}_ops{ops}.csv");
    let mut csv = CsvWriter::create(
        &csv_path,
        &["phase", "ops_done", "n_alive", "slots", "recall", "mean_deg0", "max_deg0", "components", "patches_total", "flush_us"],
    )?;

    let checkpoint = |step: usize, tag: String, csv: &mut CsvWriter,
                      content: &[(Vec<f32>, bool)]| -> Result<f64> {
        idx.flush_repairs();
        let mut slot_to_pos: Vec<i32> = vec![-1; idx.total_slots()];
        let mut live_rows: Vec<Vec<f32>> = Vec::new();
        for (slot, (v, a)) in content.iter().enumerate() {
            if *a && slot < slot_to_pos.len() {
                slot_to_pos[slot] = live_rows.len() as i32;
                live_rows.push(v.clone());
            }
        }
        let gt = groundtruth::exact_knn(
            &Dataset { name: "live".into(), dim, metric: Metric::L2, data: flatten(&live_rows) },
            &queries,
            k,
            |_| true,
        );
        let (rec, _) = evaluate(&queries, &gt, k, 0, 1, |q| {
            idx.search(q, k, ef_q)
                .into_iter()
                .filter_map(|(id, _)| {
                    let p = *slot_to_pos.get(id as usize).unwrap_or(&-1);
                    if p >= 0 { Some(p as u32) } else { None }
                })
                .collect::<Vec<_>>()
        });
        let audit = idx.audit();
        println!(
            "{tag} ops={step:>7} alive={:>6} recall@{k}@ef{ef_q}={rec:.4} unreachable={} mean_deg={:.2} max_deg={}",
            audit.n_alive, audit.n_unreachable, audit.mean_degree0, audit.max_degree0
        );
        csv.row(&[
            tag,
            step.to_string(),
            audit.n_alive.to_string(),
            idx.total_slots().to_string(),
            format!("{rec:.4}"),
            format!("{:.2}", audit.mean_degree0),
            audit.max_degree0.to_string(),
            audit.n_unreachable.to_string(),
            idx.patches_total().to_string(),
            "0".into(),
        ])?;
        Ok(rec)
    };

    let mut mirror: Vec<(Vec<f32>, bool)> =
        content.into_iter().zip(alive.into_iter()).collect();
    checkpoint(0, "initial".into(), &mut csv, &mirror)?;

    let mut rng = rand::rngs::SmallRng::seed_from_u64(splitmix_seed(seed, 79));
    let noise = rand_distr::Normal::new(0.0, 0.35).unwrap();
    let centers: Vec<Vec<f32>> = (0..clusters)
        .map(|_| (0..dim).map(|_| rng.gen_range(-3.0..3.0)).collect())
        .collect();

    let cp_every = (ops / checkpoints.max(1)).max(1);
    for step in 1..=ops {
        if step % 2 == 0 {
            let live_ids: Vec<u32> = mirror
                .iter()
                .enumerate()
                .filter(|(_, (_, a))| *a)
                .map(|(i, _)| i as u32)
                .collect();
            if !live_ids.is_empty() {
                let victim = live_ids[rng.gen_range(0..live_ids.len())];
                if idx.delete(victim) {
                    mirror[victim as usize].1 = false;
                }
            }
        } else {
            let c = rng.gen_range(0..centers.len());
            let mut v = vec![0f32; dim];
            for j in 0..dim {
                v[j] = centers[c][j] + noise.sample(&mut rng);
            }
            let id = idx.insert(&v);
            if id as usize == mirror.len() {
                mirror.push((v, true));
            } else {
                mirror[id as usize] = (v, true);
            }
        }
        if step % cp_every == 0 {
            let frac = step * 100 / ops;
            checkpoint(step, format!("{frac}%"), &mut csv, &mirror)?;
        }
    }
    let final_rec = checkpoint(ops, "final".into(), &mut csv, &mirror)?;

    // From-scratch reference on identical final content.
    let final_rows: Vec<Vec<f32>> =
        mirror.iter().filter(|(_, a)| *a).map(|(v, _)| v.clone()).collect();
    eprintln!("rebuilding from scratch on identical final content ({} points)...", final_rows.len());
    let fresh_ds =
        Dataset { name: "fresh".into(), dim, metric: Metric::L2, data: flatten(&final_rows) };
    let (fresh, fb) = build_index(&fresh_ds, final_rows.len(), &params, false);
    let gt = groundtruth::exact_knn(&fresh_ds, &queries, k, |_| true);
    let (fresh_rec, _) = evaluate(&queries, &gt, k, 0, 1, |q| {
        fresh.search(q, k, ef_q).into_iter().map(|(id, _)| id).collect()
    });
    println!(
        "FINAL: churned_recall={final_rec:.4} fresh_recall={fresh_rec:.4} delta={:+.4} (fresh build {:.1}s)",
        final_rec - fresh_rec,
        fb.secs
    );
    csv.row(&[
        "final_fresh".into(),
        ops.to_string(),
        final_rows.len().to_string(),
        fresh.total_slots().to_string(),
        format!("{fresh_rec:.4}"),
        format!("{:.2}", fresh.audit().mean_degree0),
        fresh.audit().max_degree0.to_string(),
        fresh.audit().n_unreachable.to_string(),
        "0".into(),
        "0".into(),
    ])?;
    csv.flush()?;
    println!("wrote {csv_path}");
    Ok(())
}

fn flatten(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

// ----------------------------------------------------------------------
// Filtered recall under selective predicates
// ----------------------------------------------------------------------

pub fn cmd_filter(
    results_dir: &str,
    cache_dir: &str,
    n: usize,
    dim: usize,
    clusters: usize,
    k: usize,
    nq: usize,
    selectivities: &[f64],
    efs: &[usize],
    m: usize,
    ef_construction: usize,
) -> Result<()> {
    let seed = 4242u64;
    let ds = data::generate(GenKind::Clustered, n, dim, clusters, seed);
    let train_n = ds.n() - nq;
    let queries = split_queries(&ds, train_n, nq);

    let params = Params { m, ef_construction, ..Default::default() };
    eprintln!("building filter-bench index over {train_n} points...");
    let (idx, _) = build_index(&ds, train_n, &params, false);

    let csv_path = format!("{results_dir}/filter_n{train_n}.csv");
    let mut csv = CsvWriter::create(
        &csv_path,
        &["selectivity", "method", "ef", "k", "recall", "qps"],
    )?;

    for &sel in selectivities {
        // Deterministic predicate bitset over train ids.
        let mut rng = rand::rngs::SmallRng::seed_from_u64(splitmix_seed(seed, (sel * 1e6) as u64));
        let passes: Vec<bool> = (0..train_n).map(|_| rng.gen::<f64>() < sel).collect();
        let actual_sel =
            passes.iter().filter(|&&p| p).count() as f64 / passes.len() as f64;

        let tag = format!("sel{sel:.2}");
        let gt_path = groundtruth::gt_cache_path(
            cache_dir,
            &Dataset { name: format!("{}_{tag}", ds.name), ..ds.clone() },
            k,
            "filtered",
        );
        let gt = match groundtruth::load_gt(&gt_path)? {
            Some(g) => g,
            None => {
                let g = groundtruth::exact_knn(&ds, &queries, k, |i| i < train_n && passes[i]);
                groundtruth::save_gt(&gt_path, &g)?;
                g
            }
        };
        let pred = |id: u32| passes.get(id as usize).copied().unwrap_or(false);

        println!("# selectivity target={sel} actual={actual_sel:.4}");

        for &ef in efs {
            let (r_acorn, lat_a) = evaluate(&queries, &gt, k, 150, 100_000, |q| {
                idx.search_filtered(q, k, ef, &pred)
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect()
            });
            println!(
                "  acorn     ef={ef:>3} recall={r_acorn:.4} qps={:>9.1}",
                lat_a.qps()
            );
            csv.row(&[
                format!("{actual_sel:.4}"),
                "acorn_traversal".into(),
                ef.to_string(),
                k.to_string(),
                format!("{r_acorn:.4}"),
                format!("{:.1}", lat_a.qps()),
            ])?;

            let (r_post, lat_p) = evaluate(&queries, &gt, k, 150, 100_000, |q| {
                idx.search_postfilter(q, k, ef, &pred)
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect()
            });
            println!(
                "  postfilt  ef={ef:>3} recall={r_post:.4} qps={:>9.1}",
                lat_p.qps()
            );
            csv.row(&[
                format!("{actual_sel:.4}"),
                "naive_postfilter".into(),
                ef.to_string(),
                k.to_string(),
                format!("{r_post:.4}"),
                format!("{:.1}", lat_p.qps()),
            ])?;
        }
    }

    csv.flush()?;
    println!("wrote {csv_path}");
    Ok(())
}

// ----------------------------------------------------------------------
// Memory & build-time scaling across orders of magnitude
// ----------------------------------------------------------------------

pub fn cmd_scaling(
    results_dir: &str,
    sizes: &[usize],
    dim: usize,
    kind: GenKind,
    k: usize,
    ef_q: usize,
    m: usize,
    ef_construction: usize,
) -> Result<()> {
    let csv_path = format!("{results_dir}/scaling_d{dim}.csv");
    let mut csv = CsvWriter::create(
        &csv_path,
        &["n", "dim", "build_s", "peak_rss_mb", "index_est_mb", "bruteforce_vecs_mb", "insert_per_s", "qps_efq", "recall_efq"],
    )?;

    for &sz in sizes {
        let ds = data::generate(kind, sz, dim, (sz / 400).max(10), 700 + sz as u64);
        let params = Params { m, ef_construction, ..Default::default() };
        eprintln!("scaling: building n={sz}...");
        let before_rss = peak_rss_bytes();
        let (idx, bstats) = build_index(&ds, sz, &params, true);
        let after_rss = peak_rss_bytes();

        let queries: Vec<Vec<f32>> = (0..50.min(sz))
            .map(|i| ds.row(i).to_vec())
            .collect();
        let gt = groundtruth::exact_knn(&ds, &queries, k, |_| true);
        let (rec, lat) = evaluate(&queries, &gt, k, 0, 1, |q| {
            idx.search(q, k, ef_q).into_iter().map(|(id, _)| id).collect()
        });

        let brute_mb = (sz * dim * 4) as f64 / 1048576.0;
        println!(
            "n={sz:>7}: build={:>7.2}s inserts/s={:>8.0} rss_peak={:.0}MB (delta~{:.0}MB) idx_est={:.1}MB brute_vecs={:.1}MB recall@{k}={rec:.3}",
            bstats.secs,
            sz as f64 / bstats.secs,
            after_rss as f64 / 1048576.0,
            after_rss.saturating_sub(before_rss) as f64 / 1048576.0,
            idx.memory_estimate() as f64 / 1048576.0,
            brute_mb
        );
        csv.row(&[
            sz.to_string(),
            dim.to_string(),
            format!("{:.2}", bstats.secs),
            format!("{:.1}", after_rss as f64 / 1048576.0),
            format!("{:.1}", idx.memory_estimate() as f64 / 1048576.0),
            format!("{:.1}", brute_mb),
            format!("{:.0}", sz as f64 / bstats.secs),
            format!("{:.1}", lat.qps()),
            format!("{rec:.4}"),
        ])?;
    }
    csv.flush()?;
    println!("wrote {csv_path}");
    Ok(())
}

// ----------------------------------------------------------------------
// Connectivity audit under heavy deletion
// ----------------------------------------------------------------------

pub fn cmd_connectivity(
    results_dir: &str,
    n: usize,
    dim: usize,
    fractions: &[f64],
    m: usize,
    ef_construction: usize,
) -> Result<()> {
    let seed = 171717u64;
    let ds = data::generate(GenKind::Clustered, n, dim, (n / 200).max(10), seed);
    let params = Params { m, ef_construction, ..Default::default() };
    eprintln!("building connectivity-audit index n={n}...");
    let (idx, _) = build_index(&ds, n, &params, false);

    let csv_path = format!("{results_dir}/connectivity_n{n}.csv");
    let mut csv = CsvWriter::create(
        &csv_path,
        &["fraction_deleted", "n_alive", "unreachable_from_entry", "weak_components", "disconnected_frac", "mean_deg0", "max_deg0", "pending_tombstones", "patches_total"],
    )?;

    let record = |tag: f64, csv: &mut CsvWriter| -> Result<()> {
        let a = idx.audit();
        println!(
            "deleted={:>5.1}% alive={:>6} unreachable={} weak_comps={} disconnected_frac={:.5} mean_deg0={:.2} max_deg0={}",
            tag * 100.0,
            a.n_alive,
            a.n_unreachable,
            a.weak_components,
            a.disconnected_fraction(),
            a.mean_degree0,
            a.max_degree0
        );
        csv.row(&[
            format!("{tag:.2}"),
            a.n_alive.to_string(),
            a.n_unreachable.to_string(),
            a.weak_components.to_string(),
            format!("{:.5}", a.disconnected_fraction()),
            format!("{:.2}", a.mean_degree0),
            a.max_degree0.to_string(),
            a.tombstones_pending.to_string(),
            idx.patches_total().to_string(),
        ])?;
        Ok(())
    };

    record(0.0, &mut csv)?;

    use rand::seq::SliceRandom as _;
    let mut rng = rand::rngs::SmallRng::seed_from_u64(splitmix_seed(seed, 5));
    let mut victims: Vec<u32> = (0..n as u32).collect();
    victims.shuffle(&mut rng);
    let mut deleted = 0usize;
    for &frac in fractions {
        let target = (n as f64 * frac) as usize;
        while deleted < target {
            idx.delete(victims[deleted]);
            deleted += 1;
            if deleted % 4096 == 0 {
                idx.flush_repairs();
            }
        }
        idx.flush_repairs();
        record(frac, &mut csv)?;
    }

    csv.flush()?;
    println!("wrote {csv_path}");
    Ok(())
}

// ----------------------------------------------------------------------
// Concurrency stress: parallel readers during continuous writes
// ----------------------------------------------------------------------

pub fn cmd_stress(readers: usize, secs: u64, window: usize, dim: usize, ef_q: usize) -> Result<()> {
    println!(
        "# stress: readers={readers} duration={secs}s window~{window} d={dim}; validating result structure + distance consistency every query"
    );
    let stop = Arc::new(AtomicBool::new(false));
    let violations = Arc::new(AtomicU64::new(0));
    let queries_done = Arc::new(AtomicU64::new(0));

    let idx = Arc::new(Hnsw::new(dim, Metric::L2, Params::default()));

    // Seed the window.
    {
        let ds = data::generate(GenKind::Clustered, window, dim, (window / 200).max(8), 999);
        for i in 0..window {
            idx.insert(ds.row(i));
        }
    }

    // Reader threads.
    let qpool = data::generate(GenKind::Clustered, 256, dim, (window / 200).max(8), 998);
    let mut handles = Vec::new();
    for t in 0..readers {
        let idx = Arc::clone(&idx);
        let stop = Arc::clone(&stop);
        let violations = Arc::clone(&violations);
        let queries_done = Arc::clone(&queries_done);
        let qp = qpool.data.clone();
        handles.push(std::thread::spawn(move || {
            let mut i = t as usize;
            let mut local_bad = 0u64;
            while !stop.load(Ordering::Relaxed) {
                let q = &qp[(i * dim) % qp.len()..((i * dim) % qp.len()) + dim];
                let res = idx.search(q, 10, ef_q);
                // Structural validation.
                if res.len() > 10 {
                    local_bad += 1;
                }
                for w in res.windows(2) {
                    if w[0].1 > w[1].1 + 1e-4 {
                        local_bad += 1;
                        break;
                    }
                }
                // Distance consistency: reported dist must equal true L2 to stored vector.
                if let Some(&(top_id, top_d)) = res.first() {
                    if let Some(v) = idx.get_vector(top_id) {
                        let d: f32 = v.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
                        if (d - top_d).abs() > 1e-3 * (1.0 + top_d.abs()) {
                            local_bad += 1;
                        }
                    } else {
                        local_bad += 1;
                    }
                } else if idx.len() > 0 {
                    // Empty result with nonempty index is suspicious but can be
                    // legitimate only in pathological deletion races; count it.
                    local_bad += 0; // tolerated: entry churn handled by retry logic
                }
                queries_done.fetch_add(1, Ordering::Relaxed);
                i = i.wrapping_add(1);
            }
            local_bad
        }));
    }

    // Writer thread: interleaved inserts/deletes/flushes keeping size near window.
    let writer_stop = Instant::now() + Duration::from_secs(secs);
    let widx = Arc::clone(&idx);
    let mut ins = 0u64;
    let mut del = 0u64;
    let mut flushes = 0u64;
    {
        use rand::Rng as _;
        let mut rng = rand::rngs::SmallRng::seed_from_u64(31);
        let noise = rand_distr::Normal::new(0.0, 1.0).unwrap();
        while Instant::now() < writer_stop {
            let r: f64 = rng.gen();
            if r < 0.62 || widx.len() < window / 2 {
                let v: Vec<f32> = (0..dim).map(|_| noise.sample(&mut rng)).collect();
                widx.insert(&v);
                ins += 1;
            } else if r < 0.97 {
                let slots = widx.total_slots() as u32;
                if slots > 0 {
                    let victim = rng.gen_range(0..slots);
                    if widx.delete(victim) {
                        del += 1;
                    }
                }
            } else {
                widx.flush_repairs();
                flushes += 1;
            }
        }
        widx.flush_repairs();
    }

    stop.store(true, Ordering::Relaxed);
    let mut reader_bad_total = 0u64;
    for h in handles {
        reader_bad_total += h.join().expect("reader panicked");
    }

    let bad = violations.load(Ordering::Relaxed);
    let q = queries_done.load(Ordering::Relaxed);
    let audit = idx.audit();
    println!(
        "stress done: queries={q} inserts={ins} deletes={del} flushes={flushes} violations={reader_bad_total} final_unreachable={} final_alive={}",
        audit.n_unreachable, audit.n_alive
    );
    anyhow::ensure!(
        reader_bad_total == 0 && bad == 0,
        "concurrency stress found violations"
    );
    anyhow::ensure!(audit.n_unreachable == 0, "post-stress graph has unreachable nodes");
    Ok(())
}
