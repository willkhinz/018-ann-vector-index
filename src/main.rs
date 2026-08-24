use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

use ann::data::GenKind;
use ann::distance::Metric;
use ann::harness;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Kind {
    Clustered,
    Gaussian,
    Hypercube,
}

impl Kind {
    fn to_gen(self) -> GenKind {
        match self {
            Kind::Clustered => GenKind::Clustered,
            Kind::Gaussian => GenKind::UniformGaussian,
            Kind::Hypercube => GenKind::Hypercube,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum MetricArg {
    L2,
    Cosine,
    Dot,
}

impl MetricArg {
    fn to_metric(self) -> Metric {
        match self {
            MetricArg::L2 => Metric::L2,
            MetricArg::Cosine => Metric::Cosine,
            MetricArg::Dot => Metric::Dot,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "annctl",
    about = "HNSW-family ANN index: build, search, delete, and measure against exact brute force"
)]
struct Cli {
    /// Directory for CSV outputs.
    #[arg(long, global = true, default_value = "results")]
    results_dir: String,

    /// Directory for cached datasets / ground truth.
    #[arg(long, global = true, default_value = "cache")]
    cache_dir: String,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Fast end-to-end smoke of every benchmark at reduced sizes.
    Selftest,
    /// Recall@k vs QPS frontier against exact brute force (optionally mmap too).
    Frontier {
        #[arg(long)] kind: Option<Kind>,
        /// Real dataset name ("mnist") instead of --kind.
        #[arg(long)] real: Option<String>,
        #[arg(long, default_value_t = 20000)] n: usize,
        #[arg(long, default_value_t = 32)] dim: usize,
        #[arg(long, default_value_t = 50)] clusters: usize,
        #[arg(long, default_value_t = 7)] seed: u64,
        /// Override metric for synthetic sets (default l2).
        #[arg(long)] metric: Option<MetricArg>,
        #[arg(long, default_value_t = 10)] k: usize,
        #[arg(long, default_value_t = 200)] queries: usize,
        #[arg(long, default_value_t = 16)] m: usize,
        #[arg(long, default_value_t = 200)] efc: usize,
        #[arg(long, default_value = "8,16,24,32,48,64,96,128,192,256", value_parser = clap::value_parser!(String))]
        efs: String,
        /// Also save + reopen the index via mmap and sweep again.
        #[arg(long, default_value_t = false)] mmap: bool,
    },
    /// Long insert/delete churn with periodic recall checkpoints vs fresh rebuild.
    Churn {
        #[arg(long, default_value_t = 8000)] base_n: usize,
        #[arg(long, default_value_t = 32)] dim: usize,
        #[arg(long, default_value_t = 40)] clusters: usize,
        #[arg(long, default_value_t = 80000)] ops: usize,
        #[arg(long, default_value_t = 10)] k: usize,
        #[arg(long, default_value_t = 64)] ef: usize,
        #[arg(long, default_value_t = 4)] checkpoints: usize,
        #[arg(long, default_value_t = 16)] m: usize,
        #[arg(long, default_value_t = 200)] efc: usize,
    },
    /// Filtered recall under selective predicates: ACORN traversal vs naive post-filter.
    Filter {
        #[arg(long, default_value_t = 12000)] n: usize,
        #[arg(long, default_value_t = 32)] dim: usize,
        #[arg(long, default_value_t = 60)] clusters: usize,
        #[arg(long, default_value_t = 10)] k: usize,
        #[arg(long, default_value_t = 300)] queries: usize,
        #[arg(long, default_value = "0.5,0.1,0.01")] selectivities: String,
        #[arg(long, default_value = "64,128,256")] efs: String,
        #[arg(long, default_value_t = 16)] m: usize,
        #[arg(long, default_value_t = 200)] efc: usize,
    },
    /// Build time & memory scaling across dataset sizes.
    Scaling {
        #[arg(long, default_value = "500,5000,50000")] sizes: String,
        #[arg(long, default_value_t = 64)] dim: usize,
        #[arg(long, default_value = "gaussian")] kind: Kind,
        #[arg(long, default_value_t = 10)] k: usize,
        #[arg(long, default_value_t = 64)] efq: usize,
        #[arg(long, default_value_t = 16)] m: usize,
        #[arg(long, default_value_t = 200)] efc: usize,
    },
    /// Graph connectivity audit under progressively heavy deletion.
    Connectivity {
        #[arg(long, default_value_t = 6000)] n: usize,
        #[arg(long, default_value_t = 16)] dim: usize,
        #[arg(long, default_value = "0.3,0.6,0.9")] fractions: String,
        #[arg(long, default_value_t = 16)] m: usize,
        #[arg(long, default_value_t = 200)] efc: usize,
    },
    /// Concurrency stress: parallel readers during continuous inserts/deletes.
    Stress {
        #[arg(long, default_value_t = 4)] readers: usize,
        #[arg(long, default_value_t = 30)] secs: u64,
        #[arg(long, default_value_t = 4000)] window: usize,
        #[arg(long, default_value_t = 32)] dim: usize,
        #[arg(long, default_value_t = 48)] ef: usize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    std::fs::create_dir_all(&cli.results_dir)?;
    match cli.cmd {
        Cmd::Selftest => selftest(&cli.results_dir, &cli.cache_dir),
        Cmd::Frontier { kind, real, n, dim, clusters, seed, metric, k, queries, m, efc, efs, mmap } => {
            let efs_v: Vec<usize> = ann::util::parse_list_pub(&efs)?;
            harness::cmd_frontier(
                &cli.results_dir,
                &cli.cache_dir,
                kind.map(|k| k.to_gen()),
                real.as_deref(),
                n,
                dim,
                clusters,
                seed,
                metric.map(|mm| mm.to_metric()),
                k,
                queries,
                m,
                efc,
                &efs_v,
                mmap,
            )
        }
        Cmd::Churn { base_n, dim, clusters, ops, k, ef, checkpoints, m, efc } => harness::cmd_churn(
            &cli.results_dir, base_n, dim, clusters, ops, k, ef, checkpoints, m, efc,
        ),
        Cmd::Filter { n, dim, clusters, k, queries, selectivities, efs, m, efc } => {
            let sels: Vec<f64> = ann::util::parse_list_pub(&selectivities)?;
            let efs_v: Vec<usize> = ann::util::parse_list_pub(&efs)?;
            harness::cmd_filter(
                &cli.results_dir, &cli.cache_dir, n, dim, clusters, k, queries, &sels, &efs_v, m, efc,
            )
        }
        Cmd::Scaling { sizes, dim, kind, k, efq, m, efc } => {
            let sizes_v: Vec<usize> = ann::util::parse_list_pub(&sizes)?;
            harness::cmd_scaling(&cli.results_dir, &sizes_v, dim, kind.to_gen(), k, efq, m, efc)
        }
        Cmd::Connectivity { n, dim, fractions, m, efc } => {
            let fracs: Vec<f64> = ann::util::parse_list_pub(&fractions)?;
            harness::cmd_connectivity(&cli.results_dir, n, dim, &fracs, m, efc)
        }
        Cmd::Stress { readers, secs, window, dim, ef } => {
            harness::cmd_stress(readers, secs, window, dim, ef)
        }
    }
}

fn selftest(results_dir: &str, cache_dir: &str) -> Result<()> {
    println!("== selftest: miniature end-to-end run of every benchmark ==");
    println!("-- frontier (tiny clustered) --");
    harness::cmd_frontier(
        results_dir,
        cache_dir,
        Some(GenKind::Clustered),
        None,
        3000,
        16,
        30,
        1,
        Some(Metric::L2),
        10,
        100,
        12,
        80,
        &[16, 48, 128],
        false,
    )?;
    println!("-- filter (small) --");
    harness::cmd_filter(results_dir, cache_dir, 4000, 16, 40, 10, 100, &[0.1, 0.01], &[96], 12, 80)?;
    println!("-- churn (tiny) --");
    harness::cmd_churn(results_dir, 1200, 16, 20, 2400, 10, 64, 2, 12, 80)?;
    println!("-- connectivity (tiny) --");
    harness::cmd_connectivity(results_dir, 1500, 16, &[0.5, 0.9], 12, 80)?;
    println!("-- scaling (tiny) --");
    harness::cmd_scaling(results_dir, &[500, 2000], 24, GenKind::UniformGaussian, 10, 64, 12, 80)?;
    println!("-- stress (short) --");
    harness::cmd_stress(3, 3, 800, 16, 48)?;
    println!("SELFTEST OK");
    Ok(())
}
