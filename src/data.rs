//! Dataset generation, caching, and loading (synthetic + real embeddings).

use anyhow::{ensure, Context};
use rand::SeedableRng;

use crate::distance::Metric;

#[derive(Clone)]
pub struct Dataset {
    pub name: String,
    pub dim: usize,
    pub metric: Metric,
    /// Row-major n x dim.
    pub data: Vec<f32>,
}

impl Dataset {
    pub fn n(&self) -> usize {
        self.data.len() / self.dim
    }
    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
    pub fn rows(&self) -> impl Iterator<Item = &[f32]> {
        self.data.chunks_exact(self.dim)
    }

    pub fn save(&self, path: &str) -> anyhow::Result<()> {
        let mut buf = Vec::with_capacity(64 + self.data.len() * 4);
        buf.extend_from_slice(b"ANVDSET1");
        buf.extend_from_slice(&(self.dim as u32).to_le_bytes());
        buf.extend_from_slice(&(self.n() as u32).to_le_bytes());
        buf.push(metric_byte(self.metric));
        let nb = self.name.as_bytes();
        buf.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        buf.extend_from_slice(nb);
        while buf.len() % 16 != 0 {
            buf.push(0);
        }
        for v in &self.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(d) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(path, buf)?;
        Ok(())
    }

    pub fn load(path: &str) -> anyhow::Result<Dataset> {
        let raw = std::fs::read(path)?;
        ensure!(raw.len() > 21 && &raw[..8] == b"ANVDSET1", "bad dataset magic");
        let le32 =
            |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let dim = le32(8) as usize;
        let n = le32(12) as usize;
        let metric = metric_unbyte(raw[16])?;
        let nl = le32(17) as usize;
        let name_off = 21;
        let name = String::from_utf8(raw[name_off..name_off + nl].to_vec())?;
        let mut off = name_off + nl;
        off += (16 - (off % 16)) % 16;
        ensure!(raw.len() >= off + n * dim * 4, "truncated dataset");
        let mut data = vec![0f32; n * dim];
        for (i, slot) in data.iter_mut().enumerate() {
            *slot = f32::from_le_bytes(raw[off + 4 * i..off + 4 * i + 4].try_into().unwrap());
        }
        Ok(Dataset { name, dim, metric, data })
    }
}

fn metric_byte(m: Metric) -> u8 {
    match m {
        Metric::L2 => 0,
        Metric::Cosine => 1,
        Metric::Dot => 2,
    }
}
fn metric_unbyte(b: u8) -> anyhow::Result<Metric> {
    Ok(match b {
        0 => Metric::L2,
        1 => Metric::Cosine,
        2 => Metric::Dot,
        other => anyhow::bail!("bad metric byte {other}"),
    })
}

/// Synthetic dataset kinds used by the characterization suite.
#[derive(Clone, Copy, Debug)]
pub enum GenKind {
    /// K well-separated Gaussian clusters (low-dim classic).
    Clustered,
    /// Isotropic Gaussian (near-uniform, hard for graph indexes).
    UniformGaussian,
    /// Uniform in the unit hypercube.
    Hypercube,
}

pub fn generate(kind: GenKind, n: usize, dim: usize, clusters: usize, seed: u64) -> Dataset {
    use rand_distr::{Distribution, Normal, Uniform};
    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();
    let cluster_noise = Normal::new(0.0, 0.35).unwrap();
    let uni = Uniform::new(-3.0, 3.0);
    let mut data = vec![0f32; n * dim];

    match kind {
        GenKind::Clustered => {
            let centers: Vec<Vec<f32>> = (0..clusters.max(1))
                .map(|_| (0..dim).map(|_| uni.sample(&mut rng) * 2.0).collect())
                .collect();
            for i in 0..n {
                let c = &centers[i % centers.len()];
                for j in 0..dim {
                    data[i * dim + j] = c[j] + cluster_noise.sample(&mut rng);
                }
            }
        }
        GenKind::UniformGaussian => {
            for x in data.iter_mut() {
                *x = normal.sample(&mut rng);
            }
        }
        GenKind::Hypercube => {
            let u01 = Uniform::new(0.0f32, 1.0);
            for x in data.iter_mut() {
                *x = u01.sample(&mut rng);
            }
        }
    }

    let name = format!(
        "{:?}_n{}_d{}_c{}_s{}",
        kind, n, dim, clusters, seed
    )
    .to_lowercase();
    Dataset { name, dim, metric: Metric::L2, data }
}

/// Real embeddings: MNIST raw pixel vectors (60k x 784), downloaded once and
/// cached as .annv. Uses system curl + gzip; errors clearly when offline.
pub fn load_mnist(cache_dir: &str, max_n: usize) -> anyhow::Result<Dataset> {
    let ds_path = format!("{cache_dir}/mnist_{max_n}.annv");
    if std::path::Path::new(&ds_path).exists() {
        return Dataset::load(&ds_path);
    }
    let gz = format!("{cache_dir}/train-images-idx3-ubyte.gz");
    std::fs::create_dir_all(cache_dir)?;
    if !std::path::Path::new(&gz).exists() {
        let url = "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz";
        let status = std::process::Command::new("curl")
            .args(["-sfL", "--retry", "3", "-o", &gz, url])
            .status()
            .context("spawning curl")?;
        ensure!(status.success(), "download failed (offline?): {url}");
    }
    let raw_path = format!("{cache_dir}/train-images-idx3-ubyte");
    if !std::path::Path::new(&raw_path).exists() {
        let status = std::process::Command::new("gzip")
            .args(["-dc", &gz])
            .stdout(std::process::Stdio::from(
                std::fs::File::create(&raw_path)?,
            ))
            .status()?;
        ensure!(status.success(), "gzip decompress failed");
    }
    let raw = std::fs::read(&raw_path)?;
    ensure!(raw.len() > 16, "short IDX file");
    let magic = u32::from_be_bytes(raw[0..4].try_into().unwrap());
    ensure!(magic == 2051, "not an image IDX file");
    let cnt = u32::from_be_bytes(raw[4..8].try_into().unwrap()) as usize;
    let rows = u32::from_be_bytes(raw[8..12].try_into().unwrap()) as usize;
    let cols = u32::from_be_bytes(raw[12..16].try_into().unwrap()) as usize;
    let dim = rows * cols;
    let n = cnt.min(max_n);
    let mut data = vec![0f32; n * dim];
    for i in 0..n {
        for j in 0..dim {
            data[i * dim + j] = raw[16 + i * dim + j] as f32 / 255.0;
        }
    }
    let ds = Dataset {
        name: format!("mnist{dim}_n{n}"),
        dim,
        metric: Metric::L2,
        data,
    };
    ds.save(&ds_path)?;
    Ok(ds)
}

/// Get-or-build a dataset spec into the cache dir.
pub fn get_dataset(
    cache_dir: &str,
    kind: Option<GenKind>,
    n: usize,
    dim: usize,
    clusters: usize,
    seed: u64,
    real: Option<&str>,
) -> anyhow::Result<Dataset> {
    if let Some(name) = real {
        if name == "mnist" {
            return load_mnist(cache_dir, n);
        }
        anyhow::bail!("unknown real dataset {name} (supported: mnist)");
    }
    let kind = kind.context("synthetic datasets need --kind")?;
    let ds = generate(kind, n, dim, clusters, seed);
    // Cache synthetic sets too (deterministic anyway, but keeps runs comparable).
    let path = format!("{cache_dir}/{}.annv", ds.name);
    if !std::path::Path::new(&path).exists() {
        ds.save(&path)?;
    } else {
        return Dataset::load(&path);
    }
    Ok(ds)
}
