//! Shared utilities: RSS measurement, ordering wrapper for f32 heaps, CSV output.

use std::io::Write as _;

/// Wrapper giving total order over f32 (NaN-safe) for use in BinaryHeap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrdF32(pub f32);

impl Eq for OrdF32 {}

impl PartialOrd for OrdF32 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF32 {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Heap item used by graph search: (distance, node id).
pub type Cand = (OrdF32, u32);

/// Peak resident set size of this process in bytes (ru_maxrss).
pub fn peak_rss_bytes() -> u64 {
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 {
            // macOS reports bytes; Linux reports KiB.
            #[cfg(target_os = "macos")]
            return ru.ru_maxrss as u64;
            #[cfg(not(target_os = "macos"))]
            return (ru.ru_maxrss as u64) * 1024;
        }
    }
    0
}

pub struct CsvWriter {
    w: std::io::BufWriter<std::fs::File>,
}

impl CsvWriter {
    pub fn create(path: &str, header: &[&str]) -> anyhow::Result<Self> {
        if let Some(dir) = std::path::Path::new(path).parent() {
            std::fs::create_dir_all(dir)?;
        }
        let f = std::fs::File::create(path)?;
        let mut w = std::io::BufWriter::new(f);
        writeln!(w, "{}", header.join(","))?;
        Ok(Self { w })
    }

    pub fn row(&mut self, cells: &[String]) -> anyhow::Result<()> {
        writeln!(self.w, "{}", cells.join(","))?;
        Ok(())
    }

    pub fn flush(mut self) -> anyhow::Result<()> {
        self.w.flush()?;
        Ok(())
    }
}

/// Public list parser used by the CLI.
pub fn parse_list_pub<T: std::str::FromStr>(s: &str) -> anyhow::Result<Vec<T>> {
    s.split(',')
        .map(|x| x.trim().parse())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| anyhow::anyhow!("bad list {s:?}"))
}

/// Simple deterministic RNG seed derivation.
pub fn splitmix_seed(base: u64, stream: u64) -> u64 {
    let mut z = base
        .wrapping_add(stream.wrapping_mul(0x9E3779B97F4A7C15))
        .wrapping_mul(0xBF58476D1CE4E5B9);
    z ^= z >> 30;
    z = z.wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    z
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ord_f32_total_order() {
        let mut v = vec![OrdF32(f32::NAN), OrdF32(-1.0), OrdF32(0.0), OrdF32(3.5)];
        v.sort();
        assert!(v[0].0.is_nan() || v[3].0.is_nan()); // NaN placement defined by total_cmp (NaN > everything except NaN)
        assert_eq!(v.iter().filter(|o| o.0 == -1.0).count(), 1);
    }

    #[test]
    fn splitmix_deterministic() {
        assert_eq!(splitmix_seed(7, 1), splitmix_seed(7, 1));
        assert_ne!(splitmix_seed(7, 1), splitmix_seed(7, 2));
    }
}
