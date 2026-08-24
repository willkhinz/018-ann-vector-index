//! Distance metrics with SIMD-accelerated kernels.
//!
//! All kernels return a "distance" where LOWER means CLOSER:
//!   * `L2`     -> squared euclidean distance
//!   * `Dot`    -> negated inner product (max-IP search = min negated dot)
//!   * `Cosine` -> handled by normalizing vectors to unit length at insert/query
//!                 time, then reusing the dot kernel: cos(a,b) = <a,b> for
//!                 unit vectors, so distance = 1 - <a,b>.
//!
//! Kernels are selected at runtime: explicit NEON (aarch64, baseline on all
//! Apple Silicon) or AVX2+FMA (x86_64, runtime-detected), with a scalar
//! fallback that is also used as the correctness oracle in tests.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    L2,
    Cosine,
    Dot,
}

impl Metric {
    pub fn parse(s: &str) -> anyhow::Result<Metric> {
        match s.to_ascii_lowercase().as_str() {
            "l2" | "euclidean" => Ok(Metric::L2),
            "cosine" | "angular" => Ok(Metric::Cosine),
            "dot" | "ip" | "inner_product" => Ok(Metric::Dot),
            other => Err(anyhow::anyhow!("unknown metric {other:?} (want l2|cosine|dot)")),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Metric::L2 => "l2",
            Metric::Cosine => "cosine",
            Metric::Dot => "dot",
        }
    }
}

/// Function computing the lower-is-better distance between two vectors of equal length.
pub type DistFn = fn(&[f32], &[f32]) -> f32;

/// Returns the best available kernel for `metric` on this CPU.
pub fn make_dist_fn(metric: Metric) -> DistFn {
    match metric {
        Metric::L2 => pick_l2(),
        // Cosine operates on normalized vectors; distance is 1 - dot.
        Metric::Cosine => pick_cosine(),
        Metric::Dot => pick_neg_dot(),
    }
}

fn pick_l2() -> DistFn {
    #[cfg(target_arch = "aarch64")]
    {
        l2_neon
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            l2_avx2
        } else {
            l2_scalar
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        l2_scalar
    }
}


/// Name of active kernel implementation (for reporting).
pub fn active_kernel() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        "neon"
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            "avx2+fma"
        } else {
            "scalar"
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "scalar"
    }
}

#[inline]
pub fn neg_dot_neon(a: &[f32], b: &[f32]) -> f32 {
    -dot_neon(a, b)
}

#[inline]
pub fn neg_dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    -dot_scalar(a, b)
}

#[inline]
pub fn cosine_neon(a: &[f32], b: &[f32]) -> f32 {
    1.0 - dot_neon(a, b)
}

#[inline]
pub fn cosine_scalar(a: &[f32], b: &[f32]) -> f32 {
    1.0 - dot_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
fn neg_dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    unsafe { -dot_avx2_raw(a, b) }
}

#[cfg(target_arch = "x86_64")]
fn cosine_avx2(a: &[f32], b: &[f32]) -> f32 {
    unsafe { 1.0 - dot_avx2_raw(a, b) }
}

fn pick_neg_dot() -> DistFn {
    #[cfg(target_arch = "aarch64")]
    {
        neg_dot_neon
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            neg_dot_avx2
        } else {
            neg_dot_scalar
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        neg_dot_scalar
    }
}

fn pick_cosine() -> DistFn {
    #[cfg(target_arch = "aarch64")]
    {
        cosine_neon
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            cosine_avx2
        } else {
            cosine_scalar
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        cosine_scalar
    }
}

// ---------------------------------------------------------------------------
// Scalar reference implementations
// ---------------------------------------------------------------------------

pub fn l2_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        let d;
        unsafe {
            d = [
                a.get_unchecked(i) - b.get_unchecked(i),
                a.get_unchecked(i + 1) - b.get_unchecked(i + 1),
                a.get_unchecked(i + 2) - b.get_unchecked(i + 2),
                a.get_unchecked(i + 3) - b.get_unchecked(i + 3),
            ];
        }
        s0 += d[0] * d[0];
        s1 += d[1] * d[1];
        s2 += d[2] * d[2];
        s3 += d[3] * d[3];
        i += 4;
    }
    while i < n {
        let d = a[i] - b[i];
        s0 += d * d;
        i += 1;
    }
    s0 + s1 + s2 + s3
}

pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        unsafe {
            s0 += a.get_unchecked(i) * b.get_unchecked(i);
            s1 += a.get_unchecked(i + 1) * b.get_unchecked(i + 1);
            s2 += a.get_unchecked(i + 2) * b.get_unchecked(i + 2);
            s3 += a.get_unchecked(i + 3) * b.get_unchecked(i + 3);
        }
        i += 4;
    }
    while i < n {
        unsafe {
            s0 += a.get_unchecked(i) * b.get_unchecked(i);
        }
        i += 1;
    }
    s0 + s1 + s2 + s3
}

// ---------------------------------------------------------------------------
// NEON (aarch64). NEON is baseline on arm64; intrinsics callable everywhere.
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn hsum4(v: std::arch::aarch64::float32x4_t) -> f32 {
    use std::arch::aarch64::*;
    vaddvq_f32(v)
}

#[cfg(target_arch = "aarch64")]
pub fn l2_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 16 <= n {
            for k in 0..4 {
                let off = i + k * 4;
                let av = vld1q_f32(pa.add(off));
                let bv = vld1q_f32(pb.add(off));
                let d = vsubq_f32(av, bv);
                let acc = match k {
                    0 => &mut acc0,
                    1 => &mut acc1,
                    2 => &mut acc2,
                    _ => &mut acc3,
                };
                *acc = vfmaq_f32(*acc, d, d);
            }
            i += 16;
        }
        while i + 4 <= n {
            let av = vld1q_f32(pa.add(i));
            let bv = vld1q_f32(pb.add(i));
            let d = vsubq_f32(av, bv);
            acc0 = vfmaq_f32(acc0, d, d);
            i += 4;
        }
        let mut s = hsum4(acc0) + hsum4(acc1) + hsum4(acc2) + hsum4(acc3);
        while i < n {
            let d = *pa.add(i) - *pb.add(i);
            s += d * d;
            i += 1;
        }
        s
    }
}

#[cfg(target_arch = "aarch64")]
pub fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 16 <= n {
            for k in 0..4 {
                let off = i + k * 4;
                let p = vmulq_f32(vld1q_f32(pa.add(off)), vld1q_f32(pb.add(off)));
                let acc = match k {
                    0 => &mut acc0,
                    1 => &mut acc1,
                    2 => &mut acc2,
                    _ => &mut acc3,
                };
                *acc = vaddq_f32(*acc, p);
            }
            i += 16;
        }
        while i + 4 <= n {
            let p = vmulq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            acc0 = vaddq_f32(acc0, p);
            i += 4;
        }
        let mut s = hsum4(acc0) + hsum4(acc1) + hsum4(acc2) + hsum4(acc3);
        while i < n {
            s += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        s
    }
}

// ---------------------------------------------------------------------------
// AVX2 + FMA (x86_64)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn l2_avx2_raw(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        for k in 0..4 {
            let off = i + k * 8;
            let av = _mm256_loadu_ps(pa.add(off));
            let bv = _mm256_loadu_ps(pb.add(off));
            let d = _mm256_sub_ps(av, bv);
            let acc = match k {
                0 => &mut acc0,
                1 => &mut acc1,
                2 => &mut acc2,
                _ => &mut acc3,
            };
            *acc = _mm256_fmadd_ps(d, d, *acc);
        }
        i += 32;
    }
    while i + 8 <= n {
        let av = _mm256_loadu_ps(pa.add(i));
        let bv = _mm256_loadu_ps(pb.add(i));
        let d = _mm256_sub_ps(av, bv);
        acc0 = _mm256_fmadd_ps(d, d, acc0);
        i += 8;
    }
    let mut s =
        horizontal_sum(acc0) + horizontal_sum(acc1) + horizontal_sum(acc2) + horizontal_sum(acc3);
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        s += d * d;
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn horizontal_sum(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let sums = _mm_add_ps(s, shuf);
    let shuf2 = _mm_addsub_ps(sums, _mm_setzero_ps());
    // extract lowest two lanes summed
    let t = _mm_hadd_ps(shuf2, shuf2);
    _mm_cvtss_f32(t)
}

#[cfg(target_arch = "x86_64")]
fn l2_avx2(a: &[f32], b: &[f32]) -> f32 {
    unsafe { l2_avx2_raw(a, b) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_avx2_raw(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        for k in 0..4 {
            let off = i + k * 8;
            let p = _mm256_mul_ps(_mm256_loadu_ps(pa.add(off)), _mm256_loadu_ps(pb.add(off)));
            let acc = match k {
                0 => &mut acc0,
                1 => &mut acc1,
                2 => &mut acc2,
                _ => &mut acc3,
            };
            *acc = _mm256_add_ps(*acc, p);
        }
        i += 32;
    }
    while i + 8 <= n {
        let p = _mm256_mul_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
        acc0 = _mm256_add_ps(acc0, p);
        i += 8;
    }
    let mut s =
        horizontal_sum(acc0) + horizontal_sum(acc1) + horizontal_sum(acc2) + horizontal_sum(acc3);
    while i < n {
        s += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    unsafe { dot_avx2_raw(a, b) }
}

/// Normalize `v` in place to unit L2 norm. Zero vectors are left unchanged.
pub fn normalize(v: &mut [f32]) {
    let n2 = crate::distance::dot_scalar(v, v);
    if n2 > 0.0 {
        let inv = 1.0 / n2.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
        (0..n).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect()
    }

    #[test]
    fn simd_matches_scalar_l2() {
        for dim in [1usize, 3, 4, 5, 7, 15, 16, 17, 31, 63, 64, 100, 257] {
            let a = rand_vec(dim, dim as u64 + 1);
            let b = rand_vec(dim, dim as u64 + 77);
            let r = make_dist_fn(Metric::L2)( &a, &b);
            let e = l2_scalar(&a, &b);
            assert!(
                (r - e).abs() <= 1e-3 * (1.0 + e.abs()),
                "dim={dim} simd={r} scalar={e}"
            );
        }
    }

    #[test]
    fn simd_matches_scalar_dot() {
        for dim in [1usize, 3, 4, 5, 7, 16, 33, 64, 129] {
            let a = rand_vec(dim, dim as u64 + 9);
            let b = rand_vec(dim, dim as u64 + 123);
            let f = make_dist_fn(Metric::Dot);
            let r = f(&a, &b);
            let e = -dot_scalar(&a, &b);
            assert!(
                (r - e).abs() <= 1e-3 * (1.0 + e.abs()),
                "dim={dim} simd={r} scalar={e}"
            );
        }
    }

    #[test]
    fn known_values() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        assert!((make_dist_fn(Metric::L2)(&a, &b) - 2.0).abs() < 1e-6);
        assert!((make_dist_fn(Metric::Dot)(&a, &b) - 0.0).abs() < 1e-6);
        let c = vec![2.0, 0.0, 0.0];
        assert!((make_dist_fn(Metric::Dot)(&a, &c) + 2.0).abs() < 1e-6); // negated IP
    }

    #[test]
    fn cosine_via_normalization() {
        let mut a = vec![3.0, 4.0];
        let mut b = vec![4.0, 3.0];
        normalize(&mut a);
        normalize(&mut b);
        let d = make_dist_fn(Metric::Cosine)(&a, &b);
        let expected = 1.0 - (24.0 / 25.0);
        assert!((d - expected).abs() < 1e-6);
    }

    #[test]
    fn zero_vector_normalize_is_noop() {
        let mut z = vec![0.0f32; 8];
        normalize(&mut z);
        assert!(z.iter().all(|&x| x == 0.0));
    }
}
