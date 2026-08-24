fn main() {
    use ann::distance::Metric;
    use ann::index::{Hnsw, Params};
    use rand::{Rng, SeedableRng};
    use rand_distr::{Distribution, Normal};
    let normal = Normal::new(0.0, 0.4).unwrap();
    let mut rng = rand::rngs::SmallRng::seed_from_u64(9);
    let centers: Vec<Vec<f32>> = (0..12).map(|_| (0..16).map(|_| rng.gen_range(-3.0..3.0)).collect()).collect();
    let data: Vec<Vec<f32>> = (0..500).map(|i| { let c=&centers[i%12]; c.iter().map(|&x| x+normal.sample(&mut rng)).collect() }).collect();
    let idx = Hnsw::new(16, Metric::L2, Params{ef_construction:80, ..Default::default()});
    for v in &data { idx.insert(v); }
    ann::persist::save_index(&idx, "/tmp/dbg_idx.bin").unwrap();
    match ann::persist::load_index("/tmp/dbg_idx.bin") {
        Ok(i) => println!("loaded ok, len={}", i.len()),
        Err(e) => println!("ERR: {e}"),
    }
}
