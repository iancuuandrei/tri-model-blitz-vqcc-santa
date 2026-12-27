mod factor;
use rayon::prelude::*;
fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args[1], "--threads");
    let n = args[2].parse::<usize>().unwrap();
    assert!((1..=6).contains(&n));
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .unwrap();
    let p =
        referee::read_puzzles(&std::fs::read("../../data/official/puzzles.csv").unwrap()).unwrap();
    let start = std::time::Instant::now();
    for c in p.chunks(25) {
        c.par_iter().for_each(|p| {
            if !factor::exists(p) {
                factor::prepare(p)
            }
            factor::visit(p, |_, _, _| {});
        });
        println!(
            "{} {:.3}s",
            c.last().unwrap().id,
            start.elapsed().as_secs_f64()
        );
    }
}
