//! Machine-readable per-row attribution and paired test results. No extrapolation to other rows.
use crate::data::*;
use crate::{BASE, read_prog};
use std::fmt::Write as _;
use std::fs;
fn compare(ids: &[usize], left: &[Prog], right: &[Prog]) -> String {
    let (mut l, mut r, mut w, mut loss, mut tie) = (0, 0, 0, 0, 0);
    for &i in ids {
        let (a, b) = (left[i].len(), right[i].len());
        l += a;
        r += b;
        match b.cmp(&a) {
            std::cmp::Ordering::Less => w += 1,
            std::cmp::Ordering::Greater => loss += 1,
            _ => tie += 1,
        }
    }
    format!(
        "{{\"puzzles\":{},\"control_ops\":{l},\"candidate_ops\":{r},\"saved\":{},\"wins\":{w},\"ties\":{tie},\"losses\":{loss}}}",
        ids.len(),
        l as i64 - r as i64
    )
}
pub fn report(ps: &[Puzzle], ans: &[Prog]) {
    let base = read_prog(BASE, ps);
    let warm = read_prog("warm.csv", ps);
    let all = (0..ps.len()).collect::<Vec<_>>();
    let test = (0..ps.len()).step_by(5).collect::<Vec<_>>();
    let cases = ["full", "log", "memoryless", "sequential"];
    let rows = cases.map(|name| read_prog(&format!("study_{name}.csv"), ps));
    for v in &rows {
        for (i, p) in v.iter().enumerate() {
            if i % 5 != 0 {
                assert_eq!(p, &warm[i])
            }
        }
    }
    let mut groups = Vec::new();
    let sizes = [497, 174, 71, 130, 89, 39];
    for (j, &name) in GROUPS.iter().enumerate() {
        let ids = all
            .iter()
            .copied()
            .filter(|&i| ps[i].group() == j)
            .collect::<Vec<_>>();
        let hold = ids
            .iter()
            .copied()
            .filter(|i| i % 5 == 0)
            .collect::<Vec<_>>();
        assert_eq!(ids.len(), sizes[j]);
        groups.push(format!("{{\"bucket\":\"{name}\",\"targets\":{},\"lower_bound\":{},\"reference_to_final\":{},\"log_vs_model\":{},\"memoryless_vs_adaptive\":{},\"sequential_vs_multi_belady\":{}}}",
             ids.iter().map(|&i|ps[i].t.len()).sum::<usize>(),ids.iter().map(|&i|ps[i].required()).sum::<usize>(),
             compare(&ids,&base,ans),compare(&hold,&rows[1],&rows[0]),compare(&hold,&rows[2],&rows[0]),compare(&hold,&rows[3],&rows[0])));
    }
    let tiny = all
        .iter()
        .copied()
        .filter(|&i| ps[i].l <= 512)
        .collect::<Vec<_>>();
    assert_eq!(tiny.len(), 16);
    let mut scores = String::from(
        "id,group,tiny,targets,lower_bound,reference,warm,study_full,study_log,study_memoryless,study_sequential,final\n",
    );
    for i in 0..ps.len() {
        let p = &ps[i];
        write!(
            scores,
            "{},{},{},{},{},{},{},",
            p.id,
            GROUPS[p.group()],
            u8::from(p.l <= 512),
            p.t.len(),
            p.required(),
            base[i].len(),
            warm[i].len()
        )
        .unwrap();
        for v in &rows {
            if i % 5 == 0 {
                write!(scores, "{}", v[i].len()).unwrap()
            }
            scores.push(',')
        }
        writeln!(scores, "{}", ans[i].len()).unwrap()
    }
    fs::write("per_puzzle.csv", scores).unwrap();
    let data = format!(
        "{{\"reference_to_final\":{},\"groups\":[{}],\"tiny_subset_of_indep_40b\":{},\"ablation\":{{\"starts_from\":\"warm.csv\",\"holdout\":\"every fifth row, zero-based indices 0, 5, ..., 995\",\"n\":{},\"seed\":591,\"rounds\":4,\"width\":4,\"bank\":52,\"scan_stride\":6,\"goal_budget\":16,\"log_alpha\":0.154,\"warm_vs_full\":{},\"log_vs_model\":{},\"memoryless_vs_adaptive\":{},\"sequential_vs_multi_belady\":{}}}}}",
        compare(&all, &base, ans),
        groups.join(","),
        compare(&tiny, &base, ans),
        test.len(),
        compare(&test, &warm, &rows[0]),
        compare(&test, &rows[1], &rows[0]),
        compare(&test, &rows[2], &rows[0]),
        compare(&test, &rows[3], &rows[0])
    );
    fs::write("measured.json", data).unwrap();
}
