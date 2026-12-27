//! Persistent tabu state, grouped cone destruction, and exact register-priced acceptance.
use crate::{beam::*, dag::*, data::*, dict::*, hyper::*, learn::*};
#[derive(Clone, Copy)]
pub struct Settings {
    pub lookahead: bool,
    pub bank: usize,
    pub width: usize,
    pub rounds: usize,
    pub scan: usize,
    pub seed: V,
    pub alpha: f64,
    pub multi: bool,
    pub memory: bool,
    pub model: Option<Model>,
    pub limit: usize,
    pub wide: bool,
}
#[derive(Clone, Debug, Default)]
pub struct Counts {
    pub calls: usize,
    pub changes: usize,
    pub jumps: usize,
    pub injected: usize,
    pub accepted_hubs: usize,
    pub hubs: usize,
    pub f1: usize,
    pub f2: usize,
    pub banks: usize,
    pub peak: usize,
    pub feature_hits: usize,
    pub feature_calls: usize,
}
#[derive(Default)]
struct Memory {
    freq: Map<u16>,
    tabu: Set,
    tried: Map<u16>,
    stall: usize,
}
fn zob(g: &Graph) -> V {
    g.steps().iter().fold(0, |x, s| {
        x ^ mix(s.z) ^ mix(s.a.rotate_left(21) ^ s.b.rotate_right(11) ^ s.op as V)
    })
}
struct Proposal {
    roots: Vec<V>,
    patch: Vec<Step>,
    delta: i32,
    hub: bool,
}
impl Proposal {
    fn candidate(&self, p: &Puzzle, g: &Graph) -> Option<Graph> {
        let idx = self
            .roots
            .iter()
            .map(|x| g.ids.get(x).copied())
            .collect::<Option<Vec<_>>>()?;
        let cut = g.cut(&idx);
        g.patch(p, &cut, &self.patch)
    }
}
fn focus(g: &Graph, mem: &Memory, r: usize, rng: &mut V) -> Vec<usize> {
    let mut ids = g.targets();
    let mut more = vec![];
    if r > 0 {
        for i in g.n..g.s.len() {
            if g.goal[i] || g.uses[i] == 0 {
                continue;
            }
            let c = g.cut(&[i]);
            if c.saved < 4 {
                continue;
            }
            let freq = mem.tried.get(&g.s[i].z).copied().unwrap_or(0) as i32;
            more.push((
                c.saved as i32 * 10 + g.uses[i] as i32 * 4 + (rnd(rng) % 32) as i32 - 25 * freq,
                i,
            ));
        }
        more.sort_unstable_by_key(|x| std::cmp::Reverse(*x));
        ids.extend(more.iter().take(12).map(|p| p.1));
    }
    ids.truncate(63);
    ids
}
pub fn optimize(
    p: &Puzzle,
    orig: &Prog,
    config: &Settings,
    donors: &[Vec<Step>],
) -> (Prog, Counts) {
    let mut best = orig.clone();
    let mut active = best.clone();
    let mut g = Graph::compact(p, &decode(p, &best).unwrap());
    let mut mem = Memory::default();
    let mut stats = Counts::default();
    let mut seed = mix(config.seed + p.idx as V);
    if g.len() == p.required() {
        return (best, stats);
    }
    for round in 0..config.rounds {
        let hash = zob(&g);
        mem.tabu.insert(hash);
        if config.memory {
            for s in g.steps() {
                *mem.freq.entry(mix(s.z)).or_default() += 1
            }
        }
        let ids = focus(&g, &mem, round, &mut seed);
        let ts = ids.iter().map(|&i| g.s[i].z).collect::<Vec<_>>();
        let mut full: Map<V> = g.s.iter().map(|s| (s.z, 0)).collect();
        let mut saved = vec![];
        for (i, &j) in ids.iter().enumerate() {
            let c = g.cut(&[j]);
            saved.push(c.saved);
            for (k, &b) in c.blocked.iter().enumerate() {
                if b {
                    *full.get_mut(&g.s[k].z).unwrap() |= 1 << i
                }
            }
        }
        let base = select(&g, &full, config.bank, rnd(&mut seed));
        let mut dict = Dict::build(base, p.l, &full);
        dict.inject(donors, &full);
        if config.wide {
            dict.widen(&g, &full)
        }
        stats.banks += 1;
        stats.f1 += dict.one.e.len();
        stats.f2 += dict.two.e.len();
        stats.peak = stats.peak.max(dict.two.e.len());
        let frontier = if config.multi {
            Frontier::collect(&ts, &dict, &saved, &full, config.wide)
        } else {
            Frontier::default()
        };
        stats.hubs += frontier.hubs.len();
        let mut order = vec![];
        for (i, &t) in ts.iter().enumerate() {
            if saved[i] <= 3 {
                continue;
            }
            let repeat = if config.memory {
                mem.tried.get(&t).copied().unwrap_or(0)
            } else {
                0
            };
            let score = saved[i] as i32 * 10 + (rnd(&mut seed) % 21) as i32 - 17 * repeat as i32;
            order.push((std::cmp::Reverse(score), i))
        }
        order.sort_unstable();
        order.truncate(config.limit);
        let mut proposals = vec![];
        let jumping = config.memory && (mem.stall >= 2 || round % 3 == 2);
        let cache = FeatureCache::new();
        let ctx = |mask: V| Ctx {
            lookahead: config.lookahead,
            cache: &cache,
            d: &dict,
            full: &full,
            gravity: &frontier.gravity,
            model: config.model.as_ref(),
            freq: &mem.freq,
            jumping,
            width: config.width,
            mask,
            alpha: config.alpha,
            scan: config.scan,
        };
        for &(_, i) in &order {
            let t = ts[i];
            if config.memory {
                *mem.tried.entry(t).or_default() += 1
            }
            stats.calls += 1;
            let cap = (saved[i] + if jumping { 2 } else { 0 }).min(17);
            if let Some(v) = solve(&ctx(1 << i), t, cap)
                && !v.is_empty()
            {
                proposals.push(Proposal {
                    roots: vec![t],
                    delta: saved[i] as i32 - v.len() as i32,
                    patch: v,
                    hub: false,
                })
            }
        }
        // Destroy up to six goals connected by a collision; charge the shared anchor once.
        for hub in frontier.hubs.iter().take(if jumping { 10 } else { 4 }) {
            let mut mask = 0;
            let mut bill = 0;
            let mut roots = vec![];
            let mut tail = vec![];
            for h in &hub.hits {
                if !h.emit(&dict, &mut tail) {
                    roots.clear();
                    break;
                }
                mask |= 1 << h.id;
                bill += saved[h.id];
                roots.push(ts[h.id]);
            }
            if roots.len() < 2 || bill + 2 <= tail.len() {
                continue;
            }
            stats.calls += 1;
            let Some(mut v) = solve(&ctx(mask), hub.key, (bill + 2 - tail.len()).min(13)) else {
                continue;
            };
            v.extend(tail);
            stats.injected += 1;
            proposals.push(Proposal {
                roots,
                delta: bill as i32 - v.len() as i32,
                patch: v,
                hub: true,
            })
        }
        stats.feature_hits += cache.hits.get();
        stats.feature_calls += cache.calls.get();
        if config.multi && round >= 2 && proposals.len() >= 2 {
            // A joint cut frees a producer that would be pinned during individual moves.
            // The DAG constructor checks that no proposal still requires that producer.
            let singles = proposals.iter().filter(|a| !a.hub).collect::<Vec<_>>();
            let mut merged = vec![];
            for k in 2..=6.min(singles.len()) {
                let mut roots = vec![];
                let mut patch = vec![];
                let mut ids = vec![];
                for pr in singles.iter().take(k) {
                    roots.push(pr.roots[0]);
                    patch.extend_from_slice(&pr.patch);
                    ids.push(g.ids[&pr.roots[0]]);
                }
                let delta = g.cut(&ids).saved as i32 - patch.len() as i32;
                merged.push(Proposal {
                    roots,
                    patch,
                    delta,
                    hub: false,
                });
            }
            proposals.extend(merged)
        }
        proposals.sort_by_key(|a| (std::cmp::Reverse(a.delta), !a.hub));
        let mut accepted = 0;
        let mut jump = None;
        for pr in proposals {
            if pr.delta < 0 && !jumping {
                continue;
            }
            let Some(h) = pr.candidate(p, &g) else {
                continue;
            };
            if h.len() > active.len() + 2 {
                continue;
            }
            let fingerprint = zob(&h);
            if config.memory && mem.tabu.contains(&fingerprint) {
                continue;
            }
            let cap = active.len() + if jumping { 2 } else { 0 };
            let Some(prog) = h.allocate(48, config.multi, cap) else {
                continue;
            };
            if prog.len() < active.len() {
                if decode(p, &prog).is_none() {
                    panic!("bad candidate {}", p.id)
                }
                if pr.hub {
                    stats.accepted_hubs += 1
                }
                if prog.len() < best.len() {
                    best = prog.clone()
                }
                active = prog;
                g = h;
                accepted += 1;
                stats.changes += 1;
                mem.tabu.insert(fingerprint);
                jump = None;
            } else if jumping && (jump.is_none() || pr.hub) && round + 1 < config.rounds {
                jump = Some((h, prog, pr.hub))
            }
        }
        if accepted == 0 {
            mem.stall += 1
        } else {
            mem.stall = 0
        }
        if jumping
            && let Some((h, prog, hub)) = jump
            && (accepted == 0 || hub)
        {
            if decode(p, &prog).is_some() {
                g = h;
                active = prog;
                stats.jumps += 1;
                mem.stall = 0;
            }
        }
    }
    (best, stats)
}
