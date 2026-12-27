import io
def rd(p): return io.open(p, encoding='utf-8').read()
def wr(p, s): io.open(p, 'w', encoding='utf-8', newline='\n').write(s)
p = 'src/search.rs'
s = rd(p)
old = """                        if let Some(r) = apply(op, a, b, lim) {
                            if !self.pool_tab.contains(r)
                                && !self.f1_tab.contains(r)
                                && self.f2_tab.insert(r, self.f2v.len() as u32)
                            {
                                self.f2v.push(r);
                                self.f2r.push((op, a, b));
                            }
                        }"""
new = """                        if let Some(r) = apply(op, a, b, lim) {
                            if self.pool_tab.contains(r) || self.f1_tab.contains(r) {
                                continue;
                            }
                            if self.f2_tab.insert(r, self.f2v.len() as u32) {
                                self.f2v.push(r);
                                self.f2r.push((op, a, b));
                                self.f2x.push(x);
                            } else if let Some(ix) = self.f2_tab.get(r) {
                                let ix = ix as usize;
                                if x < self.f2x[ix] {
                                    self.f2r[ix] = (op, a, b);
                                    self.f2x[ix] = x;
                                }
                            }
                        }"""
assert old in s, 1
s = s.replace(old, new)
s = s.replace("""    pub f2r: Vec<(u8, u64, u64)>,
    pub f2_tab: Table,""", """    pub f2r: Vec<(u8, u64, u64)>,
    pub f2x: Vec<u64>,
    pub f2_tab: Table,""")
s = s.replace("""            f2r: vec![],
            f2_tab""", """            f2r: vec![],
            f2x: vec![],
            f2_tab""")
s = s.replace("""        self.f2v.clear();
        self.f2r.clear();
        if with_f2 {""", """        self.f2v.clear();
        self.f2r.clear();
        self.f2x.clear();
        if with_f2 {""")
s = s.replace("""        self.has_f2 = with_f2;""", """        self.has_f2 = with_f2;
        {
            let mut idx: Vec<usize> = (0..self.f1v.len()).collect();
            idx.sort_unstable_by_key(|&i| self.f1v[i]);
            let v2: Vec<u64> = idx.iter().map(|&i| self.f1v[i]).collect();
            let r2: Vec<(u8, u64, u64)> = idx.iter().map(|&i| self.f1r[i]).collect();
            self.f1v = v2;
            self.f1r = r2;
            self.f1_tab.reset(self.f1v.len());
            for (i, &v) in self.f1v.iter().enumerate() {
                self.f1_tab.insert(v, i as u32);
            }
        }""")
old3 = """            3 => {
                if !self.has_f2 {
                    return None;
                }
                // G1 ∩ F2
                for pi in 0..self.pool.len() {
                    let cv = self.pool[pi];
                    let n = inverses(t, cv, lim, &mut inv);
                    for &(p1, op, cf) in &inv[..n] {
                        if self.f2_tab.contains(p1) {
                            let mut out = vec![];
                            self.emit_step(mk(op, cv, p1, cf, t), &mut out);
                            return Some(out);
                        }
                    }
                }"""
new3 = """            3 => {
                if !self.has_f2 {
                    return None;
                }
                let mut best: Option<(usize, u64, Vec<Ins>)> = None;
                // G1 ∩ F2
                for pi in 0..self.pool.len() {
                    let cv = self.pool[pi];
                    let n = inverses(t, cv, lim, &mut inv);
                    for &(p1, op, cf) in &inv[..n] {
                        if self.f2_tab.contains(p1) {
                            let mut out = vec![];
                            self.emit_step(mk(op, cv, p1, cf, t), &mut out);
                            let sc = plan_score(&out);
                            if best.as_ref().map_or(true, |b| (out.len(), sc) < (b.0, b.1)) {
                                best = Some((out.len(), sc, out));
                            }
                        }
                    }
                }
                // F1 x F1 (collect a few)
                {
                    let mut hits = 0;
                    for xi in 0..self.f1v.len() {
                        let x = self.f1v[xi];
                        let n = inverses(t, x, lim, &mut inv);
                        for &(y, op, xf) in &inv[..n] {
                            if self.f1_tab.contains(y) {
                                let mut out = vec![];
                                self.emit_step(mk(op, x, y, xf, t), &mut out);
                                let sc = plan_score(&out);
                                if best.as_ref().map_or(true, |b| (out.len(), sc) < (b.0, b.1)) {
                                    best = Some((out.len(), sc, out));
                                }
                                hits += 1;
                            }
                        }
                        if hits >= 24 {
                            break;
                        }
                    }
                    self.work += self.f1v.len() as u64;
                }
                if let Some((_, _, out)) = best {
                    return Some(out);
                }"""
assert old3 in s, 2
s = s.replace(old3, new3)
s = s.replace("""pub fn isqrt(n: u64) -> u64 {""", """/// Penalty for creating large non-final intermediates (small ones are reusable constants).
pub fn plan_score(out: &[Ins]) -> u64 {
    let mut s = 0u64;
    if out.len() > 1 {
        for ins in &out[..out.len() - 1] {
            let b = 64 - ins.r.leading_zeros() as u64;
            s += if b <= 16 { b / 4 } else { b };
        }
    }
    s
}

pub fn isqrt(n: u64) -> u64 {""")
wr(p, s)

p = 'src/driver.rs'
s = rd(p)
old = """    fn evict(&mut self) {
        while self.pool.len() > self.prm.cap {
            let mut best: Option<(u64, usize)> = None;
            for (i, &v) in self.pool.iter().enumerate() {
                if self.protect.contains(&v) {
                    continue;
                }
                let t = *self.last.get(&v).unwrap_or(&0);
                if best.map_or(true, |(bt, _)| t < bt) {
                    best = Some((t, i));
                }
            }"""
new = """    fn evict(&mut self) {
        while self.pool.len() > self.prm.cap {
            let mut best: Option<((u8, u64), usize)> = None;
            for (i, &v) in self.pool.iter().enumerate() {
                if self.protect.contains(&v) {
                    continue;
                }
                let t = *self.last.get(&v).unwrap_or(&0);
                let class = if self.keep.contains(&v) {
                    2
                } else if v < (1u64 << self.prm.small_bits) {
                    1
                } else {
                    0
                };
                let key = (class, t);
                if best.map_or(true, |(bk, _)| key < bk) {
                    best = Some((key, i));
                }
            }"""
assert old in s, 3
s = s.replace(old, new)
s = s.replace("""    max_ops: usize,
    stash: (u64, u64),
}""", """    max_ops: usize,
    stash: (u64, u64),
    keep: Vec<u64>,
}""", 1)
s = s.replace("""        max_ops: 1500,
        stash: (0, 0),
    };""", """        max_ops: 1500,
        stash: (0, 0),
        keep: if prm.hint_mode > 0 { hints.to_vec() } else { vec![] },
    };""")
s = s.replace("""    pub far_pick: u8,  // 0 smallest bits first, 1 largest first, 2 random
}""", """    pub far_pick: u8,  // 0 smallest bits first, 1 largest first, 2 random
    pub small_bits: u32,
}""")
s = s.replace("hint_mode: 0, far_pick: 0 }", "hint_mode: 0, far_pick: 0, small_bits: 22 }")
wr(p, s)
print("patched")
