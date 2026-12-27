// included inside struct FGC: from-scratch layered construction. Seeds (a few small values and a few values at half the target size) are drawn at
// random from the closure of the starts, then the targets are added one after the other, always the one with the cheapest re-derivation found by the kernels.
int tmpS = 0; vector<int> gc; double tGrow = 0;
vector<int> prof;                                       // seeds per size band (fractions of the target size): <.22, <.33, <.44, <.55, <.68
bool growProf() {
    static const double e[6] = {0.02, 0.22, 0.33, 0.44, 0.55, 0.68}; vector<u64> c; for (int b = 0; b < 5; b++) { const u64 lo = b ? (u64)pow(2, fieldB * e[b]) : 2, hi = (u64)pow(2, fieldB * e[b + 1]); int fail = 0; auto cnt = [&] { int k = 0; for (int q = 0; q < np; q++) k += pv[q] >= lo && pv[q] < hi; return k; }; while (cnt() < prof[b] && fail < 4) { s1Range(c, lo, hi - 1); bool ok = false; for (int g = 0; g < 50 && !c.empty(); g++) { const u64 v = c[rng.below((u32)c.size())]; if (v >= 2 && !look(v) && fl1(v)) { insertReal(v); recompute(); if (np > tbN * 5 / 4 + 8) { rebuildTable(); resupport(); recompute(); } ok = true; break; } } if (!ok) fail++; } } return true;
}
bool growSeed(int nSmall, int nMid) { if (!prof.empty()) { if (nMid > prof[2] + prof[3]) { prof[rng.below(4)]++; } return growProf(); }
    const u64 m0 = (u64)pow(2, fieldB / 2 - 2.2), m1 = (u64)pow(2, fieldB / 2 + 0.7); vector<u64> c; int guard = 0;
    auto cnt = [&](u64 a, u64 b) { int k = 0; for (int q = 0; q < np; q++) k += pv[q] >= a && pv[q] <= b; return k; };
    auto add = [&](u64 a, u64 b) { s1Range(c, a, b); for (int g = 0; g < 50 && !c.empty(); g++) { const u64 v = c[rng.below((u32)c.size())]; if (v >= 2 && !look(v) && fl1(v)) { insertReal(v); recompute(); if (np > tbN * 5 / 4 + 8) { rebuildTable(); resupport(); recompute(); } return true; } } return false; };
    while (cnt(2, 2048) < nSmall && guard++ < 200) if (!add(2, 2048)) break; guard = 0;
    while (cnt(m0, m1) < nMid && guard++ < 400) if (!add(m0, m1)) { if (!add((u64)pow(2, fieldB / 4), m0)) if (!add(2048, m1)) return false; }
    return true;
}
// cheapest plan for a target that is not in V, at most lim new values
bool growPlan(u64 t, int lim, DP& best) {
    val[tmpS] = t; mk[tmpS] = 1; dX = tmpS; int bE = lim + 1, cnt = 0; double bh = 1e9; prepRoot(); auto offer = [&](DP& q) { if (q.n > lim || q.n > bE) return; double h = 0; for (int k = 0; k < q.n; k++) h += hOf(q.v[k]); if (q.n < bE || h < bh - 1e-6) { bE = q.n; cnt = 0; bh = h; } if (q.n == bE && h < bh + 1e-6 && rng.below(++cnt) == 0) best = q; };
    for (int cl : {0, 1, 4, 5, 2, 6, 3}) { const int l = min(lim, bE); if (cl == 3 && bE <= lim) break; if (cl == 6 && l > 5 && bE <= lim) continue; if ((cl == 2 || cl == 3) && l < 3) continue; if (cl == 5 && l < 3) continue; kern(cl, tmpS, l, offer); } mk[tmpS] = 0; return bE <= lim;
}
bool grow(int nSmall, int nMid) {                       // V = starts on entry
    gc.clear(); kb2 = C.gb2; kb3 = C.gb3; tmpS = fre[0]; fre[0] = fre[nfre - 1]; fre[nfre - 1] = tmpS; nfre--; if (!growSeed(nSmall, nMid)) return false; vector<u64> R; for (u64 t : P.T) if (!look(t)) R.push_back(t); vector<DP> bp(R.size()); vector<int> bc(R.size(), 99); int stp = 0;
    while (!R.empty()) { mfBuild(); mfAge = 0; prodList((u64)pow(2, fieldB * 0.6)); if (stp++ % 2 == 0) genList(); flRebuild(); int mn = 99; for (size_t i = 0; i < R.size(); i++) { DP p; const int lim = min(MXN - 1, bc[i] == 99 ? MXN - 1 : bc[i]); if (growPlan(R[i], lim, p)) { bc[i] = p.n; bp[i] = p; } else bc[i] = 99; mn = min(mn, bc[i]); }
        if (mn == 99) { if (!prof.empty()) { int sm = 0; for (int z : prof) sm += z; if (sm > 150) return false; prof[1 + rng.below(3)] += 3; if (!growProf()) return false; continue; } if (!growSeed(nSmall, ++nMid)) return false; if (nMid > 120) return false; continue; } vector<int> c; for (size_t i = 0; i < R.size(); i++) if (bc[i] == mn) c.push_back(i); const int i = c[rng.below((u32)c.size())]; DP& p = bp[i]; bool ok = true; for (int k = 0; k < p.n; k++) { if (look(p.v[k])) continue; insertReal(p.v[k]); }
        insertReal(R[i]); { const int s = look(R[i]); flg[s] |= FT; remM[s >> 6] &= ~(1ull << (s & 63)); } if (!recompute()) return false; gc.push_back(mn); R.erase(R.begin() + i); bp.erase(bp.begin() + i); bc.erase(bc.begin() + i); if (np > tbN * 5 / 4 + 8) { rebuildTable(); resupport(); recompute(); } }
    fre[nfre++] = tmpS; kb2 = kb3 = 0; return true;
}
// restarts for secs CPU seconds; best value set as an ordered list of steps (no register limit yet)
int growBest(const Puzzle& p, const CfgF& c, u64 seed, double secs, int gs, int gm, vector<Step>& out, int& reps) {
    const double t0 = cpuNow(); int bn = 1 << 30; reps = 0; CfgF g = c; g.grow = 1; g.reg = 0; Rng rr(seed ^ 0x51ED); while (cpuNow() - t0 < secs || (bn == 1 << 30 && reps < 60)) { reps++; const int a = max(2, gs + (int)rr.below(7) - 3), b = max(6, gm + (int)rr.below(gm) - gm / 2); if (!init(p, {}, g, seed * 1000 + reps)) return -1; if (!grow(a, b)) continue; prune(); if (n < bn) { bn = n; out.clear(); for (int q = 1; q <= n; q++) { const int v = ord[q]; for (int k = 0; k < ns[v]; k++) { const int x = sup[v][k].p, y = sup[v][k].q; if (((flg[x] & FS) || pos[x] < q) && ((flg[y] & FS) || pos[y] < q)) { Step z; z.v = val[v]; z.a = val[x]; z.b = val[y]; out.push_back(z); break; } } } if ((int)out.size() != n) { bn = 1 << 30; continue; } } } return bn;
}
