"""Super Plane38 v2:
  1. Concentrates nullity using w1_sq = sum_y (dim ker_y)^2 + 10000 * sum_{a,b} dim ker_{a,b}
     (rewarding MULTIPLE linearly independent zero-waste masks per plane, not just >=1!).
  2. Uses ncand = 96 during w1 steps (where codim in 17..29 -> triggers 95 or 94 piece cascades!).
  3. Tests on ALL 5 uncoded loaders k=0, 1, 5, 7, 11 of coded_best_2250/factor.npz and saves
     the best covers (<= 96, hunting for 94..95!) into super_planes_v2/!
"""
import json, os, shutil, subprocess, time
import numpy as np
from pathlib import Path

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
JAKE_H = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\gen\dfthcsos")
SDIR = WORK / "super_plane38_v2_build"
SDIR.mkdir(exist_ok=True)

shutil.copyfile(JAKE_H / "gf2.h", SDIR / "gf2.h")
shutil.copyfile(WORK / "plane38_build/plane.cc", SDIR / "plane.cc")

plan = (JAKE_H / "plan.h").read_text().split("inline void emit_forms(")[0]
plan = plan.replace('#include "kit/circ.h"', "").replace('#include "kit/gen.h"', "")
plan += "\n} // namespace vq\n#endif\n"
(SDIR / "plan.h").write_text(plan)

eng = (JAKE_H / "engine38.h").read_text()

# Upgrade potential: count TOTAL zero-waste kernel dimension (not just boolean!) + squared w1 kernel dim!
old_pot = """    size_t n_zero_planes(const CSpan &S) const {
        const auto rS = rho(S);
        size_t cnt = 0;
        for (auto [a, b] : planes) cnt += !kernel2(rS[a], &rS[b]).empty();
        return cnt;
    }"""
new_pot = """    size_t n_zero_planes(const CSpan &S) const {
        const auto rS = rho(S);
        size_t w1_sq = 0;
        size_t codim = n - S.dim;
        for (uint32_t y = 1; y < 128; y++) {
            size_t kd = kernel2(rS[y], nullptr).size();
            w1_sq += kd * kd;
        }
        if (codim > 23) return w1_sq;
        size_t zdim = 0;
        for (auto [a, b] : planes) zdim += kernel2(rS[a], &rS[b]).size();
        return zdim * 10000 + w1_sq;
    }"""
assert old_pot in eng
eng = eng.replace(old_pot, new_pot, 1)

# Use ncand = 64 in w1 phase, ncand = 24 in w2 phase (fast & deep!)
old_nc = "size_t ncand = 8,"
assert old_nc in eng
eng = eng.replace(old_nc, "size_t ncand = 64,", 1)

# Also: in w1, when n - S.dim <= 22, try up to 96 random w1 candidates!
old_w1_loop = "for (size_t i = 0; i < ncand; i++) cand.push_back(w1[rng.below(w1.size())]);"
new_w1_loop = """size_t nc_use = (n - S.dim <= 22) ? 96 : 32;
                for (size_t i = 0; i < nc_use; i++) cand.push_back(w1[rng.below(w1.size())]);"""
assert old_w1_loop in eng
eng = eng.replace(old_w1_loop, new_w1_loop, 1)

eng = eng[: eng.index("    compile(pieces, Acol, Bcol);")] + r"""
    printf("%zu %zu %zu", counts.dim_R, counts.waste, pieces.size());
    for (size_t i = 0; i < pieces.size(); i++) {
        const auto &p = pieces[i];
        printf(" %u %u %016llx%016llx%016llx %016llx%016llx%016llx %llu",
               p.y1 << 1, p.y2 << 1,
               (unsigned long long)Acol[i].w[2], (unsigned long long)Acol[i].w[1], (unsigned long long)Acol[i].w[0],
               (unsigned long long)Bcol[i].w[2], (unsigned long long)Bcol[i].w[1], (unsigned long long)Bcol[i].w[0],
               (unsigned long long)p.c);
    }
    puts(""); fflush(stdout);
}
}
#endif
"""
(SDIR / "engine38.h").write_text(eng)

env = os.environ.copy()
env["PATH"] = r"C:\Strawberry\c\bin;" + env.get("PATH", "")
exe = WORK / "win_bin/super_plane38_v2.exe"
subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", f"-I{SDIR}", str(SDIR / "plane.cc"), "-o", str(exe)], env=env, check=True)
print(f"Built {exe}!", flush=True)

words = np.load(WORK / "coded_best_2250/factor.npz")["angle_words"].astype(np.uint8)
out_dir = WORK / "super_planes_v2"
out_dir.mkdir(exist_ok=True)

for k in [5, 7, 11, 0, 1]:
    t0 = time.time()
    dk = words[:, 5 * k : 5 * k + 5] ^ (words[:, 5 * k - 5 : 5 * k] if k else 0)
    p = subprocess.Popen([str(exe), "8", str(30000 + 100 * k)], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    out, _ = p.communicate(np.ascontiguousarray(dk, np.uint8).tobytes())
    assert p.returncode == 0
    recs = []
    lens = []
    for i, line in enumerate(out.decode().splitlines()):
        v = line.split()
        dim_r, waste, n_p = int(v[0]), int(v[1]), int(v[2])
        lens.append(n_p)
        terms = [(int(y), int(z), int(a, 16), int(b, 16), int(s))
                 for y, z, a, b, s in zip(*[v[u::5] for u in range(3, 8)])]
        recs.append((n_p, waste, i, terms))
    recs.sort(key=lambda x: (x[0], x[1]))
    with (out_dir / f"{k}.jsonl").open("w") as f:
        for n_p, waste, sd, terms in recs:
            print(json.dumps([sd, waste, terms]), file=f)
    print(f"super_plane38_v2 k={k:2d} ({time.time()-t0:.1f}s): pieces={lens} min={min(lens)}", flush=True)
