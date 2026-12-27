"""Build super_plane38.exe: upgrades engine38.h greedy cover with:
  1. ncand = 48 (6x wider candidate beam at every waste-1 and waste-2 step!)
  2. w1-aware potential (1000 * n_zero_planes + n_w1_dirs) so even the early waste-2 phase
     steers into high-density waste-1/waste-0 pockets instead of choosing blindly!
  3. Test 8 seeds on k=5 and k=0 of coded_best_2250/factor.npz to check if we hit 94..95 pieces!
"""
import os, shutil, subprocess, time
import numpy as np
from pathlib import Path

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
JAKE_H = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\gen\dfthcsos")
SDIR = WORK / "super_plane38_build"
SDIR.mkdir(exist_ok=True)

shutil.copyfile(JAKE_H / "gf2.h", SDIR / "gf2.h")
shutil.copyfile(WORK / "plane38_build/plane.cc", SDIR / "plane.cc")

plan = (JAKE_H / "plan.h").read_text().split("inline void emit_forms(")[0]
plan = plan.replace('#include "kit/circ.h"', "").replace('#include "kit/gen.h"', "")
plan += "\n} // namespace vq\n#endif\n"
(SDIR / "plan.h").write_text(plan)

eng = (JAKE_H / "engine38.h").read_text()
# 1. Upgrade potential: when codim > 20, count n_w1_dirs (fast: 127 kernels); when codim <= 20, count 1000*n_zero_planes + n_w1_dirs!
old_pot = """    size_t n_zero_planes(const CSpan &S) const {
        const auto rS = rho(S);
        size_t cnt = 0;
        for (auto [a, b] : planes) cnt += !kernel2(rS[a], &rS[b]).empty();
        return cnt;
    }"""
new_pot = """    size_t n_zero_planes(const CSpan &S) const {
        const auto rS = rho(S);
        size_t w1_cnt = 0;
        for (uint32_t y = 1; y < 128; y++) w1_cnt += kernel2(rS[y], nullptr).size();
        if (n - S.dim > 22) return w1_cnt;
        size_t cnt = 0;
        for (auto [a, b] : planes) cnt += !kernel2(rS[a], &rS[b]).empty();
        return cnt * 1000 + w1_cnt;
    }"""
assert old_pot in eng
eng = eng.replace(old_pot, new_pot, 1)

# 2. Raise default ncand from 8 -> 32 in Engine38!
old_nc = "size_t ncand = 8,"
assert old_nc in eng
eng = eng.replace(old_nc, "size_t ncand = 32,", 1)

# 3. Strip compile() tail to output pieces directly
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
exe = WORK / "win_bin/super_plane38.exe"
subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", f"-I{SDIR}", str(SDIR / "plane.cc"), "-o", str(exe)], env=env, check=True)
print(f"Built {exe}!", flush=True)

# Quick benchmark: 8 seeds on k=5 and k=0!
words = np.load(WORK / "coded_best_2250/factor.npz")["angle_words"].astype(np.uint8)
for k in [5, 0]:
    t0 = time.time()
    dk = words[:, 5 * k : 5 * k + 5] ^ (words[:, 5 * k - 5 : 5 * k] if k else 0)
    p = subprocess.Popen([str(exe), "8", str(9000 + 100 * k)], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    out, _ = p.communicate(np.ascontiguousarray(dk, np.uint8).tobytes())
    assert p.returncode == 0
    lens = [int(line.split()[2]) for line in out.decode().splitlines()]
    print(f"super_plane38 k={k} ({time.time()-t0:.1f}s): pieces={lens} min={min(lens)}", flush=True)
