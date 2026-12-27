"""Pin selected reusable components of the supplied clean-room puzzle solver.
No saved search state, profiles, or other submissions are loaded.
"""
from pathlib import Path
import hashlib
src=Path('../santa_neon_forensic_pt_lll/cleanroom_v4_pt.cpp').read_text(encoding="utf-8")
def section(a,b):
    return src[src.index(a):src.index(b,src.index(a))]
note='// Components from santa_neon_forensic_pt_lll/cleanroom_v4_pt.cpp\n'
s=note+section("using u64 =", "static constexpr int MAX_VALS")
s+=section("struct Rng {","static inline u64 mix64")
s+=section("static inline u64 mulmod64", "static void factorize64")
s+=src[src.index("static void factorize64"):src.index("\n}",src.index("static void factorize64"))+2]+"\n"
h=note+section('using u64 =','// ==================== 1. NUMBER-THEORETIC')
h+=section('struct NTBank {','    void build(const Puzzle& P')+'};\n'
h+=section('struct CleanScheduler {','    vector<u64> construct(int mode')+'};\n'
for file,data in [('arithmetic.inc',s),('chains.inc',h)]:
    Path(file).write_text(data)
    print(file,hashlib.sha256(data.encode()).hexdigest())
