# SPDX-License-Identifier: Apache-2.0
"""Independent R38 review. Execute from R38 through python -I -B guard.py review/probe.py."""
import csv, hashlib, os, subprocess as sp, sys, psutil
from pathlib import Path
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
me = psutil.Process()
me.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
assert len(me.cpu_affinity()) == 1
assert Path.cwd() == Path(__file__).resolve().parent and Path.cwd().name == "review"
os.environ["TMPDIR"] = os.environ["TMP"] = os.environ["TEMP"] = str(Path.cwd())
root = Path.cwd().parent
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def panel(key):
    file = root / "results" / f"baseline_{key}.tsv"
    seeds, first, skipped, attempts, reduced, prefix, skipsmall, proved, beats, hist = set(),0,0,0,0,0,0,0,0,[0]*5
    with file.open() as fp:
        for i,row in enumerate(csv.DictReader(fp,delimiter=" ")):
            pid,rep,k,seed,ab,f,j,a,s,n,d,rank,base = map(int,(row[q] for q in "pid rep k seed ab first used attempts skips result dmax rank base".split()))
            assert (f == -3)==(ab>13)
            assert (s == k-9 and a == s) if not j else (a==k-j+1 and s==k-j)
            assert n == f if j==k else (n==-1 or (j and n>=0))
            assert n<0 or d<=n<k
            first += (f==-3)
            skipped += s
            attempts += a
            reduced += (n>=0)
            prefix += (n>=0 and j<k)
            skipsmall += (f==-3 and k-d<=3)
            proved += (n==-2)
            beats += (n>=0 and rank-k+n<base)
            seeds.add((pid,rep,seed))
            hist[k-10]+=1
    print(key,"sha",sha(file),"rows",i+1,"skipped on first",first,"skipped prefixes",skipped,"of",attempts,
          "skipped exact domain",skipsmall,"reductions",reduced,"via shorter prefix",prefix,"proofs",proved,"below base",beats,"seed count",len(seeds),hist,flush=True)
    return seeds
print("parents",sha(root / "common" / "parents.txt"))
print("shared (pid,rep,seed)",len(panel(38100) & panel(38101)),flush=True)
if "--panel" in sys.argv:
    sys.exit(0)
# Use the R38 sources verbatim except for the out-of-scope R37 header.
# Only Term is needed from R37. The substitute is a three-uint64_t aggregate.
src = "#include <cstdint>\nnamespace windows37 { struct Term { std::uint64_t m[3]; }; }\n"
for file in ("common/abi.hpp","common/profile.hpp","chair/plane.hpp","chair/plane.cpp"):
    path = root / file
    print(file,sha(path),flush=True)
    src += '#line 1 "' + file + '"\n'
    for line in path.read_text().splitlines():
        src += ("" if line.startswith(('#include "',"#pragma once")) else line) + "\n"
src += '#line 1 "review/oracle.cpp"\n' + Path("oracle.cpp").read_text()
exe = Path.cwd() / "r38review.exe"
try:
    sp.run(["g++","-x","c++","-std=c++20","-O2","-march=native","-Wall","-Wextra","-Wl,--no-insert-timestamp","-o",str(exe),"-"],input=src,text=True,check=True,timeout=60,creationflags=sp.BELOW_NORMAL_PRIORITY_CLASS)
    sp.run([str(exe)],check=True,timeout=60,creationflags=sp.BELOW_NORMAL_PRIORITY_CLASS)
finally:
    exe.unlink(missing_ok=True)
