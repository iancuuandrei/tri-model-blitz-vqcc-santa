"""mkjobs.py <front|clean|csv path> <out> <seeds> id... : job file for gcg-style engines"""
import sys; sys.path.insert(0,'tools')
from elf import *
src,out,seeds,ids=sys.argv[1],sys.argv[2],[int(x) for x in sys.argv[3].split(',')],sys.argv[4:]
P=load_puzzles(); F=load_progs({'front':FRONT,'clean':CLEAN}.get(src,src),P)
if ids==['bench']: ids=json.load(open('data/bench12.json'))
with open(out,'w',newline='\n') as f:
    for s in seeds:
        for k in ids:
            f.write(f"J {k} 0 {s} {len(F[k])}\n"); f.writelines(f"{o} {a} {b} {d}\n" for o,a,b,d in F[k])
