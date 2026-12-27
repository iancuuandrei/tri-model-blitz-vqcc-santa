"""prog2jobs.py in.prog out.jobs [seed] : programs as start jobs (longest first)"""
import sys
R=[];cur=None
for l in open(sys.argv[1]):
    w=l.split()
    if w[0]=='R': cur=[w[1],[]]; R.append(cur)
    else: cur[1].append(l)
R.sort(key=lambda r:-len(r[1]))
with open(sys.argv[2],'w',newline='\n') as f:
    for k,(i,p) in enumerate(R): f.write(f"J {i} 0 {int(sys.argv[3]) if len(sys.argv)>3 else k+1} {len(p)}\n"+''.join(p))
print(len(R),'jobs mean',sum(len(p) for _,p in R)/len(R))
