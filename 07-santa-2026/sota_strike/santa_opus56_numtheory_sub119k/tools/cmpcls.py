"""cmpcls.py meta.json log... : best per puzzle next to frontier and clean-room lengths; reads CX and FGC style log lines"""
import sys,json,re
meta=json.load(open(sys.argv[1])); res=[]
for fn in sys.argv[2:]:
    d={}
    for l in open(fn,errors='ignore'):
        w=l.split()
        if len(w)>8 and w[0]=='CX': d.setdefault(w[1],[]).append(int(w[7]))
        elif len(w)==4 and w[0]=='R': d.setdefault(w[1],[]).append(int(w[3]))
    res.append(d)
print('%-12s %5s %5s %5s |'%('id','bits','front','clean'),' '.join('%10s'%f.split('/')[-1][:10].replace('.log','') for f in sys.argv[2:]))
tot=[0]*len(res)
for i,f,c,b in sorted(meta,key=lambda r:(r[3],r[1])):
    o=[]
    for k,d in enumerate(res):
        v=d.get(i); o.append('%10s'%('-' if not v else '%.1f'%(sum(v)/len(v)))); tot[k]+=sum(v)/len(v) if v else 0
    print('%-12s %5.1f %5d %5d |'%(i,b,f,c),' '.join(o))
print('%-12s %5s %5d %5d |'%('sum','',sum(m[1] for m in meta),sum(m[2] for m in meta)),' '.join('%10.1f'%t for t in tot))
