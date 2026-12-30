import sys, glob, collections, kickmix as km
tot=collections.Counter()
for f in sorted(glob.glob(sys.argv[1]+'/angle_k_*.kmb'), key=lambda s:int(s.split('_')[-1].split('.')[0])):
    c=km.Circuit.from_file(f)
    for line in str(c).splitlines():
        op=line.split()[0] if line.strip() else ''
        if op in ('REGISTER','APPEND_TO_REGISTER'): continue
        tot[op + (' if' if ' if ' in line else '')]+=1
print(dict(tot))
print('Z_POW count:', sum(v for k,v in tot.items() if k.startswith('Z_POW')))
