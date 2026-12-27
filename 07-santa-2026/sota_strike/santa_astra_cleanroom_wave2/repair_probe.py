from batch import *
def try_repair(label,pr,inputs,extra_seconds):
    sources=[Path(f) for f in inputs]
    # The raw snapshots are internal GC outputs, never valid submissions.
    meta={str(f):sha(f) for f in sources}
    ids=set()
    for f in sources:
        for line in f.read_text().splitlines():
            if line.startswith('V '):
                s=line.split()
                if len(s)>4 and int(s[2])<len(pr[s[1]]):ids.add(s[1])
    ids=[i for i in top if i in ids]
    if not ids:return None
    j=make_wave(label,ids,pr,extra_seconds,970424,.50,'reheat',.085,exe='repair_wave',extra=' '.join(meta))
    j['raw_inputs']=meta
    Path(label+'.plan.json').write_text(json.dumps(j,indent=2)+'\n')
    rc=spawn(j).wait()
    if rc!=0:raise RuntimeError(rc)
    check(j)
    print(label,'finished',len(ids),flush=True)
    return Path(label+'.raw')
if __name__=='__main__':
    subprocess.run(WSL+['bash build_repair.sh'],check=True)
    pr=programs(Path('checkpoints')/sys.argv[1]/'best.csv')
    files=[f for f in Path().glob('horizon*.raw') if f.with_suffix('.done').exists()]
    try_repair('rescuepilot',pr,['deep0.raw','deep1.raw','pioneer.raw','warm.raw']+sorted(files),.61)
