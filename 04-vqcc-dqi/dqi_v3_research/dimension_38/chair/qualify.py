# SPDX-License-Identifier: Apache-2.0
from helpers import *
def verify_deps():
    baseline=json.loads((res/'bench_build.json').read_bytes())['files']
    for p,d in baseline.items():assert sha(old/'chair/bounded.cpp' if p.startswith('R37/')else root/p)==d
    return baseline
def objects():
    return [tmp/(t+'.o')for t in ('legacy','plane','pipeline','fast','bound','choose','deep','rescue')]
def main():
    h=verify_deps()
    exe=tmp/'qualify.exe'
    src=[chair/x for x in ('rescue.cpp','rescue.h','four_space.inc','qualify.cpp')]
    if 'compile'in sys.argv:
        compile_obj(src[0],'rescue')
        run(*flags,*objects(),src[-1],'-o',exe)
        save(res/'rescue_build.json',dict(front=h,source={p.name:sha(p)for p in src},exe=sha(exe)))
    seal=json.loads((res/'rescue_build.json').read_bytes())
    assert seal['front']==h and seal['source']=={p.name:sha(p)for p in src} and sha(exe)==seal['exe']
    if 'test'in sys.argv:
        s=run(exe,capture=True,timeout=140)
        print(s,flush=True)
        (res/'exact_rank_check.txt').write_text(s)
    for x in sys.argv[1:]:
        if ':' not in x:continue
        name,pref,cap=x.split(':')
        print(run(exe,name,pref,cap,timeout=1200),flush=True)
if __name__=='__main__':main()
