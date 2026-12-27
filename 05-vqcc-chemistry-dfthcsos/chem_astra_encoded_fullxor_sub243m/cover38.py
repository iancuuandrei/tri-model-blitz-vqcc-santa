# SPDX-License-Identifier: Apache-2.0
"""Make planner output its pre-scheduling 3|8 factors, directly from angle words."""
from build import *
import json
def prepare():
    GENERATED.mkdir(exist_ok=True)
    for f in ['gf2.h']:
        shutil.copyfile(H/f,GENERATED/f)
    plan=(H/'plan.h').read_text().split('inline void emit_forms(')[0]
    plan=plan.replace('#include "kit/circ.h"','').replace('#include "kit/gen.h"','')
    plan+='\n} // namespace vq\n#endif\n'
    mod='// Modified to isolate classical plane synthesis without a circuit runtime.\n'
    (GENERATED/'plan.h').write_text(mod+plan)
    eng=(H/'engine38.h').read_text()
    eng=eng[:eng.index('    compile(pieces, Acol, Bcol);')]+r"""
    printf("%zu %zu",counts.dim_R,counts.waste);
    for(size_t i=0;i<pieces.size();i++){
        const auto &p=pieces[i];
        printf(" %u %u %016llx%016llx%016llx %016llx%016llx%016llx %llu",p.y1<<1,p.y2<<1,
        (unsigned long long)Acol[i].w[2],(unsigned long long)Acol[i].w[1],(unsigned long long)Acol[i].w[0],
        (unsigned long long)Bcol[i].w[2],(unsigned long long)Bcol[i].w[1],(unsigned long long)Bcol[i].w[0],
        (unsigned long long)p.c);
    }
    puts("");fflush(stdout);
}
}
#endif
"""
    (GENERATED/'engine38.h').write_text(mod+eng)
    subprocess.run(['g++','-std=c++20','-O3','-march=native','-Ibuild','-I'+str(SRC),'-I'+str(H),'plane.cc','-o','build/plane'],check=True)

def gen(k,tbl,count,start=0):
    t=tbl[:,5*k:5*k+5]^(tbl[:,5*k-5:k*5] if k else 0)
    inp=np.ascontiguousarray(t,np.uint8).tobytes()
    p=subprocess.Popen(['build/plane',str(count),str(start)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    p.stdin.write(inp);p.stdin.close()
    for i,line in enumerate(p.stdout):
        v=line.decode().split()
        terms=[(int(y),int(z),int(a,16),int(b,16),int(s)) for y,z,a,b,s in zip(*[v[u::5] for u in range(2,7)])]
        if k==0:terms=[(170,0, sum(1<<j for j in range(1,153,2)),0,0),(204,0,sum(1<<j for j in range(1,153,2)),0,0)]+terms
        yield i+start, int(v[1]), terms
    assert p.wait()==0

if __name__=='__main__':
    if sys.argv[1]=='build': prepare()
    else:
        folder=Path(sys.argv[1]);folder.mkdir(exist_ok=True)
        words=np.load(sys.argv[2])['angle_words']
        for k in map(int,sys.argv[4:]):
            with (folder/f'{k}.jsonl').open('w') as f:
                for seed,w,terms in gen(k,words,int(sys.argv[3])):
                    print(k,seed,w,len(terms),flush=True)
                    print(json.dumps([seed,w,terms]),file=f,flush=True)
