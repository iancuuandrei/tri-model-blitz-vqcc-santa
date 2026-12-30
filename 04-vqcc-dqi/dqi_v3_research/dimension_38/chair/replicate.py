# SPDX-License-Identifier: Apache-2.0
"""Freeze real R37 seed and bounded single-worker pool states, no clock-based sampling."""
from helpers import *
import struct, collections
src=old/'relative.cpp'
assert sha(src)=='bc7b1e0ba20357f792f158d12e0ce0b7ffa7dfc435b54d86ceb8feb4f77db7c7'
s=src.read_text()
# Keep the actual R37 archive, selection and workers 0..8; never launch a thread.
s=s[:s.index('using Terms37 =')]+s[s.index('template <typename TU, typename TV, typename TW, int R_MAX>\nstatic void run_worker('):]
s=s[:s.index('    std::cout << "[START] target="')]
assert s.count('if(tid==9){bounded_worker(coord,rng,st);return;}')==1
s=s.replace('if(tid==9){bounded_worker(coord,rng,st);return;}','int gas=(tid>=7 && coord.nx==12)?15:(tid==6 && coord.is_symmetric_target)?400:32;')
s=s.replace('!coord.stop_flag.load(std::memory_order_relaxed)','--gas>=0')
s=s.replace('    int n_threads,\n    double seconds,\n','')
s+=r'''
    std::ofstream out(out_dir/(target_name+".txt"));
    auto dump=[&](TensorT& c,int type) {
        if(c.eval_table()!=coord.ref_table||!c.verify_invariants()){std::cerr<<"invalid pool\n";std::abort();}
        out<<target_name<<" "<<type<<" "<<c.fam_id<<" "<<c.R;
        for(int i=0;i<c.R;++i)out<<" "<<c.u[i]<<" "<<c.v[i]<<" "<<c.w[i];
        out<<"\n";
    };
    TensorT cur;
    for(const auto& seed:coord.original_seeds){
        seed.to_tensor(cur,coord.nx,coord.ny,coord.nz);dump(cur,0);
    }
    Rng rng(rng_seed);
    WorkerStats st;
    for(int stage=1;stage<=15;++stage){
        for(int role=0;role<9;++role)
            run_worker(role,coord,rng.next(),st);
        for(int j=0;j<240;++j){
            int tier=rng.next_u32(10)<6?0:-1;
            coord.sample_scheme(cur,rng,tier);dump(cur,stage);
        }
    }
    std::cout<<target_name<<" flips="<<st.flips<<" best="<<coord.best_rank.load()<<" bad="<<st.bad<<" pool="<<coord.total_pool_size()<<std::endl;
    return !out.good()||st.bad!=0;
}
int main(int argc,char** argv){
    if(argc!=4)return 10;
    init_global_tables();
    std::string t=argv[1];std::vector<fs::path> seeds;
    for(auto& d:fs::directory_iterator(argv[2]))
        if(d.path().filename().string().rfind(t+"_seed",0)==0&&d.path().extension()==".txt")seeds.push_back(d.path());
    std::sort(seeds.begin(),seeds.end());
    if(t=="wr12")return run_target_search<uint16_t,uint16_t,uint32_t,128>(t,seeds,argv[3],4096,39761);
    if(t=="mul12")return run_target_search<uint16_t,uint16_t,uint16_t,64>(t,seeds,argv[3],4096,39741);
    if(t=="mul24")return run_target_search<uint32_t,uint32_t,uint32_t,192>(t,seeds,argv[3],4096,39798);
    return 11;
}
'''
main=tmp/'replicate.cpp'
main.write_text(s,encoding='utf-8',newline='\n')
exe=tmp/'replicate.exe'
if not '--reuse' in sys.argv:
    obj=compile_obj(main,'replicate',('-O2','--param=ggc-min-expand=8','--param=ggc-min-heapsize=8192','-Wno-unused-function'))
    geo=compile_obj(old/'chair/geometry.cpp','geo37')
    run(*flags,obj,geo,'-o',exe,'-lpsapi')
assert sha(old/'results/universal_bank.dat')==json.loads((old/'results/lift_manifest.json').read_bytes())['sha256']
dest=tmp/'pool_2';dest.mkdir(exist_ok=True)
target=['wr12','mul12','mul24']
for t in target:print(run(exe,t,old/'seeds',dest))
text=[]
for t in target:
    text.extend((dest/(t+'.txt')).read_text().splitlines())
body=(old/'results/universal_bank.dat').read_text().splitlines()
assert int(body[0])==50
for i in range(50):text.append(f'lift 0 {i} 166 '+' '.join(body[1+166*i:1+166*(i+1)]))
def sig(line):
    t,step,f,n,*vals=line.split()
    return (t,tuple(sorted(zip(*[iter(map(int,vals))]*3))))
seen=set(map(sig,(com/'parents.txt').read_text().splitlines()))
new=[]
for line in text:
    key=sig(line)
    if key not in seen:
        new.append(line);seen.add(key)
assert new
text=new
p=com/'newparents.txt'
buf=('\n'.join(text)+'\n').encode()
if p.exists():assert p.read_bytes()==buf
else:p.write_bytes(buf)
c=collections.Counter()
uniq=collections.defaultdict(set)
for line in text:
    t,step,f,n,*vals=line.split()
    assert len(vals)==3*int(n)
    v=tuple(sorted(zip(*[iter(map(int,vals))]*3)))
    key=t+'_'+('pool'if int(step) else 'seed')+'_'+n
    c[key]+=1;uniq[key].add(v)
print('frozen',len(text),c,sha(p))
save(res/'newparents.json',dict(sha256=sha(p),count=len(text),groups=c,unique_orderless={k:len(u)for k,u in uniq.items()},src=sha(src),fixture_cpp=sha(main)))
