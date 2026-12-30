# SPDX-License-Identifier: Apache-2.0
"""Drive the R37 archive serially, with feedback. Fixed work, no clock or service."""
from helpers import *
import re
def source():
    src=old/'relative.cpp'
    assert sha(src)=='bc7b1e0ba20357f792f158d12e0ce0b7ffa7dfc435b54d86ceb8feb4f77db7c7'
    s=src.read_text()
    s=s[:s.index('    std::cout << "[START] target="')]
    s=s.replace('    int n_threads,\n    double seconds,\n','')
    s=s.replace('if(tid==9){bounded_worker(coord,rng,st);return;}','if(tid==9){bounded_worker(coord,rng,st);return;}\n    int gas=(tid>=7 && coord.nx==12)?15:(tid==6 && coord.is_symmetric_target)?400:32;')
    s=s.replace('!coord.stop_flag.load(std::memory_order_relaxed)','--gas>=0')
    s=s.replace('std::ifstream f("results/universal_bank.dat");','std::ifstream f("../meta_flip_37/results/universal_bank.dat");')
    s=s.replace('#include "chair/bounded.hpp"','#include "chair/pipeline.hpp"')
    a=s.index('static int try37(')
    b=s.index('// One worker shares',a)
    # Keep one original operation for the control. Use one RNG draw per selection in either branch.
    legacy=s[a:b].replace('try37(','legacy37(')
    c=s[a:b].replace('windows37::select(v.data(),n,k,idx,rng.next()|1ULL);','''auto seed=rng.next()|1ULL;
    auto sel=(mode==2 || (mode==3 && (st.trials&3)))?r38::choose38:windows37::select;
    sel(v.data(),n,k,idx,seed);''')
    c=c[:c.index('    auto old_skips=')]+'''    ++st.trials;++st.eligible;
    r38::Trace trace;
    int r=r38::solve38(sub,k,out,trace,34);
    if(r==r38::PROVED)++st.proved;
    if(r==r38::UNKNOWN)++st.blocked;
    if(r>=0&&!r38::same(sub,k,out,r)){++st.invalid;return n;}
'''+c[c.index('    if(r<0)return n;'):]
    s=s[:a]+'''static int mode=0,nwin=0,ncycles=0;
static int admitted=0,base_add=0,restore_count=0,base_seen=0;
static std::ofstream proposals;
'''+legacy+c+s[b:]
    s=s.replace('auto lifts=read_lifts37();auto& fail=st.bad;','auto lifts=read_lifts37();auto& fail=st.bad;int gas=nwin;')
    s=s.replace('int n=try37(v,','int n=(mode?try37:legacy37)(v,')
    s=s.replace('++a.local;','++a.local; base_seen+=cur.R==coord.best_rank.load();')
    s=s.replace('coord.try_submit(cur,"coset_window");',r'''
                bool atbase=cur.R==coord.best_rank.load();
                restore_count+=atbase;
                if(coord.try_submit(cur,"coset_window")){
                    ++admitted;base_add+=atbase;
                    proposals<<coord.target_name<<" "<<n;
                    for(int i=0;i<n;++i)proposals<<' '<<v[i].m[0]<<' '<<v[i].m[1]<<' '<<v[i].m[2];
                    proposals<<"\n";
                }''')
    assert s.count('int n=(mode?try37:legacy37)')==2 and s.count('++admitted;base_add')==1
    s+=r'''
    proposals.open(out_dir/"accepted.dat");if(!proposals)return 90;
    Rng rng(rng_seed); WorkerStats st;
    for(int stage=1;stage<=ncycles;++stage){
        for(int role=0;role<10;++role)run_worker(role,coord,rng.next(),st);
        if(st.bad)break;
    }
    proposals.close();if(!proposals)return 91;
    std::cout<<"[FINAL] target="<<target_name<<" mode="<<mode<<" base="<<min_r<<" best="<<coord.best_rank.load()<<" bad="<<st.bad
    <<" pool="<<coord.total_pool_size()<<" flips="<<st.flips<<" base_seen="<<base_seen<<" restored="<<restore_count<<" accepted="<<admitted<<" accepted_base="<<base_add<<std::endl;
    return st.bad!=0;
}
int main(int argc,char** argv){
    if(argc!=7)return 10;
    init_global_tables();
    mode=std::stoi(argv[4]);ncycles=std::stoi(argv[5]);nwin=std::stoi(argv[6]);
    if(mode<0||mode>3||ncycles<1||ncycles>16||nwin<1||nwin>4096)return 11;
    std::string t=argv[1];std::vector<fs::path> seeds;
    for(auto& d:fs::directory_iterator(argv[2]))
        if(d.path().filename().string().rfind(t+"_seed",0)==0&&d.path().extension()==".txt")seeds.push_back(d.path());
    std::sort(seeds.begin(),seeds.end());
    if(t=="wr12")return run_target_search<uint16_t,uint16_t,uint32_t,128>(t,seeds,argv[3],4096,39861);
    if(t=="mul12")return run_target_search<uint16_t,uint16_t,uint16_t,64>(t,seeds,argv[3],4096,39841);
    if(t=="mul24")return run_target_search<uint32_t,uint32_t,uint32_t,192>(t,seeds,argv[3],4096,39898);
    return 12;
}
'''
    return s
if __name__=='__main__':
    exe=tmp/'pilot.exe';src=tmp/'pilot.cpp';src.write_text(source(),encoding='utf-8',newline='\n')
    assert sha(old/'results/universal_bank.dat')==json.loads((old/'results/lift_manifest.json').read_bytes())['sha256']
    h=json.loads((res/'bench_build.json').read_bytes())['files']
    for p,d in h.items():assert sha(old/'chair/bounded.cpp' if p.startswith('R37/')else root/p)==d
    if 'compile' in sys.argv:
        obj=compile_obj(src,'pilot',('-O2','--param=ggc-min-expand=8','--param=ggc-min-heapsize=8192','-Wno-unused-function'))
        geo=compile_obj(old/'chair/geometry.cpp','geo37')
        run(*flags,obj,geo,*[tmp/(t+'.o')for t in ('legacy','plane','pipeline','fast','bound','choose','deep')],'-o',exe,'-lpsapi')
        save(res/'pilot_build.json',dict(bench=h,engine=sha(src),exe=sha(exe)))
    if 'run' in sys.argv:
        info=json.loads((res/'pilot_build.json').read_bytes())
        assert info['engine']==sha(src) and info['bench']==h and info['exe']==sha(exe)
        for t in ('mul12','wr12','mul24'):
            for mode in (0,3):
                dest=res/'pilot'/f'{t}_{mode}'
                if (dest/'closed.json').exists():
                    print('existing closed',dest.name);continue
                dest.mkdir(parents=True,exist_ok=False)
                out=run(exe,t,old/'seeds',dest,mode,8,1024,capture=True,timeout=160)
                (dest/'stdout.log').write_text(out,encoding='utf-8',newline='\n')
                def data(line):
                    return {k:int(v)for k,v in re.findall(r'(\w+)=([0-9]+)(?=\s|$)',line)}
                end=data(out.splitlines()[-1])
                assert end['bad']==0
                waves=[data(l)for l in out.splitlines()if l.startswith('[BOUNDED]')]
                assert len(waves)==8 and all(x['local']+x['universal']==1024 and x['invalid']==0 for x in waves)
                for k in ('local','universal','shorter','lift_shorter','excluded','capped','skipped','trials'):end[k]=sum(x[k] for x in waves)
                assert end['accepted']==len((dest/'accepted.dat').read_text().splitlines())
                end['accepted_sha']=sha(dest/'accepted.dat')
                print(t,end,flush=True)
                save(dest/'closed.json',end)
