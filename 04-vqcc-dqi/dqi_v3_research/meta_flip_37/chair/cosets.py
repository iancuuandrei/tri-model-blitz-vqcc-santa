# SPDX-License-Identifier: Apache-2.0
import augb
def edit(s):
    s=augb.edit(s)
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub('#include <algorithm>','#include "chair/bounded.hpp"\n#include <algorithm>')
    sub('static void run_worker(', 'static void run_worker(')
    i=s.index('static void run_worker(')
    i=s.rfind('template <',0,i)
    s=s[:i]+HELPERS+s[i:]
    sub('    const int role=(tid==8 && coord.nx==12)?7:tid%8;',r'''    if(tid==9){bounded_worker(coord,rng,st);return;}
    const int role=(tid==8 && coord.nx==12)?7:tid%8;''')
    sub('    std::cout << "[SELF-TEST v2] ALL',r'''    if(windows37::test())return 17;
    auto lifts=read_lifts37();
    if(lifts.size()!=50)return 18;
    std::cout<<"[LIFT_TEST] "<<lifts.size()<<"x576 seed table matches\n";
    std::cout << "[SELF-TEST v2] ALL''')
    return s
HELPERS=r'''
using Terms37 = std::array<windows37::Term,192>;
using Table37 = std::array<uint64_t,576>;
static Table37 eval37(const Terms37& v,int n){
    Table37 s{};
    for(int r=0;r<n;++r){
        for(uint64_t u=v[r].m[0];u;u&=u-1)
            for(uint64_t y=v[r].m[1];y;y&=y-1)
                s[24*std::countr_zero(u)+std::countr_zero(y)]^=v[r].m[2];
    }
    return s;
}
static std::vector<Terms37> read_lifts37(){
    std::ifstream f("results/universal_bank.dat");
    int n=0;if(!(f>>n)||n!=50)return {};
    std::vector<Terms37> sets(n);
    Table37 ref{};
    for(int i=0;i<n;++i){
        for(int j=0;j<166;++j){
            auto& e=sets[i][j].m;
            if(!(f>>e[0]>>e[1]>>e[2]))return {};
            if(!e[0]||!e[1]||!e[2]||(e[0]>>24)||(e[1]>>24)||(e[2]>>60))return {};
        }
        auto t=eval37(sets[i],166);
        if(i==0)ref=t;
        if(t!=ref)return {};
    }
    return sets;
}
static int try37(Terms37& v,int n,Rng& rng,windows37::Stats& st){
    int idx[16]={};
    int k=10+(int)rng.next_u32(5);
    if(k>n)return n;
    ++st.width[k-10];
    windows37::select(v.data(),n,k,idx,rng.next()|1ULL);
    windows37::Term sub[16],out[16];bool picked[192]={};
    for(int i=0;i<k;++i){
        if(idx[i]<0||idx[i]>=n||picked[idx[i]]){++st.invalid;return n;}
        picked[idx[i]]=true;sub[i]=v[idx[i]];
    }
    int r=windows37::reduce(sub,k,out,st,30000);
    if(r<0)return n;
    if(r>=k){++st.invalid;return n;}
    Terms37 next{};
    int p=0;for(int j=0;j<n;++j)if(!picked[j])next[p++]=v[j];
    for(int j=0;j<r;++j)next[p++]=out[j];
    if(eval37(next,p)!=eval37(v,n)){++st.invalid;return n;}
    v=next;return p;
}
// One worker shares the existing ten-worker budget. Do not mix 60-bit lifts into standard archives.
template<typename TU,typename TV,typename TW,int R_MAX>
static void bounded_worker(SearchCoordinator<TU,TV,TW,R_MAX>& coord,Rng& rng,WorkerStats& st){
    auto lifts=read_lifts37();auto& fail=st.bad;
    if(lifts.empty()){++fail;return;}
    const auto ref=eval37(lifts[0],166);
    windows37::Stats a;
    TensorGF2<TU,TV,TW,R_MAX> cur;
    auto emit=[&](){
        std::cout<<"[BOUNDED] trials="<<a.trials<<" local="<<a.local<<" universal="<<a.universal
                 <<" eligible="<<a.eligible<<" nodes="<<a.nodes<<" solved="<<a.solved[0]<<","<<a.solved[1]<<","<<a.solved[2]
                 <<" shorter="<<a.changes<<" lift_shorter="<<a.unisolves<<" excluded="<<a.proved
                 <<" capped="<<a.blocked<<" skipped="<<a.skipped<<" k="<<a.width[0]<<","<<a.width[1]<<","<<a.width[2]<<","<<a.width[3]<<","<<a.width[4]
                 <<" invalid="<<a.invalid<<std::endl;
    };
    auto next=std::chrono::steady_clock::now()+std::chrono::seconds(30);
    while(!coord.stop_flag.load(std::memory_order_relaxed)){
        if(std::chrono::steady_clock::now()>=next){
            emit();next=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        }
        // Try the same quotient selector on a physically transportable 60-bit lift.
        if(rng.next_u32(5)==0){
            ++a.universal;
            auto v=lifts[rng.next_u32((uint32_t)lifts.size())];
            int n=try37(v,166,rng,a);
            if(n<166){
                if(eval37(v,n)!=ref){++a.invalid;break;}
                ++a.unisolves;
                auto dest=coord.out_dir/("lift_R"+std::to_string(n)+".txt");
                if(!fs::exists(dest)){
                    auto tmp=dest;tmp+=".tmp";
                    std::ofstream f(tmp);
                    for(int i=0;i<n;++i)f<<v[i].m[0]<<' '<<v[i].m[1]<<' '<<v[i].m[2]<<'\n';
                    f.close();if(!f){++a.invalid;break;}
                    fs::rename(tmp,dest);
                    std::cout<<"[LIFT] R="<<n<<std::endl;
                }
            }
        }else{
            int tier=rng.next_u32(10)<6?0:-1;
            coord.sample_scheme(cur,rng,tier);
            Terms37 v{};
            for(int j=0;j<cur.R;++j)v[j]={{cur.u[j],cur.v[j],cur.w[j]}};
            ++a.local;
            int n=try37(v,cur.R,rng,a);
            if(n<cur.R){
                for(int j=0;j<n;++j){cur.u[j]=(TU)v[j].m[0];cur.v[j]=(TV)v[j].m[1];cur.w[j]=(TW)v[j].m[2];}
                cur.R=n;cur.touch_count=cur.touch_head=0;
                cur.detect_initial_blocks();cur.rebuild_eq();
                if(cur.eval_table()!=coord.ref_table||!cur.verify_invariants()){++a.invalid;break;}
                ++a.changes;
                coord.try_submit(cur,"coset_window");
            }
        }
        if(a.invalid)break;
    }
    emit();fail+=a.invalid;
}
'''
