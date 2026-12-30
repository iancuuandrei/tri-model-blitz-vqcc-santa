// SPDX-License-Identifier: Apache-2.0
#include "../common/dataset.hpp"
#include <chrono>
#include <cstring>
#include <map>
#include <set>
using namespace r38;
using Key = std::array<int,14>;
using Id = std::array<U,3>;
using Selector = void (*)(const Term*,int,int,int*,U);

static void contract() {
    U state=173829;
    auto rnd=[&](){return state=mix(state);};
    int checked=0;
    for(int n=10;n<=192;++n)for(int mode=0;mode<5;++mode){
        Term t[192]{},copy[192]{};
        for(int i=0;i<n;++i)for(int q=0;q<3;++q){
            U m=(1ULL<<(q==2?60:24))-1;
            t[i].m[q]=(mode==0?rnd()&m:mode==1?1:mode==2?rnd()%7:
                       mode==3?1ULL<<(rnd()%(q==2?60:24)):m^(i+1));
        }
        std::memcpy(copy,t,sizeof(t));
        U seed=mode==0?0:mode==1?~0ULL:rnd();
        int last[16]{};
        for(int k=10;k<=14&&k<=n;++k){
            int x[16]{},y[16]{};
            x[0]=x[k+1]=-2;
            choose38(t,n,k,x+1,seed);
            choose38(t,n,k,y,seed);
            assert(x[0]==-2&&x[k+1]==-2&&!std::memcmp(copy,t,sizeof(t)));
            bool seen[192]{};
            for(int j=0;j<k;++j){
                assert(x[j+1]==y[j]&&y[j]>=0&&y[j]<n&&!seen[y[j]]);
                seen[y[j]]=true;
                if(k>10&&j<k-1)assert(last[j]==y[j]);
                last[j]=y[j];
            }
            ++checked;
        }
    }
    std::cout<<"contract "<<checked<<"\n";
}

// Independent check via directed flips followed by a direct merge.
// Every counted replacement is compared with the original binary map.
struct Witness {
    Term out[14]{};
    int n = 0;
    unsigned support = 0;
};
static bool witness(const Term* old,const Term* t,int k,int flips,
                    unsigned touched,Witness& result){
    if(!flips){
        for(int i=1;i<k;++i)for(int j=0;j<i;++j){
            int other=-1;
            for(int q=0;q<3;++q)if(t[i].m[q]!=t[j].m[q]){
                if(other!=-1){other=3;break;}
                other=q;
            }
            if(other==3)continue;
            int n=0;
            for(int p=0;p<k;++p)if(p!=i&&p!=j)result.out[n++]=t[p];
            if(other>=0){
                result.out[n]=t[i];result.out[n++].m[other]^=t[j].m[other];
            }
            result.n=n;
            result.support=touched|(1u<<i)|(1u<<j);
            assert(n<k&&same(old,k,result.out,n));
            return true;
        }
        return false;
    }
    for(int i=0;i<k;++i)for(int j=0;j<k;++j)if(i!=j)
        for(int q=0;q<3;++q)if(t[i].m[q]==t[j].m[q]){
            Term v[14]{};
            std::copy_n(t,k,v);
            v[i].m[(q+1)%3]^=v[j].m[(q+1)%3];
            v[j].m[(q+2)%3]^=v[i].m[(q+2)%3];
            if(witness(old,v,k,flips-1,touched|(1u<<i)|(1u<<j),result))return true;
        }
    return false;
}

// A term isolated on two axes peels off without helping a shortening. Check
// whether ALL terms survive, and whether their factor circuits connect them.
static bool connected(const Term* t,int k){
    unsigned touched[3]{},part[14]{};
    for(int j=0;j<k;++j)part[j]=1u<<j;
    for(int q=0;q<3;++q){
        U b[64]{};
        unsigned support[64]{};
        for(int i=0;i<k;++i){
            U v=t[i].m[q];unsigned m=1u<<i;
            while(v){
                int j=std::countr_zero(v);
                if(!b[j]){b[j]=v;support[j]=m;break;}
                v^=b[j];m^=support[j];
            }
            if(v)continue;
            touched[q]|=m;
            unsigned u=0;
            for(unsigned a=m;a;a&=a-1)u|=part[std::countr_zero(a)];
            for(unsigned a=u;a;a&=a-1)part[std::countr_zero(a)]=u;
        }
    }
    return part[0]==(1u<<k)-1 &&
        ((touched[0]&touched[1])|((touched[0]|touched[1])&touched[2]))==part[0];
}

struct Counts {
    int total=0,eligible=0,prefix=0,full_rank=0,near=0,pair=0,triple=0,quick=0;
    int lift_cross=0,seed_hit=0,record=0,hidden=0,hit_ten=0;
    std::set<Key> distinct,distinct_eligible,distinct_hits,distinct_other;
    std::set<int> parents;
    std::set<Key> cores,joined;
    std::set<std::vector<int>> reduced;
    void print(const std::string& tag)const{
        std::cout<<tag<<' '<<total<<' '<<distinct.size()<<' '<<eligible<<' '
                 <<distinct_eligible.size()<<' '<<prefix<<' '<<full_rank<<' '<<near<<' '
                 <<pair<<' '<<triple<<' '<<hidden<<' '<<distinct_hits.size()<<' '<<parents.size()<<' '
                 <<quick<<' '<<hit_ten<<' '<<cores.size()<<' '<<reduced.size()<<' '<<joined.size()<<' '<<distinct_other.size()<<' '<<lift_cross<<' '<<seed_hit<<' '<<record<<'\n';
    }
};

static void evaluate(const std::vector<Parent>& ps,const std::vector<Case>& cases,
                     const std::vector<std::vector<int>>& ids,const std::vector<int>& parents,
                     std::map<Id,int> labels,const char* label,Selector fn) {
    std::map<std::string,Counts> summary;
    std::vector<std::array<int,14>> all(cases.size());
    auto start=std::chrono::steady_clock::now();
    for(size_t i=0;i<cases.size();++i){
        auto c=cases[i];const Parent& p=ps[c.pid];
        fn(p.terms.data(),p.n,c.k,all[i].data(),c.seed);
    }
    double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    std::cout<<label<<" us_per_pick "<<us/cases.size()<<'\n';
    for(size_t i=0;i<cases.size();++i){
        auto c=cases[i];const Parent& p=ps[c.pid];
        Term t[14]{};
        bool seen[192]{};
        Key key{};
        unsigned parts=0;
        for(int j=0;j<c.k;++j){
            int a=all[i][j];assert(a>=0&&a<p.n&&!seen[a]);seen[a]=true;
            t[j]=p.terms[a];key[j]=ids[c.pid][a];
            if(p.id=="lift")parts|=1u<<((t[j].m[0]>>12?2:0)+(t[j].m[0]&4095?1:0));
        }
        std::sort(key.begin(),key.end());
        Profile prof(t,c.k);
        Witness w;
        int hit=0;
        for(int f=0;f<=2;++f)if(witness(t,t,c.k,f,0,w)){hit=f+2;break;}
        bool hit_ten=false;
        if(hit){
            Witness short_prefix;
            for(int f=0;f<=2&&!hit_ten;++f)hit_ten=witness(t,t,10,f,0,short_prefix);
        }
        Key core{};
        std::vector<int> reduced;
        if(hit){
            Term next[192]{};
            int n=0;
            for(int j=0;j<c.k;++j)if((w.support>>j)&1)core[j]=ids[c.pid][all[i][j]];
            std::sort(core.begin(),core.end());
            for(int j=0;j<p.n;++j)if(!seen[j])next[n++]=p.terms[j];
            for(int j=0;j<w.n;++j)next[n++]=w.out[j];
            assert(n<p.n&&same(p.terms.data(),p.n,next,n));
            for(int j=0;j<n;++j){
                Id term{next[j].m[0],next[j].m[1],next[j].m[2]};
                reduced.push_back(labels.emplace(term,int(labels.size()+1)).first->second);
            }
            std::sort(reduced.begin(),reduced.end());
        }
        bool joined=!hit&&prof.dmax<c.k&&connected(t,c.k);
        bool elig=prof.ab<=13;
        bool prefix=elig;
        for(int j=c.k-1;j>=10&&!prefix;--j)prefix=Profile(t,j).ab<=13;
        bool near=prof.dmax<c.k&&prof.dmax>=c.k-2;
        if(hit)assert(prof.dmax<c.k);
        std::string group=p.id+(p.step?"_pool":"_seed");
        for(Counts* s:{&summary["all"],&summary[group]}){
            ++s->total;
            s->distinct.insert(key);
            s->eligible+=elig;
            if(elig)s->distinct_eligible.insert(key);
            s->prefix+=prefix;
            s->near+=near;
            s->full_rank+=prof.dmax==c.k;
            s->pair+=hit==2;s->triple+=hit==3;s->hidden+=hit==4;
            if(joined)s->joined.insert(key);
            if(hit){
                s->distinct_hits.insert(key);s->parents.insert(parents[c.pid]);s->quick+=near;s->hit_ten+=hit_ten;
                s->seed_hit+=p.step==0;
                s->record+=int(reduced.size())<p.base;
                s->cores.insert(core);s->reduced.insert(reduced);
            }else if(prof.dmax<c.k&&elig)s->distinct_other.insert(key);
            s->lift_cross+=p.id=="lift" && std::popcount(parts)>1;
        }
    }
    std::cout<<"group total distinct eligible distinct_eligible prefix full_rank near merge flip_merge double_flip_merge distinct_hits parents_hit near_hit hit_at_ten distinct_support distinct_shortened_parents other_connected_unique other_eligible_unique lift_cross seed_hit sub_base\n";
    for(auto& e:summary)e.second.print(e.first);
}

static void planted(){
    // Two terms embedded among independent high-bit fillers. Expand
    // them to three, permute the axes and scatter the terms over 192 slots.
    int count=0;
    for(int q=0;q<3;++q)for(int mode=0;mode<2;++mode){
        Term t[192]{};
        int r=(q+1)%3, s=(q+2)%3;
        for(int p=0;p<3;++p){
            int d=p==2?60:24;
            for(int i=0;i<192;++i)t[i].m[p]=(1ULL<<(d-1))^U(1+i);
        }
        t[4].m[q]=t[191].m[q]=1;
        t[4].m[r]=t[137].m[r]=2;
        t[4].m[s]=4;t[191].m[s]=8;t[137].m[s]=12;
        if(mode)t[191].m[r]=2;
        for(int k=10;k<=14;++k)for(U seed=0;seed<8;++seed){
            int idx[14]{};
            choose38(t,192,k,idx,seed);
            Term w[14]{};
            for(int j=0;j<k;++j)w[j]=t[idx[j]];
            Witness result;
            assert(witness(w,w,mode?2:3,mode?0:1,0,result));
            ++count;
        }
    }
    std::cout<<"planted "<<count<<"\n";
}

int main(){
    contract();planted();
    const auto ps=read_parents("../common/parents.txt");
    std::vector<std::vector<int>> ids;
    std::vector<int> parents;
    std::map<Id,int> labels;
    std::map<std::vector<int>,int> larger;
    std::map<std::string,int> truth;
    for(int i=0;i<int(ps.size());++i){
        const auto& p=ps[i];
        auto& ref=ps[truth.emplace(p.id,i).first->second];
        assert(same(p.terms.data(),p.n,ref.terms.data(),ref.n));
        std::vector<int> v;
        for(auto& a:p.terms){
            Id k{a.m[0],a.m[1],a.m[2]};
            v.push_back(labels.emplace(k,int(labels.size()+1)).first->second);
        }
        ids.push_back(v);
        std::sort(v.begin(),v.end());
        parents.push_back(larger.emplace(v,i).first->second);
    }
    auto cases=panel(ps,38217);
    std::cout<<"parents "<<ps.size()<<" distinct "<<larger.size()<<" cases "<<cases.size()<<"\n";
    evaluate(ps,cases,ids,parents,labels,"R37",windows37::select);
    evaluate(ps,cases,ids,parents,labels,"R38",choose38);
}
