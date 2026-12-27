// SPDX-License-Identifier: Apache-2.0
// Necessary conditions on the full output-weight multiset, no input-orbit assumption.
// Exhaust all Frobenius-stable polarized covers of sizes 22..24 including repeated weights.
#include <cstdint>
#include <cassert>
#include <algorithm>
#include <array>
#include <vector>
#include <iostream>
#include <bit>
using namespace std;
using U=uint32_t;
using V=vector<U>;
static U mul(U a,U b){
    U r=0;
    while(b){
        if(b&1)r^=a;b>>=1;a<<=1;
        if(a&4096)a^=0x1053;
    }
    return r;
}
static U power(U a,int k){U x=1;while(k){if(k&1)x=mul(x,a);a=mul(a,a);k>>=1;}return x;}
static U tr(U x){
    U r=0;
    for(int i=0;i<12;i++){r^=x;x=mul(x,x);}
    assert(r<2);return r;
}
static U inv[4096];
struct Orbit {
    V a;
    array<U,4096> bits;
    explicit Orbit(U f) {
        U b=f;
        do{a.push_back(b);b=mul(b,b);}while(b!=f);
        U forms[12]{};
        for(int i=0;i<12;i++)for(unsigned j=0;j<a.size();j++)forms[i]|=tr(mul(1<<i,a[j]))<<j;
        bits[0]=0;
        for(int u=1;u<4096;u++)bits[u]=bits[u&(u-1)]^forms[countr_zero((U)u)];
    }
};
static vector<Orbit> os;static V chosen,rep;
static bool twist=false;
static U logs[4096],exps[8192],sqs[12][4096];
struct Info{int cases=0,dist=0,diag=0,dimension=0,norm12=0,norm12sat=0,two12=0,two12sat=0,loose=0;};
// A necessary test for the *additional* symmetry of simultaneously
// squaring both input factors of a term when its output is squared.
static bool self_possible(const array<V,12>& sets){
    if(sets[0].empty())return true;
    array<V,12> short_sets;
    for(int i=0;i<12;i++){
        U z[12]{};
        for(auto elem:sets[i]){
            U a=elem|(i?0:4096);
            while(a&4095){
                int j=countr_zero(a);
                if(!z[j]){z[j]=a;short_sets[i].push_back(logs[elem]);a=0;break;}
                a^=z[j];
            }
            if(a)return false;
        }
    }
    bool ok[4096]{};
    for(U alpha=1;alpha<=4095;alpha++){
        U z[12]{};int dim=0;
        for(int i=0;i<12;++i){
            // With swapped arguments at odd shifts, U_0 is paired with
            // its own conjugate in V_i. Test every resulting trace equation.
            if(twist && (i&1)){
                U q=logs[alpha]+sqs[i][alpha];
                for(U b:short_sets[i])if(exps[(q+b)%4095]&2048)goto impossible;
                continue;
            }
            for(U b:short_sets[i]){
                U a=exps[sqs[i][alpha]+b]|(i?0:4096);
                while(a&4095){
                    int j=countr_zero(a);
                    if(!z[j]){z[j]=a;dim++;a=0;break;}
                    a^=z[j];
                }
                if(a||dim==12)goto impossible;
            }
        }
        ok[alpha]=true;
        impossible: ;
    }
    for(U a=1;a<4096;a++)if(ok[a])for(U b=a+1;b<4096;b++)if(ok[b]&&ok[a^b])return true;
    return false;
}
static Info stats[25];
static int normal_orders=0,trials24=0;
static uint64_t checked4=0,passed4=0,matched4=0;
// In the GF4-linear submodel B(x)=a Tr_{K/4}(b x). A slice supported
// at one coordinate of the first orbit then fixes A entry by entry.
static void gf4_trial(unsigned ix,unsigned iy){
    U mu=0;
    for(U t=1;t<=4095;t++)if(os[ix].bits[t]==1){mu=t;break;}
    if(!mu)return;
    normal_orders++;
    U h=os[iy].bits[mu];
    if(twist){
        cout<<"survivor "<<os[ix].a.front()<<" "<<os[iy].a.front()<<" "<<mu<<" "<<h<<"\n";
        return;
    }
    U image[8192]{};
    for(U t=0;t<4095;++t){
        U z=0;
        for(unsigned j=h;j;j&=j-1)z^=exps[sqs[countr_zero(j)][exps[t]]];
        image[t]=image[t+4095]=z;
    }
    // a and b are nonzero. The 3 choices of F4 scaling yield the same B.
    // No zero B or A is allowed (an entire missing orbit would leave <=12 terms).
    for(U d=0;d<1365;++d){
        U r[6]={};
        for(int j=1;j<=5;j++)r[j]=(((1u<<(2*j))-1)*d)%4095;
        checked4+=4095;
        for(U t=0;t<4095;++t){
            U a0=mu^image[t],a1=image[t+r[1]];
            if(!a0||!a1)continue;
            U diff=(logs[a1]+4095-logs[a0])%4095;
            if(diff%3)continue;
            U v=logs[a1];int k=2;
            for(;k<=5;k++){
                diff=(4*diff)%4095;v=(v+diff)%4095;
                if(image[t+r[k]]!=exps[v])break;
            }
            if(k==6){
                passed4++;
                cout<<"GF4 candidate "<<os[ix].a[0]<<" "<<os[iy].a[0]<<" mu "<<mu<<" h "<<h<<" B "<<exps[(t+4095-d)%4095]<<" "<<exps[d]<<" A0 "<<a0<<" A1 "<<a1<<endl;
            }
        }
    }
}
static void attempt(int n){
    Info& r=stats[n];r.cases++;
    // Binary Hamming weight is constant along each Frobenius orbit of mu.
    for(auto u:rep){
        unsigned wt=0;
        for(auto j:chosen)wt+=popcount(os[j].bits[u]);
        if(wt<6)return;
    }
    r.dist++;
    // For each component touched by a six-word, there must exist a linear
    // functional taking value 1 on every reciprocal mu^-1 of those words.
    // The affine dimension must also be <=10: the two independent row forms
    // paired with one nonzero column define independent affine equations.
    U basis[24][12]{};U dims[24]{};
    for(U u=1;u<4096;u++){
        U z=0;
        for(auto j:chosen)z=(z<<os[j].a.size())|os[j].bits[u];
        if(popcount(z)!=6)continue;
        for(;z;z&=z-1){
            auto i=countr_zero(z);U v=4096|inv[u];
            while(v&4095){
                int j=countr_zero(v);
                if(!basis[i][j]){basis[i][j]=v;dims[i]++;v=0;break;}
                v^=basis[i][j];
            }
            if(v)return;
        }
    }
    r.diag++;
    if(*max_element(dims,dims+n)>11)return;
    r.dimension++;
    bool two=chosen.size()==2;
    r.two12+=two;r.norm12++;
    bool empty=true;
    for(unsigned ord=0;ord<(two?2:1);ord++){
        array<V,12> sets;
        for(U u=1;u<4096;u++){
            U a=os[chosen[ord]].bits[u];
            if(!(a&1))continue;
            unsigned wt=0;for(auto j:chosen)wt+=popcount(os[j].bits[u]);
            if(wt!=6)continue;
            empty=false;
            for(;a;a&=a-1)sets[countr_zero(a)].push_back(inv[u]);
        }
        if(!self_possible(sets))return;
    }
    r.two12sat+=two;r.norm12sat++;r.loose+=empty;
    if(two){
        trials24++;
        auto start=normal_orders;
        gf4_trial(chosen[0],chosen[1]);
        if(start==normal_orders)gf4_trial(chosen[1],chosen[0]);
        if(twist && start==normal_orders)cout<<"singular "<<os[chosen[0]].a.front()<<" "<<os[chosen[1]].a.front()<<"\n";
    }
}
static void fillrest(unsigned first,int remain,int target){
    if(remain==0){attempt(target);return;}
    for(unsigned i=first;i<os.size() && os[i].a.size()<=(unsigned)remain;i++){
        if(os[i].a.size()==12&&i<chosen[0])continue;
        chosen.push_back(i);fillrest(i,remain-int(os[i].a.size()),target);chosen.pop_back();
    }
}
int main(int argc,char** argv){
    twist=argc==2;
    bool used[4096]{};
    for(int i=1;i<4096;i++){
        inv[i]=power(i,4094);assert(mul(i,inv[i])==1 && tr(i)==(U(i)>>11));
        if(used[i])continue;
        os.emplace_back(i);rep.push_back(i);
        for(auto j:os.back().a)used[j]=true;
    }
    sort(os.begin(),os.end(),[](auto& a,auto& b){return a.a.size()!=b.a.size()?a.a.size()<b.a.size():a.a.front()<b.a.front();});
    assert(os.size()==351);
    for(U j=0,x=1;j<4095;j++,x=mul(x,2)){
        exps[j]=exps[j+4095]=x;logs[x]=j;
        for(int i=0;i<12;++i)sqs[i][x]=(j<<i)%4095;
    }
    for(U i=1;i<4096;i++)assert(exps[logs[i]]==i);
    for(int n=22;n<=24;n++){
        // Elements from proper subfields all belong to GF64+GF16, dimension 8.
        for(unsigned j=0;j<os.size();j++)if(os[j].a.size()==12){
            chosen={j};fillrest(0,n-12,n);
        }
        auto& z=stats[n];
        cout<<"rank "<<n<<" cases "<<z.cases<<" distance_ok "<<z.dist<<" reciprocal_consistent "<<z.diag<<" dimension_ok "<<z.dimension<<endl;
        cout<<"additional simultaneous-orbit necessary test "<<z.norm12sat<<" of "<<z.norm12<<"; two regular orbits "<<z.two12sat<<" of "<<z.two12<<"; no active minimum words "<<z.loose<<endl;
        if(twist)cout<<"swapped normal orbit pairs "<<normal_orders<<" of "<<trials24<<endl;
        else cout<<"GF4 tested normal orbit pairs "<<normal_orders<<" of "<<trials24<<" maps "<<checked4<<" matches "<<passed4<<endl;
    }
}
