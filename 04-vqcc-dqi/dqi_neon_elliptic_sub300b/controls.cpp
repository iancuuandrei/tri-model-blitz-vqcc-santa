// SPDX-License-Identifier: Apache-2.0
// Local IR analysis. Hashes shortlist pairs only. Eligibility requires exact
// equality under backward substitution across every intervening gate.
#include <cstdint>
#include <vector>
#include <array>
#include <bitset>
#include <algorithm>
#include <unordered_map>
#include <cassert>
#include <tuple>
using namespace std;
using u=uint32_t;
using U=uint64_t;
struct Op{u i,a,b,t,op,depth;};
struct Pair{U a,b; bool operator==(const Pair& p) const{return a==p.a&&b==p.b;}};
struct Hash{size_t operator()(const Pair& k)const{return k.a*0xee41aff62edfbc2bULL+k.b;}};
static inline Pair pairkey(U a,U b){return {min(a,b),max(a,b)};}
struct Event{u i,j,a,b,t,d,e,f;};
using Bits=bitset<904>;
static bool certified(const vector<Op>& ops, const size_t start,const size_t stop){
    auto first=ops[start],second=ops[stop];
    array<Bits,2> x{};
    x[0].set(second.a); x[1].set(second.b);
    for(size_t h=stop;h>start;){
        auto op=ops[--h];
        auto a=op.a,b=op.b,t=op.t;
        if(!x[0][t]&&!x[1][t]&&op.op!=34&&op.op!=50)continue;
        for(auto& q:x){
            auto code=op.op&127;
            bool sw=(code==34||code==50);
            if(!(q[t]||(sw&&q[b])))continue;
            if(op.depth||(op.op&128)) return false;
            if(code==33){q.flip(a);}
            else if(code==17){q.flip(903);}
            else if(code==34){if(q[b]!=q[t]){q.flip(b);q.flip(t);}}
            else if(code==18||code==80)q.reset(t);
            else return false;
        }
    }
    return x[0].count()==1&&x[1].count()==1&&
        ((x[0][first.a]&&x[1][first.b])||(x[0][first.b]&&x[1][first.a]));
}
extern "C" __declspec(dllexport) int scan_pairs(const uint8_t* op,u n,const u* q0,const u* qq0,const u* qq1,
    const u* tri0,const u* tri1,const u* tri2,Event* events,u max_events,u maxspan,u* data){
    u p=0,r=0,h=0,depth=0,k=0;U seed=18055810417ull;
    auto fresh=[&](){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;return seed;};
    array<U,900> f{};for(auto& x:f)x=fresh();
    U neg=fresh();
    unordered_map<Pair,size_t,Hash> seen;
    vector<Op> prev;prev.reserve(1500000);
    for(u i=0;i<n;++i){
        u orig=op[i],c=orig&127;
        if(orig==129){++depth;continue;}
        if(orig==1){if(!depth)return -1; --depth;continue;}
        u a=0,b=0,t=0;
        switch(c&48){
            case 16:t=q0[p++];break;
            case 32:a=qq0[r];b=a;t=qq1[r++];break;
            case 48:a=tri0[h];b=tri1[h];t=tri2[h++];break;
            default:continue;
        }
        if(c==16||c==32||c==48)continue;
        if(t>=900||a>=900||b>=900)return -2;
        if(depth||orig&128){
            f[t]=fresh();
            if(c==34||c==50)f[b]=fresh();
            prev.clear();seen.clear();
            continue;
        }
        if(prev.size()>3100000){prev.clear();seen.clear();}
        if(c==49){
            Pair key=pairkey(f[a],f[b]);
            auto it=seen.find(key);
            Op current{i,a,b,t,c,depth};
            size_t now=prev.size();
            prev.push_back(current);
            if(it!=seen.end()){
                auto x=prev[it->second];
                ++data[0];
                if(i-x.i<=maxspan&&certified(prev,it->second,now)){
                    if(k==max_events)return -3;
                    events[k++]={x.i,i,x.a,x.b,x.t,a,b,t};
                }
            }
            seen[key]=now;
            f[t]=fresh();
            continue;
        }
        prev.push_back({i,a,b,t,c,depth});
        if(c==33)f[t]^=f[a];
        else if(c==34)swap(f[b],f[t]);
        else if(c==17)f[t]^=neg;
        else if(c==80||c==18)f[t]=0;
        else {f[t]=fresh();if(c==50)f[b]=fresh();}
    }
    data[1]=p;data[2]=r;data[3]=h;
    return depth?-4:int(k);
}

