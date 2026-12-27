// SPDX-License-Identifier: Apache-2.0
// Conservative, bounded symbolic execution of a freshly emitted KMB. On epoch
// change only exact zero survives, all other qubits become independent atoms.
// A hash is never a proof of equality. Compare the entire GF(2) forms.
#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include <unordered_map>
#include <utility>
#include <cstdio>
#include <stdexcept>
using namespace std;
struct Vec {
    array<uint64_t,96> data{};
    Vec& operator^=(const Vec &b) { for(int i=0;i<96;i++) data[i]^=b.data[i]; return *this; }
    bool operator==(const Vec &b) const {return data==b.data;}
    bool operator<(const Vec &b) const {return data<b.data;}
};
struct Key {Vec a,b; bool operator==(const Key &y) const {return a==y.a&&b==y.b;}};
struct Hash { size_t operator()(const Key& k)const {
    uint64_t x=3;
    for(int j=0;j<96;j++)x=(x^k.a.data[j])*0x9e3779b97f4a7c15ULL+k.b.data[j];
    return x;
}};
struct Row{int op,a,b,t;};
struct Elem{int atom=0;vector<Row> occ;};
struct Block{int start;unordered_map<int,Vec> initial;};
Vec Z;
Vec atom(int i) {
    if(i>6143) throw out_of_range("symbolic epoch overflow");
    Vec v;v.data[i/64]=1ULL<<(i%64);return v;
}
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT int analyse(const char *file,int n,int nq,const unsigned char *ops,
  const uint32_t *a3,const uint32_t *b3,const uint32_t *c3,const uint32_t *a2,const uint32_t *b2,const uint32_t *aq,
  const int *regs,int threshold){
    FILE *f=fopen(file,"w");if(!f)return -1;
    vector<Vec> q(nq);
    vector<int> last(nq,-1),use(nq,-1);
    vector<Block> stack;
    int next=1,id=0,epochs=0;
    for(int i=0;i<nq;i++)if(regs[i])q[i]=atom(next++);
    unordered_map<Key,Elem,Hash> terms;
    auto flush=[&](){
        for(auto &kv:terms)if(kv.second.occ.size()>1){
            auto& o=kv.second.occ;
            id++; for(auto r:o)fprintf(f,"p %d %d %d %d %d\n",id,r.op,r.a,r.b,r.t);
        }
        next=1;terms.clear();epochs++;
        for(auto &v:q)if(!(v==Z))v=atom(next++);
    };
    int j=0,k=0,l=0;
    for(int i=0;i<n;i++){
        int op=ops[i],base=op&127, ar=(base>>4)&3;
        if(op==1){
            if(stack.empty())return -2;
            auto blk=move(stack.back());stack.pop_back();
            for(auto& par:blk.initial){
                int w=par.first;
                if(!stack.empty())stack.back().initial.emplace(w,par.second);
                if(stack.empty())q[w]=atom(next++);
                last[w]=i;
            }
            continue;
        }
        if(stack.empty() && next>threshold)flush();
        if(op==129){stack.push_back({i,{}});continue;}
        if(!ar)continue;
        int a=0,b=0,c=0;
        if(ar==1)a=aq[l++];
        if(ar==2){a=a2[k];b=b2[k++];}
        if(ar==3){a=a3[j];b=b3[j];c=c3[j++];}
        auto touch=[&](int w,bool hard){
            if(!regs[w] && q[w]==Z && last[w]+1<i){
                int end=stack.empty()? i : stack.front().start;
                if(end>last[w]+1)fprintf(f,"w %d %d %d %d\n",w,last[w],end,end-1);
            }
            last[w]=i;
            if(hard)use[w]=i;
        };
        touch(a,base!=17);if(ar>=2)touch(b,base!=33);if(ar>=3)touch(c,base!=49);
        if(base==16||base==32||base==48)continue;
        auto write=[&](int w){if(!stack.empty())stack.back().initial.emplace(w,q[w]);};
        int t=ar==3?c:(ar==2?b:a);
        write(t);if(base==34)write(a);if(base==50)write(b);
        // A classically conditioned region can contain an arbitrarily large
        // number of internal writes. Forget written wires once on its exit.
        if(!stack.empty())continue;
        if(op&128){
            q[t]=atom(next++);
            if(base==34)q[a]=atom(next++);
            if(base==50)q[b]=atom(next++);
            continue;
        }
        if(base==17) q[a]^=atom(0);
        else if(base==18||base==80)q[a]=Z;
        else if(base==33)q[b]^=q[a];
        else if(base==34)swap(q[a],q[b]);
        else if(base==49||base==50){
            Key key{q[a],q[b]};
            if(base==50)key.b^=q[c];
            if(key.b<key.a)swap(key.a,key.b);
            Vec andv;
            if(key.a==Z)andv=Z;
            else if(key.a==key.b)andv=key.a;
            else{
                auto &e=terms[key];if(!e.atom)e.atom=next++;
                andv=atom(e.atom);
                if(base==49&&stack.empty()){
                    if(!e.occ.empty()){
                        auto u=e.occ.back();
                        if(use[c]<=u.op && c!=a && c!=b && c!=u.a && c!=u.b)
                            fprintf(f,"m %d %d %d %d %d\n",u.op,i,u.t,c,1);
                        else if(use[u.t]<=u.op && u.t!=a && u.t!=b)
                            fprintf(f,"m %d %d %d %d %d\n",u.op,i,u.t,c,2);
                    }
                    e.occ.push_back({i,a,b,c});
                }
            }
            q[c]^=andv;if(base==50)q[b]^=andv;
        }else return -base-100;
    }
    if(!stack.empty())return -4;
    for(int i=0;i<nq;i++)if(!regs[i] && q[i]==Z && last[i]+1<n)fprintf(f,"w %d %d %d %d\n",i,last[i],n,n-1);
    flush();
    fclose(f);return epochs;
}
