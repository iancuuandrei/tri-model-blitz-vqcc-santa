// SPDX-License-Identifier: Apache-2.0
// Search for a terminal encoded basis, keeping one clean fan-out qubit.
// A valid phase order is a tower of intersections of the encoded state
// with all pairwise products of wires already admitted to the tower.
#include <cstdint>
#include <array>
#include <memory>
#include <bit>
#include <vector>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <numeric>
#include <map>
#include <cassert>
#include <cstring>
#include <chrono>
using namespace std;
using u64=uint64_t;
using word=__uint128_t;
constexpr int N=1219, L=20, DIM=92;
constexpr word mask=(word(1)<<92)-1;
int ctz(word x){return u64(x)?__builtin_ctzll(u64(x)):64+__builtin_ctzll(u64(x>>64));}
int pop(word x){return __builtin_popcountll(u64(x))+__builtin_popcountll(u64(x>>64));}
int low(word x){return x?ctz(x):-1;}
word readmask(istream& f){u64 a,b;f>>a>>b;return word(b)<<64|a;}
struct TT {
    u64 v[L]{};
    void insert(int i){v[i/64]|=1ull<<(i%64);}
    int lead(int from=0)const{
        for(int i=from;i<L;i++)if(v[i])return i*64+__builtin_ctzll(v[i]);
        return -1;
    }
    void sub(const TT&t){for(int i=0;i<L;i++)v[i]^=t.v[i];}
    TT operator&(const TT&t)const{TT w;for(int i=0;i<L;i++)w.v[i]=v[i]&t.v[i];return w;}
    void read(istream&f){string s;f>>s;for(int j=0;j<int(s.size());j++){
        char z=s[s.size()-1-j];int n=z<='9'?z-'0':z-'a'+10;
        v[j/16]|=u64(n)<<(4*(j%16));
    }}
};
struct Plane{word a,b;};
using Map=array<int,DIM>;
struct Batch {
    vector<int> ids;
    Map m{};
};
struct Instance{
    int n,ns; int pts[6];
    vector<word> req;
    vector<Plane> planes;
    TT W[98];
    Instance(string file){
        ifstream f(file);assert(f);f>>n>>ns;
        for(int&i:pts)f>>i;
        for(int i=0;i<ns;i++)req.push_back(readmask(f));
        for(int i=0;i<n;i++)planes.push_back({readmask(f),readmask(f)});
        for(TT&x:W)x.read(f);
        assert(f);
    }
};
struct Basis{
    word row[DIM]{};
    int push(word a){
        while(a&mask){
            int i=ctz(a);
            if(!row[i]){row[i]=a;return i;}
            a^=row[i];
        }
        return a?-2:-1;
    }
    bool pair(Plane x){
        int u=push(x.a); if(u==-2)return false;
        int v=push(x.b); if(v!=-2)return true;
        if(u>=0)row[u]=0;
        return false;
    }
    void solve(Map&m)const{
        for(int i=DIM;i-->0;){
            auto a=row[i];int v=int(a>>DIM);
            for(word t=(a&mask)&~(word(1)<<i);t;t&=t-1)v^=m[ctz(t)];
            m[i]=v;
        }
    }
};
struct Triangular{
    TT mat[N];
    int labels[N]{},index[N]{},size=0;
    bool add(TT x,int label){
        int p=0;
        while((p=x.lead(p/64))!=-1){
            if(!labels[p]){
                mat[p]=x;labels[p]=label;index[size++]=p;return true;
            }
            x.sub(mat[p]);
        }
        return false;
    }
    void undo(int mark){while(size>mark)labels[index[--size]]=0;}
};
// Flush all newly certified linear combinations at once. For speed, after an
// intersection we add its representative from the whole live space. Quotient
// reduction must carry the original representative as a tag.
struct Tower{
    Triangular quad;
    TT work[DIM],tag[N],known[DIM+1];
    bool marked[DIM]{};
    int closure(const Instance&a,const Map&m,int cap=DIM){
        quad.undo(0);
        TT unit;for(int i=0;i<N;i++)unit.insert(i);
        known[0]=unit;int count=12;
        for(int i=0;i<11;i++)known[i+1]=a.W[i];
        for(int i=11;i<DIM;i++){
            work[i]=a.W[i];marked[i]=false;
            for(int z=m[i];z;z&=z-1)work[i].sub(a.W[DIM+__builtin_ctz(z)]);
        }
        int j=0;
        while(count<=DIM){
            for(;j<count;j++)for(int k=0;k<=j;k++){
                if(quad.size>=N)return DIM;
                quad.add(known[j]&known[k],1);
            }
            int old=quad.size,prev=count;
            for(int i=11;i<DIM;i++)if(!marked[i]){
                TT x=work[i],orig=x;
                int p=0;
                while((p=x.lead(p/64))!=-1){
                    if(!quad.labels[p]){
                        quad.mat[p]=x;quad.labels[p]=2;quad.index[quad.size++]=p;
                        tag[p]=orig;break;
                    }
                    x.sub(quad.mat[p]);
                    if(quad.labels[p]==2)orig.sub(tag[p]);
                }
                if(p<0){
                    known[count++]=orig;marked[i]=true;
                    if(count>cap)return count-1;
                }
            }
            quad.undo(old);
            if(count==prev)break;
        }
        return count-1;
    }
};
struct Search {
    Instance a;mt19937_64 rng;
    vector<int> pre,post;
    int pivot=0,skipcolumn=-1;
    array<Batch,4> groups;
    vector<pair<int,int>> tests;
    Search(string file,int seed):a(file),rng(seed) {
        for(int d=1;d<64;d++){
            int p=a.pts[__builtin_ctz(d)];bool ok=true;
            for(int x=d;x;x&=x-1)if(a.pts[__builtin_ctz(x)]!=p)ok=false;
            if(!ok)continue;
            int score=0;
            for(auto [u,v]:a.planes)if(!(pop((u>>92)&d)%2||pop((v>>92)&d)%2))score++;
            tests.emplace_back(-score,d);
        }
        sort(tests.begin(),tests.end());
    }
    bool run(int trial,int &cost,int &protect){
        for(auto&g:groups){g.ids.clear();g.m.fill(0);}
        int maskzero=trial%8==7?0:tests[(trial/3)%min<int>(4,tests.size())].second;
        if(maskzero&&-tests[0].first<a.n-84)maskzero=0;
        int skip=maskzero?__builtin_ctz(maskzero):-1;
        pre.clear();post.clear();
        for(int j=0;j<a.n;j++){
            auto [u,v]=a.planes[j];
            if(!((u|v)>>92))groups[0].ids.push_back(j);
            else if(!(pop((u>>92)&maskzero)%2||pop((v>>92)&maskzero)%2))pre.push_back(j);
            else post.push_back(j);
        }
        shuffle(pre.begin(),pre.end(),rng);
        Basis common;
        for(word m:a.req)common.push(m);
        Basis A=common;
        for(int i:pre){
            if(A.pair(a.planes[i]))groups[1].ids.push_back(i);else post.push_back(i);
        }
        A.solve(groups[1].m);
        shuffle(post.begin(),post.end(),rng);
        Basis B=common;
        pre.clear();
        for(int i:post){
            if(B.pair(a.planes[i]))groups[2].ids.push_back(i);else pre.push_back(i);
        }
        B.solve(groups[2].m);
        if(pre.size()>40)return false;
        Basis C=common;
        for(int i=0;i<11;i++)C.push(word(1)<<i);
        protect=min<int>(max<int>(0,79-2*int(pre.size())),17);
        // Concentrate the residual high subspace on the low-degree pivots.
        int h=protect*2/3;if(trial%5==1)h=min(8,protect);
        if(trial%5==2)h=protect;
        if(trial%5==3)h=max(0,protect-11);
        for(int i=0;i<h;i++)C.push(word(1)<<(22+i));
        for(int i=0;i<protect-h;i++)C.push(word(1)<<(11+i));
        for(int i:pre)if(!C.pair(a.planes[i]))return false;
        groups[3].ids=pre;C.solve(groups[3].m);
        cost=0;
        for(int i=1;i<=3;i++){
            int v=0;
            for(int j=0;j<DIM;j++)v|=groups[i].m[j]^groups[i-1].m[j];
            cost+=__builtin_popcount(v);
        }
        // A missing parity in stage one can be made a coordinate by changing
        // basis among labels on this one point. Change only stage 1/2 if the
        // target parity also happens to be stationary.
        pivot=maskzero;skipcolumn=skip;
        if(skip>=0){
            int real=0;
            for(int i=1;i<=3;i++){
                int v=0;
                for(int j=0;j<DIM;j++){
                    int z=groups[i].m[j]^groups[i-1].m[j];
                    v|=(z&~(1<<skip))|(__builtin_parity(z&maskzero)<<skip);
                }
                real+=__builtin_popcount(v);
            }
            cost=real;
        }
        return true;
    }
    void write(string file,int seq,int offset,int cost){
        ofstream fo(file);
        fo<<"{\"trial\":"<<seq<<",\"offset\":"<<offset<<",\"cost\":"<<cost<<",\"parity\":"<<pivot<<",\"stages\":[";
        for(int j=0;j<4;j++){
            if(j)fo<<",";
            fo<<"{\"map\":[";for(int i=0;i<DIM;i++){if(i)fo<<",";fo<<groups[j].m[i];}
            fo<<"],\"ids\":[";for(int i=0;i<int(groups[j].ids.size());i++){if(i)fo<<",";fo<<groups[j].ids[i];}
            fo<<"]}";
        }
        fo<<"]}\n";
    }
};
int main(int argc,char**argv){
    assert(argc>=4);
    int trials=atoi(argv[1]);
    for(int t=3;t<argc;t++){
        int k=atoi(argv[t]),options=(k==9||k==10||k>=13)?4:2;
        vector<Search> work;
        for(int z=0;z<options;z++)work.emplace_back("input"+to_string(k)+"."+to_string(z)+".txt",45731*k+z+33);
        auto start=chrono::steady_clock::now();
        auto tower=make_unique<Tower>();
        map<int,int>hist;
        int good=0,best=100,hits=0,cost=0,protect=0,full=0;
        int it=0;
        for(;it<trials||good<5001;it++){
            if(it>trials*150)break;
            int off=it%options;auto &s=work[off];
            if(!s.run(it,cost,protect))continue;
            good++;
            int n=tower->closure(s.a,s.groups[3].m,(full>=12 && best<=cost)?37:DIM);
            hist[n]++;
            if(n!=DIM)continue;
            full++;
            if(full<=12 || full%100==0) s.write(string(argv[2])+to_string(k)+"v"+to_string(full)+".json",it,off,cost);
            if(cost<best){
                best=cost;hits++;
                s.write(string(argv[2])+to_string(k)+".json",it,off,cost);
                cerr<<k<<" hit "<<best<<" at "<<it<<" protected "<<protect<<endl;
            }
        }
        double sec=chrono::duration<double>(chrono::steady_clock::now()-start).count();
        cout<<k<<" best "<<best<<" shuffles "<<it<<" trials "<<good<<" proved "<<full<<" time "<<sec<<" hist";
        for(auto [key,num]:hist)cout<<" "<<key<<":"<<num;
        cout<<endl;
    }
}
