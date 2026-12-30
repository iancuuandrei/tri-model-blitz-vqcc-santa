// SPDX-License-Identifier: Apache-2.0
// Algebraic interpolation of a measured carry on a 184-row arithmetic image.
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cassert>
#include <ctime>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif
using u=uint64_t;
struct Col{
    u a=0,b=0,c=0;
    Col operator&(const Col&m)const{return {a&m.a,b&m.b,c&m.c};}
    Col operator^(const Col&m)const{return {a^m.a,b^m.b,c^m.c};}
    Col& operator^=(const Col&m){a^=m.a;b^=m.b;c^=m.c;return *this;}
    int low()const{return a?__builtin_ctzll(a):b?64+__builtin_ctzll(b):c?128+__builtin_ctzll(c):192;}
    void set(int i){if(i<64)a|=1ull<<i;else if(i<128)b|=1ull<<(i-64);else c|=1ull<<(i-128);}
    explicit operator bool()const{return a||b||c;}
};
using Vec=std::vector<Col>;
struct Space{
    Col p[192];int n=0;
    bool add(Col x,bool store=true){
        for(int i=x.low();i<192;i=x.low()){
            if(!p[i]){
                if(store){p[i]=x;n++;}
                return false;
            }
            x^=p[i];
        }
        return true;
    }
    void add(const Vec&v){for(Col x:v)add(x);}
    bool has(Col x){return add(x,false);}
};
Col one,Q[9],Y[2];
Vec forms(const Vec&x){
    Vec r={Col{}};
    for(Col u:x){
        int n=(int)r.size();r.reserve(2*n);
        for(int j=0;j<n;j++)r.push_back(r[j]^u);
    }
    return r;
}
Vec expand(const Vec&x,int deg){
    Vec v;
    for(int mask=0;mask<(1<<(int)x.size());mask++)if(__builtin_popcount(mask)<=deg){
        Col p=one;
        for(int t=mask;t;t&=t-1)p=p&x[__builtin_ctz(t)];
        v.push_back(p);
    }
    return v;
}
bool contains(const Vec&v, Col y, Col a){
    Space m;
    for(Col x:v)m.add(x&a);
    return m.has(y&a);
}
long long tested=0,passed=0,quad=0,finals=0,nwin=0;
static FILE* g;
u peak(){
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));return p.PeakWorkingSetSize;
#else
    return 0;
#endif
}
// Third gate: free quadratic signs plus one cubic. A valid cubic spans
// a 3-space of admissible factors, at least one of which is a linear form
// of the original nine signals, before granting the two extra nodes.
bool finish(const Vec&XX,Col y,int which,int a,int b,int c,int d){
    Vec B=expand(XX,2),A=forms(XX);Space q;q.add(B);
    ++finals;
    if(q.has(y)){fprintf(g,"%d %d %d %d %d 0 0 0\n",which,a,b,c,d);fflush(g);nwin++;return true;}
    std::vector<int> lis;
    for(int i=1;i<(int)A.size();i++){
        if(i==512&&lis.empty())return false;
        if(i==1024&&lis.size()<3)return false;
        if(contains(B,y,A[i])&&contains(B,y,A[i]^one))lis.push_back(i);
    }
    if(lis.size()<7)return false;
    for(int first:lis){
        if(first>=512)break;
        for(int second:lis){
            if(second>=1024)break;
            if(second<=first||second>(first^second))continue;
            for(int third:lis){
                if(third<1024)continue;
                if(q.has(y^(A[first]&A[second]&A[third]))){
                    fprintf(g,"%d %d %d %d %d %d %d %d\n",which,a,b,c,d,first,second,third);fflush(g);nwin++;return true;
                }
            }
        }
    }
    return false;
}
int main(int argc,char**argv){
    if(argc<3)return 2;
    FILE*f=fopen(argv[1],"r");g=fopen(argv[2],"w");if(!f||!g)return 3;
    int n=0,x,y,z;
    while(fscanf(f,"%d%d%d",&x,&y,&z)==3){
        if(n>=192)return 4;
        for(int i=0;i<9;i++)if(x>>i&1)Q[i].set(n);
        one.set(n);if(y)Y[0].set(n);if(z)Y[1].set(n);n++;
    }
    assert(n==184);fclose(f);
    Vec X(Q,Q+9);auto A=forms(X);auto R2=expand(X,2),R3=expand(X,3),R4=expand(X,4);
    Space m4;m4.add(R4);Space m3;m3.add(R3);Space m2;m2.add(R2);
    printf("ranks %d %d %d\n",m2.n,m3.n,m4.n);fflush(stdout);
    bool elig[512]={};
    for(int i=1;i<512;i++)elig[i]=contains(R4,Y[0],A[i])&&contains(R4,Y[0],A[i]^one);
    std::vector<std::pair<int,int>> first;
    for(int i=1;i<512;i++)if(elig[i])for(int j=i+1;j<512;j++)if(elig[j]&&elig[i^j]&&j<(i^j)){
        Col p=A[i]&A[j];
        if(m2.has(p)&&!m3.has(p))continue;
        Space t=m4;for(auto u:R3)t.add(p&u);
        if(t.has(Y[0]))first.emplace_back(i,j);
    }
    printf("first %zu peak %llu\n",first.size(),(unsigned long long)peak());fflush(stdout);
    if(argc==3){fclose(g);return 0;}
    int from=atoi(argv[3]),stop=atoi(argv[4]);int count=0;
    for(auto [a,b]:first){
        int index=count++;if(index<from)continue;if(index>=stop)break;
        Col p=A[a]&A[b];
        Vec X1=X;X1.push_back(p);
        auto B=forms(X1),R21=expand(X1,2),R31=expand(X1,3);
        Space m31;m31.add(R31);
        bool ok[1024]={};std::vector<int>L;
        for(int i=1;i<1024;i++){
            // Replacing p2 by an affine form when either factor is fixed
            // leaves only the last cubic on (X,p1).
            if(i<512&&!elig[i])continue;
            if(contains(R31,Y[0],B[i])&&contains(R31,Y[0],B[i]^one)){
                L.push_back(i);ok[i]=true;
            }
        }
        for(int i:L){
            if(i>=512)break;
            for(int j:L)if(i<j&&j<(i^j)&&ok[i^j]){
                if(j<512&&a>i)continue;
                Col q=B[i]&B[j];tested++;
                Space t=m31;for(auto u:R21)t.add(q&u);
                if(!t.has(Y[0]))continue;
                passed++;
                Vec X2=X1;X2.push_back(q);
                for(int h=0;h<2;h++)finish(X2,Y[h],h,a,b,i,j);
            }
        }
        if((index-from)<6||index%20==0){
            printf("i %d L %zu tested %lld passed %lld wins %lld s %.2f\n",index,L.size(),tested,passed,nwin,double(clock())/CLOCKS_PER_SEC);
            fflush(stdout);
        }
    }
    printf("finished rows %d -> %d tested %lld passed %lld finals %lld wins %lld peak %llu\n",from,stop,tested,passed,finals,nwin,(unsigned long long)peak());
    fclose(g);
}
