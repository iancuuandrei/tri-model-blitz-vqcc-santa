// Boolean DAG synthesis. C++20 incremental CNF, with input-pattern separation.
// No multiplication truncation. Evaluation uses the actual values of prior ANDs.
#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <bit>
using namespace std;
using U=uint64_t;
struct Builder{
 int top=1,n,k,m;
 vector<int> cls;
 vector<vector<int>> masks;
 int var(){return ++top;}
 void unit(int a){cls.insert(cls.end(),{a,0});}
 void pairc(int a,int b){cls.insert(cls.end(),{a,b,0});}
 void triple(int a,int b,int c){cls.insert(cls.end(),{a,b,c,0});}
 int prod(int a,int b){
    if(a==-1||b==-1||a==-b)return -1;
    if(a==1||a==b)return b;
    if(b==1)return a;
    int x=var();pairc(-x,a);pairc(-x,b);triple(x,-a,-b);return x;
 }
 int par(int a,int b){
    if(a==b)return -1;if(a==-b)return 1;
    if(a==1)return -b;if(a==-1)return b;
    if(b==1)return -a;if(b==-1)return a;
    int x=var();triple(-a,-b,-x);triple(a,b,-x);triple(a,-b,x);triple(-a,b,x);return x;
 }
 vector<int> fresh(int w){vector<int> r(w);for(int&x:r)x=var();return r;}
 int inner(const vector<int>&w,const vector<int>&signals){
    int acc=-1;
    for(int j=0;j<(int)w.size();j++)acc=par(acc,prod(w[j],signals[j]));
    return acc;
 }
 void addRow(U x,U y){
    vector<int> v;
    for(int i=0;i<n;i++)v.push_back(x>>i&1?1:-1);
    for(int i=0;i<k;i++){
      int a=inner(masks[2*i],v),b=inner(masks[2*i+1],v);
      v.push_back(prod(a,b));
    }
    for(int j=0;j<m;j++)unit((y>>j&1?1:-1)*inner(masks[2*k+j],v));
 }
 void init(int N,int K,int M,int nonlinear){
    n=N;k=K;m=M;assert(N<=63&&M<=63&&K>=2);
    unit(1);
    vector<int> later;
    for(int i=0;i<k;i++){
        auto a=fresh(n+i),b=fresh(n+i);
        // Each non-redundant AND has distinct nonzero input forms.
        // Given free output XORs and earlier signals any basis of the
        // controls' plane costs the same. Pick the reduced echelon basis.
        int seenA=-1,seenB=-1;
        for(int j=0;j<n+i;j++){
            pairc(-b[j],seenA);
            triple(-b[j],-a[j],seenB);
            seenA=-prod(-seenA,-a[j]);seenB=-prod(-seenB,-b[j]);
            if(j>=n){later.push_back(a[j]);later.push_back(b[j]);}
        }
        unit(seenA);unit(seenB);masks.push_back(a);masks.push_back(b);
    }
    if(nonlinear){cls.insert(cls.end(),later.begin(),later.end());cls.push_back(0);}
    for(int i=0;i<m;i++)masks.push_back(fresh(n+k));
    for(int i=0;i<k;i++){
        for(int j=2*i+2;j<(int)masks.size();j++)cls.push_back(masks[j][n+i]);
        cls.push_back(0);
    }
 }
 U eval(const unsigned char*M,U x)const{
    unsigned char v[256]={};assert(n+k<256);
    for(int i=0;i<n;i++)v[i]=(x>>i)&1;
    auto run=[&](int i){int z=0,j=0;for(int u:masks[i])z^=M[u]&v[j++];return z;};
    for(int i=0;i<k;i++)v[n+i]=run(2*i)&run(2*i+1);
    U z=0;for(int i=0;i<m;i++)z|=U(run(2*k+i))<<i;return z;
 }
};
static Builder B;
extern "C"{
__declspec(dllexport) void build(int n,int k,int m,int d){B=Builder();B.init(n,k,m,d);}
__declspec(dllexport) void rows(const U*x,const U*y,int N){
 B.cls.clear();
 for(int i=0;i<N;i++)B.addRow(x[i],y[i]);
}
__declspec(dllexport) int length(){return (int)B.cls.size();}
__declspec(dllexport) int* clauses(){return B.cls.data();}
__declspec(dllexport) int top(){return B.top;}
__declspec(dllexport) int evaluate(const unsigned char *M,const U*x,const U*y,int N,int*bad,int limit){
 int c=0;
 for(int i=0;i<N;i++)if(B.eval(M,x[i])!=y[i]){
    bad[c++]=i;if(c==limit)break;
 }
 return c;
}
__declspec(dllexport) int emitmask(int i,int j){return B.masks.at(i).at(j);}
}
