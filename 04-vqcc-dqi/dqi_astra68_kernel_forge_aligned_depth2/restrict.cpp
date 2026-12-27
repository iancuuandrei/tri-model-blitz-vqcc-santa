// Standalone enumerator. All arithmetic is Boolean XOR/AND.
// GF16 multiplication, arity 6 on linear sections. No proposed circuit is truncated.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <bit>
#include <array>
#include <algorithm>
#include <vector>
#include <unordered_set>
#include <map>
#include <set>
#include <chrono>
using namespace std;
using U=uint64_t;
struct Space{
    U v[64]={},mask=0;
    int dim() const{return popcount(mask);}
    U red(U x) const{
        U y=x&mask;
        while(y){int b=63-countl_zero(y);x^=v[b];y=x&mask;}
        return x;
    }
    bool add(U x){
        while(x){int b=63-countl_zero(x);
            if(!v[b]){v[b]=x;mask|=U(1)<<b;return true;}x^=v[b];}
        return false;
    }
};
static int mul(int a,int b){int v=0;while(b){if(b&1)v^=a;b>>=1;a*=2;if(a&16)a^=19;}return v;}
static int pw(int x,int n){int v=1;while(n-- >0)v=mul(v,x);return v;}
using Planes=vector<pair<int,int>>;
static Planes planes(int n){Planes p;for(int a=1;a<(1<<n);++a)for(int b=a+1;b<(1<<n);++b)if((a^b)>b)p.emplace_back(a,b);return p;}
static U coords[6],lin[64],F[4],Fc[16];

static Space aff,polys;
static unordered_set<U> decomposable;
static U flat[4096];
static void make_span(U*dest,const U*B,int n){
    dest[0]=0;
    for(int i=0;i<n;++i)for(int a=0;a<(1<<i);++a)dest[a+(1<<i)]=dest[a]^B[i];
}
static int close(U*B,int n,const Space&V){
    Space A;
    for(int i=0;i<n;i++)assert(A.add(B[i]));
    for(;;){
        int m=n;make_span(flat,B,m);
        for(int i=1;i<(1<<m);i++){
            U piv[64]={},img[64];
            for(int j=0;j<m;j++){
                U u=flat[i]&B[j],r=V.red(u);
                while(r){int k=63-countl_zero(r);
                    if(!piv[k]){piv[k]=r;img[k]=u;break;}
                    r^=piv[k];u^=img[k];}
                if(!r && A.add(u)){B[n++]=u; if(n==12)return n;}
            }
        }
        if(m==n)return n;
    }
}
static U redNF(U u){return aff.red(u);}
static int plane(U u){return decomposable.contains(redNF(u));}
static double t0;
static double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
static int invXY[256];
static vector<array<int,64>> group;
static int kind;
static void setup(int k){
    kind=k;
    int nx=(k?2:3),xm=(1<<nx)-1;
    for(int i=0;i<64;i++){
        int x=i&xm,y=i>>nx;
        if(k==2)x=(x&1)^((x&2)?6:0);
        invXY[x+y*16]=i;
        for(int j=0;j<6;j++)if(i>>j&1)coords[j]|=U(1)<<i;
        for(int j=0;j<4;j++)if(mul(x,y)>>j&1)F[j]|=U(1)<<i;
    }
    make_span(lin,coords,6);make_span(Fc,F,4);
    for(U x:coords)aff.add(x);
    polys=aff;
    for(auto [a,b]:planes(6)){decomposable.insert(redNF(lin[a]&lin[b]));polys.add(lin[a]&lin[b]);}
    assert(polys.dim()==21 && decomposable.size()==651);
    // Enumerate a subgroup of explicit GF16 linear substitutions preserving this section.
    // Always check F transformed modulo input-linear functions.
    Space L=aff;for(U f:F)assert(L.add(f));
    auto ok=[&](int a){return k==2?(a==0||a==1||a==6||a==7):a<=xm;};
    for(int frob:{1,2,4,8})for(int a=0;a<16;a++)for(int b=0;b<16;b++)
    for(int c=0;c<16;c++)for(int d=0;d<16;d++){
        if(mul(a,d)==mul(b,c))continue;
        int w[6];bool good=true;
        for(int i=0;i<6;i++){
            int u=(1<<i)&xm,v=(1<<i)>>nx;
            if(k==2&&u==2)u=6;
            u=pw(u,frob);v=pw(v,frob);
            int x=mul(u,a)^mul(v,b),y=mul(u,c)^mul(v,d);
            if(!ok(x)||(!k&&!ok(y))){good=false;break;} w[i]=invXY[x+16*y];
        }
        if(!good)continue;
        array<int,64> P{};U mask=0;
        for(int j=0;j<64;j++){
            for(int i=0;i<6;i++)if(j>>i&1)P[j]^=w[i];
            mask|=U(1)<<P[j];
        }
        assert(mask==~U(0));
        for(auto f:F){U f2=0;for(int j=0;j<64;j++)f2|=((f>>P[j])&1)<<j;assert(!L.red(f2));}
        group.push_back(P);
    }
}
static U transform(U u,const array<int,64>&p){U w=0;for(int i=0;i<64;i++)w|=((u>>p[i])&1)<<i;return w;}
static int slot(int a){return countr_zero(unsigned(a));}
static int available(const Space&V,U*B){
    int n=6;copy(coords,coords+6,B);
    Space A=aff;
    for(U d:decomposable)if(!V.red(d)&&A.add(d))B[n++]=d;
    return n;
}
using Sol=pair<U,U>;
static set<Sol> sol;
static U reps(U x,const Space&L){return L.red(x);}
static void emit(U g,U h,const Space&L){
    for(auto &P:group){
        U u=reps(transform(g,P),L),v=reps(transform(h,P),L);
        array<U,3>x={u,v,u^v};sort(x.begin(),x.end());sol.insert({x[0],x[1]});
    }
}

// On any fiber of a first control (or of their sum), the AND
// becomes affine. If n=7 then all signals in the trial space become quadratic.
// The rank-two directions must generate the whole restricted space.
struct Cut{
    U mask;
    Space lin,full;
    unordered_set<U> valid;
    void init(int a,int v){
        mask=::lin[a]^(v?0:~U(0));
        lin.add(mask);
        for(U u:coords)lin.add(mask&u);
        assert(lin.dim()==6);
        full=lin;
        for(U f:F)full.add(mask&f);
        assert(full.dim()==10);
        map<U,Space> groups;
        for(U d:decomposable){
            U y=mask&d,z=full.red(y);
            groups[z].add(lin.red(y));
        }
        Space zero=groups[0];
        for(auto& [x,b]:groups){
            Space p=zero;
            for(U y:b.v)p.add(y);
            if(p.dim()==4+!!x)valid.insert(x);
        }
    }
    bool check(U h)const{return valid.contains(full.red(h&mask));}
};
int main(int argc,char**argv){
    assert(argc==2||argc==3);t0=now();
    int k=atoi(argv[1]);assert(k>=0&&k<=2);setup(k);
    Space L=aff;for(U u:F)L.add(u);assert(L.dim()==10);
    for(auto f:Fc)assert(!f||!plane(f));
    set<U> done;
    int small=0,orbits=0;long long ns=0,pr=0,quads=0,success=0,nonq=0,attempt=0;
    map<int,int> sizes,counts;
    for(auto [a,b]:planes(6)){
        U g=redNF(lin[a]&lin[b]);assert(L.red(g));
        if(done.contains(g))continue;
        orbits++;
        for(auto &P:group)done.insert(redNF(transform(g,P)));
        U B[16];Space S=L;assert(S.add(g));
        int n=available(S,B);sizes[n]++;
        if(n==11){small++;continue;}
        Cut cuts[6];int t=0;
        for(int w:{a,b,a^b})for(int y=0;y<=1;y++)cuts[t++].init(w,y);
        unordered_set<U> seen;
        make_span(flat,B,n);
        vector<U> base(flat,flat+(1<<n));
        for(auto [i,j]:planes(n)){
            ns++;
            U h=S.red(base[i]&base[j]);
            if(!h||!seen.insert(h).second)continue;
            pr++;
            bool allow=true;
            if(argc==2&&n==7)for(auto& cut:cuts)if(!cut.check(h)){allow=false;break;}
            if(!allow)continue;
            Space V=S;assert(V.add(h));
            if(!polys.red(h)){
                // rank-2 directions of S already in B. Test all 32 additional coset members.
                quads++;
                Space A=aff;for(int l=6;l<n;l++)A.add(B[l]);
                for(U f:Fc)for(U p:{U(0),g}){U c=h^f^p;if(plane(c))A.add(c);}
                if(A.dim()==12){success++;emit(g,h,L);}
            }else{
                U X[16];copy(B,B+n,X);X[n]=h;
                // h was reduced modulo S, so use the actual product, not h, as the available wire.
                X[n]=base[i]&base[j];attempt++;
                // If many different products yield the same space V, all are accessible
                // from B, hence the closure from the first product includes every one.
                int q=close(X,n+1,V);counts[q]++;
                if(q==12){nonq++;emit(g,h,L);}
            }
        }
    }
    assert(done.size()==651);
    printf("kind=%d group=%zu orbits=%d short=%d raw=%lld spaces=%lld quad=%lld quadOK=%lld nonlinear=%lld nonlinearOK=%lld solutions=%zu wall=%.4f\n",k,group.size(),orbits,small,ns,pr,quads,success,attempt,nonq,sol.size(),now()-t0);
    for(auto [i,j]:sizes)printf(" pre%d=%d",i,j);for(auto [i,j]:counts)printf(" closed%d=%d",i,j);puts("");
    char fn[64];sprintf(fn,argc==2?"spaces%d.txt":"solutions%d.txt",k);
    FILE*fp=fopen(fn,"w");assert(fp);
    for(auto [u,v]:sol)fprintf(fp,"%016llx %016llx\n",(unsigned long long)u,(unsigned long long)v);fclose(fp);
    return small?2:0;
}
