// All-depth GF16 multiplication on a hyperplane. Uses exact section catalogs.
// n=7, F has four outputs. The first AND leaves two directions mod F and affine.
// Each of its six fibers must carry both of these in one catalog space.
#include <cstdint>
#include <cstdio>
#include <bit>
#include <vector>
#include <algorithm>
#include <cassert>
#include <array>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <chrono>
using namespace std;
using U=uint64_t;
using W=__uint128_t;
int lead(W v){U u=v>>64;return u?127-countl_zero(u):63-countl_zero((U)v);}
struct Lin{
    W piv[128]={},mask=0;
    W red(W v)const{
        for(W z=v&mask;z;z=v&mask)v^=piv[lead(z)];
        return v;
    }
    bool add(W v){
        while(v){int k=lead(v);if(!piv[k]){piv[k]=v;mask|=W(1)<<k;return true;}v^=piv[k];}
        return false;
    }
};
static W read128(FILE*f){
    unsigned long long a,b;
    assert(fscanf(f,"%llx %llx",&a,&b)==2);
    return W(a)|(W(b)<<64);
}
static U read64(FILE*f){
    unsigned long long a;
    assert(fscanf(f,"%llx",&a)==1);
    return a;
}
static int readi(FILE*f){int x;assert(fscanf(f,"%d",&x)==1);return x;}
struct Cat{
    Lin L;
    unordered_map<U,unordered_set<U>>next;
    void read(FILE*r,int k){
        for(int i=0;i<10;i++)assert(L.add(read64(r)));
        char name[64];sprintf(name,"solutions%d.txt",k);FILE*f=fopen(name,"r");assert(f);
        unsigned long long u,v;
        int n=0;
        while(fscanf(f,"%llx %llx",&u,&v)==2){
            for(U a:{u,v,u^v})for(U b:{u,v,u^v})if(a!=b)next[a].insert(b);
            n++;
        }
        printf("k%d catalog=%d cosets=%zu\n",k,n,next.size());fclose(f);
    }
};
Cat cats[3];
struct Fiber{
    Cat*cat;
    int p[64],kind;
    U proj(W v)const{
        U y=0;
        for(int i=0;i<64;i++)y|=U((v>>p[i])&1)<<i;
        return y;
    }
    U image(W v)const{
        U y=proj(v);
        if(y&1)y=~y;
        return cat->L.red(y);
    }
};
static W lut[1<<15];
static void fillall(const W*B,int n){
    lut[0]=0;
    for(int j=0;j<n;j++)
        for(int i=0;i<(1<<j);i++)lut[(1<<j)+i]=lut[i]^B[j];
}
// Exact closure under AND. No offsets are needed as all functions vanish at zero.
int close_in(W*B,int n,const Lin& V,int full){
    Lin cur;for(int i=0;i<n;i++)assert(cur.add(B[i]));
    while(n<full){
        int m=n;fillall(B,m);
        for(int i=1;i<(1<<m);i++){
            W piv[128]={},img[128];
            for(int j=0;j<m;j++){
                W z=lut[i]&B[j],r=V.red(z);
                while(r){
                    int a=lead(r);if(!piv[a]){piv[a]=r;img[a]=z;break;}
                    r^=piv[a];z^=img[a];
                }
                if(!r&&cur.add(z)){
                    B[n++]=z;if(n==full)return n;
                }
            }
        }
        if(m==n)break;
    }
    return n;
}

// Second terminal check: enumerate every distinct pair of nonzero current signals,
// independent of the left-factor elimination in close_in. Membership via a table
// indexed by the pivot bits, including exact equality of the entire truth table.

static long long verified=0,comparisons=0;
static int direct(const Lin &V){
    W by_key[1<<14]={},B[16];int n=7;
    int k=0;
    for(W x:V.piv)if(x)B[k++]=x;
    assert(k==14);
    auto key=[&](W a){
        return int(__builtin_ia32_pext_di((U)a,(U)V.mask) | (__builtin_ia32_pext_di((U)(a>>64),(U)(V.mask>>64))<<popcount((U)V.mask)));};
    fillall(B,14);
    for(int i=0;i<16384;i++)by_key[key(lut[i])]=lut[i];
    for(int i=0;i<16384;i++)assert(key(by_key[i])==i);
    Lin A;
    // Reconstruct the input coordinates independently.
    for(int j=0;j<7;j++){
        W u=0;
        for(int i=0;i<128;i++)if(i>>j&1)u|=W(1)<<i;
        B[j]=u;assert(A.add(u)&&by_key[key(u)]==u);
    }
    for(;;){
        int m=n;fillall(B,m);
        for(int i=1;i<(1<<m);i++)for(int j=1;j<i;j++){
            comparisons++;
            W y=lut[i]&lut[j];
            if(by_key[key(y)]==y&&A.add(y)){
                B[n++]=y; if(n==14)return n;
            }
        }
        if(m==n)return n;
    }
}
struct Query{
    int which;const unordered_set<U>*yes;
};
static double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
int main(){
    FILE*fp=fopen("sections7.dat","r");assert(fp);
    double start=now();
    W X[7],F[4];Lin L;
    for(W&x:X){x=read128(fp);assert(L.add(x));}
    for(W&f:F){f=read128(fp);assert(L.add(f));}
    for(int i=0;i<3;i++)cats[i].read(fp,i);
    int rep=readi(fp),nos=0;
    long long wins=0,q1=0,q2=0,v2=0;
    FILE*out=fopen("lift7.sol","w");
    for(int row=0;row<rep;row++){
        int a=readi(fp),b=readi(fp),mult=readi(fp);nos+=mult;
        int ng=readi(fp);assert(ng*mult==960);
        vector<array<int,128>> group(ng);
        for(auto& P:group)for(int&i:P)i=readi(fp);
        fillall(X,7);W g=lut[a]&lut[b];
        Lin R=L;assert(R.add(g));
        Fiber Y[6];int t=0;
        for(int d:{a,b,a^b}){
            int k=readi(fp),u=readi(fp);
            int P[64];for(int&i:P)i=readi(fp);
            for(int bit=0;bit<2;bit++){
                Fiber&y=Y[t++];y.kind=k;y.cat=&cats[k];
                for(int i=0;i<64;i++){
                    y.p[i]=P[i]^(bit*u);
                    assert((popcount(unsigned(y.p[i]&d))&1)==bit);
                }
                for(W f:F)assert(!y.image(f));
                assert(!y.image(g));
                for(W x:X)assert(!y.image(x));
            }
        }
        W B[16];copy(X,X+7,B);B[7]=g;
        fillall(B,8);
        set<W> passed;
        long long raw=0,passed_count=0,third=0,pre=0,ok=0;
        for(int i=1;i<256;i++)for(int j=i+1;j<256;j++)if((i^j)>j){
            raw++;
            W h=R.red(lut[i]&lut[j]);if(!h){Lin init;for(W x:X)init.add(x);init.add(g);assert(!init.red(lut[i]&lut[j]));continue;}
            bool valid=true;
            for(const auto& y:Y)if(!y.cat->next.contains(y.image(h))){valid=false;break;}
            if(valid){passed.insert(h);passed_count++;}
        }
        // h is a quotient representative. Recover all functions computable
        // inside R+h by closure, not by freely granting F as a signal.
        map<int,int>dims;
        set<array<W,3>> done;
        set<W> seen;
        for(W h:passed){
            if(seen.contains(h))continue;
            for(auto& P:group){
                W w=0;
                for(int i=0;i<128;i++)w|=((h>>P[i])&1)<<i;
                W t=R.red(w);assert(passed.contains(t));seen.insert(t);
            }
            Lin S=R;assert(S.add(h));
            int n=close_in(B,8,S,13);dims[n]++;
            assert(n>=9&&n<13);
            Query q[6];for(int c=0;c<6;c++)q[c]={c,&Y[c].cat->next.at(Y[c].image(h))};
            sort(q,q+6,[](Query a,Query b){return a.yes->size()<b.yes->size();});
            fillall(B,n);
            vector<W> base(lut,lut+(1<<n));
            // Project the whole current affine-free basis once per fiber.
            vector<U> view[6];
            for(int c=0;c<6;c++){
                view[c].resize(base.size());
                for(int i=0;i<(int)base.size();i++)view[c][i]=Y[q[c].which].proj(base[i]);
            }
            for(int i=1;i<(1<<n);i++)for(int j=i+1;j<(1<<n);j++)if((i^j)>j){
                third++;
                bool allowed=true;
                for(int c=0;c<6;c++){
                    U z=view[c][i]&view[c][j];if(z&1)z=~z;
                    U u=Y[q[c].which].cat->L.red(z);
                    if(!q[c].yes->contains(u)){allowed=false;break;}
                }
                if(!allowed)continue;
                pre++;
                W v=R.red(base[i]&base[j]);assert(v&&h!=v);
                array<W,3> key{h,v,h^v};sort(key.begin(),key.end());
                if(!done.insert(key).second)continue;
                Lin V=S;assert(V.add(v));
                W Z[16];copy(B,B+n,Z);Z[n]=base[i]&base[j];
                int final_dimension=close_in(Z,n+1,V,14);
                int alt=direct(V);verified++;assert(alt==final_dimension);
                if(final_dimension==14){
                    ok++;
                    fprintf(out,"%d %d",a,b);
                    for(auto r:key)fprintf(out," %016llx%016llx",(unsigned long long)(r>>64),(unsigned long long)r);
                    fputc('\n',out);
                }
            }
        }
        assert(seen==passed);printf("g=%d,%d orbit=%d planes=%lld pass=%lld second=%zu",a,b,mult,raw,passed_count,passed.size());
        for(auto[i,d]:dims)printf(" n%d=%d",i,d);
        printf(" third=%lld compat=%lld unique=%zu wins=%lld seconds=%.3f\n",third,pre,done.size(),ok,now()-start);fflush(stdout);
        wins+=ok;q1+=passed.size();q2+=third;v2+=done.size();
    }
    printf("independent direct closure candidates=%lld pairs=%lld\n",verified,comparisons);assert(verified==v2);assert(nos==2667);fclose(fp);fclose(out);
    printf("7var total first=%d orbits=%d second=%lld suffix_trials=%lld candidates=%lld wins=%lld\n",nos,rep,q1,q2,v2,wins);
}
