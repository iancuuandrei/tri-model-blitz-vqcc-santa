// SPDX-License-Identifier: Apache-2.0
// Exact truth-table search for three-step cyclic prefixes on a 6-bit field.
// Bit k denotes 2^k, k=0..62, and all representatives vanish at zero.
#include <cstdint>
#include <array>
#include <set>
#include <algorithm>
#include <cstdio>
#include <cassert>
using W=std::uint64_t;
static W rot(W x){return ((x>>21)|(x<<42))&(~W(0)>>1);}
static int degree(W x){assert(x);return 63-__builtin_clzll(x);}
static int mul6(int x,int y){
    int a=0;
    for(int k=0;k<6;++k){a^=(y&1)?x:0;x=(x<<1)^((x&32)?67:0);y>>=1;}
    return a;
}
static int pow6(int x,int a){
    int t=1;
    for(;a;a>>=1){if(a&1)t=mul6(t,x);x=mul6(x,x);}
    return t;
}
static int tr(int x){
    int w=0;
    for(int i=0;i<6;++i){w^=x;x=mul6(x,x);}
    assert(w<2); return w;
}
static W lin(int c,int inv=0){
    W w=0;
    for(int i=0;i<63;i++)w|=W(tr(mul6(c,pow6(2,inv ? (63-i)%63 : i))))<<i;
    return w;
}
using key12=std::array<W,12>;
struct Space {
    std::array<W,64> row{};
    int n=0;
    void put(W x){
        while(x){
            int k=degree(x);
            if(row[k]) x^=row[k];
            else{
                for(int j=k-1;j>=0;--j)if((x>>j)&1)x^=row[j];
                for(int j=k+1;j<63;++j)if((row[j]>>k)&1)row[j]^=x;
                row[k]=x;++n;return;
            }
        }
    }
    W rem(W x) const{
        for(int i=62;i>=0;--i)if((x>>i)&1)x^=row[i];
        return x;
    }
    void orbit(W x){put(x);put(rot(x));put(rot(rot(x)));}
    template<size_t N> std::array<W,N> key()const{
        assert(n==int(N)); std::array<W,N> z{}; int j=0;
        for(W a:row)if(a)z[j++]=a;
        return z;
    }
};
static W sum(const key12& w,int a){
    W x=0;for(;a;a&=a-1)x^=w[__builtin_ctz(a)];return x;
}
struct Count {
    long long tested=0,raw=0,unique=0,reachable=0,hit=0,primary=0;
};
// For fixed A, the column family b -> (1+rho)(A*b) mod L is
// linear. A useful solution belongs to L+Y but not L. Test the
// augmented remainders for a nonzero vector in their last six bits.
static bool finish(const key12& w,Count& cnt){
    Space S,Y;
    for(W x:w)S.put(x);
    for(int k=0;k<6;++k)Y.put(S.rem(lin(1<<k,1)));
    assert(Y.n==6);
    W tags[64]={},vec[12][12]={},work[12]={};
    int a=0;
    for(int i=0;i<63;++i)if(Y.row[i])tags[i]=W(1)<<(a++);
    Space possible;
    for(int i=0;i<12;++i)for(int j=0;j<i;++j){
        W x=w[i]&w[j];x=S.rem(x^rot(x)); W y=0;
        for(int k=62;k>=0;--k)if((x>>k)&1){x^=Y.row[k];y^=tags[k];}
        // Store the quotient residual in compressed binary coordinates.
        vec[i][j]=vec[j][i]=x;possible.put(x);
    }
    // Eliminate into coefficients of a basis of the residual space.
    // Allocate six low bits to Y, so zero residual with nonzero
    // output tag is exactly the event under test.
    a=0;
    W bits[64]={};
    for(int k=0;k<63;++k)if(possible.row[k])bits[k]=W(64)<<(a++);
    assert(a<=36);
    Space all;
    for(int i=0;i<12;++i)for(int j=0;j<i;++j){
        W x=w[i]&w[j];x=S.rem(x^rot(x)); W y=0;
        for(int k=62;k>=0;--k)if((x>>k)&1){x^=Y.row[k];y^=tags[k];}
        for(int k=62;k>=0;--k)if((x>>k)&1){x^=possible.row[k];y^=bits[k];}
        assert(!x);
        vec[i][j]=vec[j][i]=y;all.put(y);
    }
    if(all.n==possible.n)return false;
    cnt.reachable++;
    for(int t=1;t<4096;++t){
        int j=__builtin_ctz(t);
        for(int k=0;k<12;++k)work[k]^=vec[j][k];
        W piv[48]={};
        for(int k=0;k<12;++k){
            W x=work[k];
            while(x>=64){
                int b=degree(x);
                if(!piv[b]){piv[b]=x;x=0;break;}
                x^=piv[b];
            }
            if(x){
                // Validate hits against all unreduced truth bits.
                int mask=t^(t>>1);
                W m=sum(w,mask);
                for(int z=1;z<4096;++z){
                    W prod=m&sum(w,z);
                    W y=S.rem(prod^rot(prod));
                    if(y && !Y.rem(y))return true;
                }
                assert(false);
            }
        }
    }
    return false;
}

#include <map>
using K=std::array<W,21>;
using Trace=std::array<W,10>;
static std::map<K,Trace> saved;
static void handle(const K &prev,int need,W m,W n,const K& result) {
    // All predecessors and all useful plane representatives. Rotate the
    // triple to its smallest ordered pair for deduplication in the driver.
    auto p=saved.at(prev);
    p[10-need]=m;p[11-need]=n;
    std::printf("edge %d %d",need,int(std::count_if(result.begin(),result.end(),[](W w){return w!=0;})));
    for(int t=0;t<12-need;t++)std::printf(" %llx",(unsigned long long)p[t]);
    std::puts("");
}
static K label(const Space& s){
    K ans{};int j=0;assert(s.n<=21);
    for(W x:s.row)if(x)ans[j++]=x;
    return ans;
}
static Space rebuild(const K& w){Space s;for(W a:w)if(a)s.put(a);return s;}
static int remaining(const Space& s){
    Space y;
    for(int k=0;k<6;++k)y.put(s.rem(lin(1<<k,1)));
    return y.n;
}
static W calc(const K& v,int m){
    W w=0;
    for(;m;m&=m-1)w^=v[__builtin_ctz(m)];
    return w;
}
static void step(const K& w,int need,std::set<K>& out,long long& hits,long long& maxnull){
    Space L=rebuild(w),A=L;
    for(int i=0;i<6;++i)A.put(lin(1<<i,1));
    assert(A.n-L.n==need);
    W r[18][18]={},work[18]={},tags[18][18]={},y[18]={};
    for(int i=0;i<L.n;i++)for(int j=0;j<i;j++){
        W v=w[i]&w[j];v^=rot(v);
        r[j][i]=r[i][j]=A.rem(v);
        tags[j][i]=tags[i][j]=L.rem(v);
    }
    for(int it=1;it<(1<<L.n);it++){
        int sw=__builtin_ctz(it);int a=it^(it>>1);
        W piv[64]={};unsigned code[64]={},nulls[18]={};int l=0;
        W eligible=0;
        for(int i=0;i<L.n;i++){
            W v=(work[i]^=r[sw][i]);y[i]^=tags[sw][i];unsigned val=1u<<i;
            while(v){
                int h=degree(v);
                if(!piv[h]){piv[h]=v;code[h]=val;break;}
                v^=piv[h];val^=code[h];
            }
            if(!v){
                nulls[l++]=val;
                for(unsigned z=val;z;z&=z-1)eligible|=y[__builtin_ctz(z)];
            }
        }
        assert(l>=1);
        if(l<2 || !eligible)continue;
        maxnull=std::max(maxnull,(long long)l);
        // Iterate the complete kernel. The lowest two nonzero elements
        // of a plane supply one product modulo the current linear span.
        int b=0;
        for(int z=1;z<(1<<l);z++){
            b^=nulls[__builtin_ctz(z)];
            if(a>=b || (a^b)<b)continue;
            W tag=0; for(int c=b;c;c&=c-1)tag^=y[__builtin_ctz(c)];
            if(!tag)continue;
            W m=calc(w,a)&calc(w,b);
            assert(!A.rem(m^rot(m))&&L.rem(m^rot(m))==tag);
            Space next=L;next.orbit(m);
            hits++;
            assert(remaining(next)==need-2);
            auto key=label(next);
            handle(w,need,calc(w,a),calc(w,b),key);
            if(out.insert(key).second){
                auto path=saved.at(w);
                path[10-need]=calc(w,a);
                path[11-need]=calc(w,b);
                saved[key]=path;
            }
            assert(out.size()<200000);
        }
    }
}
int main(){
    assert(pow6(2,63)==1 && pow6(2,21)!=1 && pow6(2,9)!=1);
    int omega=pow6(2,21);assert(mul6(omega,omega)==(omega^1));
    std::set<int> unseen;
    for(int i=2;i<64;i++)if(i!=omega && i!=(omega^1))unseen.insert(i);
    std::set<K> lev[4];
    while(unseen.size()){
        int q=*unseen.begin();std::set<int> orb={q};bool more=true;
        while(more){
            more=false; auto earlier=orb;
            for(int j:earlier){
                orb.insert(j^1);orb.insert(pow6(j,62));orb.insert(mul6(j,j));
            }
            more=earlier.size()!=orb.size();
        }
        for(int j:orb)unseen.erase(j);
        Space X;
        for(int i=0;i<6;i++)X.put(lin(1<<i));
        W gate=lin(1)&lin(q);
        assert(rot(gate)==(lin(omega)&lin(mul6(q,omega))));
        X.orbit(gate);assert(X.n==9);
        auto b=X.key<9>();W table[512]={};
        for(int i=1;i<512;++i)table[i]=table[i&(i-1)]^b[__builtin_ctz(i)];
        std::set<key12> found;
        Count c;
        for(int i=1;i<512;i++)for(int j=i+1;j<512;j++)if((i^j)>j){
            c.tested++;Space T=X;
            T.orbit(table[i]&table[j]);
            if(T.n==12){c.raw++;found.insert(T.key<12>());}
        }
        assert(c.tested==43435);
        c.unique=found.size();
        for(const auto& w:found)if(finish(w,c)){
            c.hit++;
            K key{};std::copy(w.begin(),w.end(),key.begin());lev[0].insert(key);
        }
        for(int i=1;i<512;i++)for(int j=i+1;j<512;j++)if((i^j)>j){
            Space T=X;
            T.orbit(table[i]&table[j]);
            if(T.n==12){
                auto key=label(T);
                if(lev[0].count(key)&&!saved.count(key))
                    saved[key]=Trace{lin(1),lin(q),table[i],table[j],0,0,0,0,0,0};
            }
        }
        std::printf("%d %zu %lld %lld %lld %lld %lld\n",q,orb.size(),c.tested,c.raw,c.unique,c.reachable,c.hit);
        std::fflush(stdout);
    }
    for(int t=0;t<3;++t){
        long long hits=0,m=0;
        for(const auto& k:lev[t])step(k,6-2*t,lev[t+1],hits,m);
        std::printf("step %d %zu %lld %zu %lld\n",t+3,lev[t].size(),hits,lev[t+1].size(),m);std::fflush(stdout);
    }
    return 0;
}
