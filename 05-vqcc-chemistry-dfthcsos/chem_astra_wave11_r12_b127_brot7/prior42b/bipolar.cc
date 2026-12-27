// SPDX-License-Identifier: Apache-2.0
// Packed two-sided restriction algorithm. Each column has a private set
// of masks for the previous fan basis and the admissible cell toggles.
#include <cstdint>
#include <array>
#include <vector>
#include <algorithm>
#include <random>
#include <cassert>
#include <cstring>
using namespace std;
using u=uint32_t;using z=uint64_t;using w=__uint128_t;
inline int lo(w a){return z(a)?__builtin_ctzll(z(a)):64+__builtin_ctzll(z(a>>64));}
inline w unpack(const z* a){return w(a[1])<<64|*a;}
inline int bit(w x){return __builtin_parityll(z(x)^z(x>>64));}
constexpr int MAX=384;
struct Mask {
    z x[6]{};
    void set(int i){x[i>>6]^=z(1)<<(i&63);}
    bool has(int i)const{return (x[i>>6]>>(i&63))&1;}
    Mask &operator^=(const Mask &o){for(int i=0;i<6;i++)x[i]^=o.x[i];return *this;}
};
struct Matrix{
    w val[15]{};
    w contract(u v)const {w x=0;for(;v;v&=v-1)x^=val[__builtin_ctz(v)];return x;}
    void apply(Mask m,const vector<Matrix>& mov){
        for(int i=0;i<6;i++)for(z a=m.x[i];a;a&=a-1){
            auto&y=mov[i*64+__builtin_ctzll(a)];
            for(int j=0;j<15;j++)val[j]^=y.val[j];
        }
    }
};
struct Span {
    w base[75]{};
    int rank=0;
    w reduce(w x)const{
        w tail=0;
        while(x){
            int j=lo(x);
            if(base[j])x^=base[j];else{tail|=w(1)<<j;x&=x-1;}
        }
        return tail;
    }
    void add(w x){while(x){int i=lo(x);if(base[i])x^=base[i];else{base[i]=x;rank++;return;}}}
};
struct Work {
    Mask b[MAX];bool has[MAX]{};int n,rank=0;
    explicit Work(int n0):n(n0){}
    bool push(Mask m){
        for(int i=0;i<6;i++){
            while(m.x[i]){
                int j=i*64+__builtin_ctzll(m.x[i]);
                if(j>=n)return false;
                if(!has[j]){has[j]=true;b[j]=m;rank++;return true;}
                m^=b[j];
            }
        }
        return true;
    }
    Mask solve(mt19937_64 &rng){
        Mask t;for(z&a:t.x)a=rng();
        for(int i=n;i<384;i++)if(t.has(i))t.set(i);
        t.set(n);
        for(int i=n-1;i>=0;i--)if(has[i]){
            z v=0;for(int a=0;a<6;a++)v^=t.x[a]&b[i].x[a];
            if(__builtin_parityll(v))t.set(i);
        }
        t.set(n);return t;
    }
    bool constrain(const vector<Matrix>&vec,u v,const Span& prev){
        Mask rows[75]{};
        for(int j=0;j<=n;j++){
            w x=vec[j].contract(v);
            if(prev.rank)x=prev.reduce(x);
            while(x){int i=lo(x);rows[i].set(j);x&=x-1;}
        }
        for(int j=0;j<75;j++)if(!prev.base[j]&&!push(rows[j]))return false;
        return true;
    }
};
// Force the same low contraction across the columns selected by each flag.
// New low dependencies are solved modulo the prefix with adaptive lookahead.
extern "C" int sieve(int b,const int* start,const z*raw,int cap,int nf,const u* flags,z seed,z* out,int* log){
    assert(b<=6&&nf<=3);
    mt19937_64 rnd(seed);
    Span prev,empty;
    for(int j=0;j<b;j++){
        int n=start[j+1]-start[j]-1;
        if(n<0||n+1>MAX)return -1;
        vector<Matrix> rows(n+1);
        for(int i=0;i<=n;i++)for(int l=0;l<15;l++)rows[i].val[l]=unpack(raw+30*(start[j]+i)+2*l);
        Work a(n);Span low;
        for(int i=0;i<nf;i++)if((flags[2*i+1]>>j)&1){
            low.add(flags[2*i]);
            if(!a.constrain(rows,flags[2*i],empty))return 0;
        }
        int d=75-prev.rank;
        int goal=2*cap;
        // A final high check can solve an entire row restriction for 15-r
        // equations instead of fixing many quotient relations independently.
        // Generate covectors in the annihilator of the previous columns.
        if(j==b-1 && d>0 && goal<75 && d<=15-low.rank){
            int checks=75-goal;
            if(checks>d)return 0;
            vector<w> orth;
            for(int i=0;i<75;i++)if(!prev.base[i]){
                w z=w(1)<<i;
                for(int l=i-1;l>=0;l--)if(bit(z&prev.base[l]))z^=w(1)<<l;
                orth.push_back(z);
            }
            Span installed;
            for(int step=0;step<checks;step++){
                int extra=a.rank+15-low.rank-n;
                if(extra>d-step+3||extra>9)return 0;
                bool ok=false;
                for(int t=0;t<(extra<=0?6:min(300,4<<extra));++t){
                    w z=0;
                    for(u m=rnd()&((1u<<d)-1);m;m&=m-1)z^=orth[__builtin_ctz(m)];
                    if(!installed.reduce(z))continue;
                    Work next=a;
                    for(int l=0;l<15;l++){
                        Mask row;
                        for(int h=0;h<=n;h++)if(bit(rows[h].val[l]&z))row.set(h);
                        if(!next.push(row))goto bad;
                    }
                    a=next;installed.add(z);ok=true;break;
                    bad:continue;
                }
                if(!ok)return 0;
            }
        } else
        while(low.rank<15&&prev.rank+15-low.rank>0&&d>0){
            if(j==b-1 && prev.rank+15-low.rank<=goal)break;
            int extra=a.rank+d-n;
            if(extra>8)break;
            int tries=extra<=0?6:min(192,2<<extra);
            bool ok=false;
            for(int it=0;it<tries;it++){
                unsigned v=rnd()&32767;
                if(!low.reduce(v))continue;
                Work next=a;
                if(!next.constrain(rows,v,prev))continue;
                a=next;low.add(v);ok=true;break;
            }
            if(!ok)break;
        }
        Mask hit=a.solve(rnd);memcpy(out+6*j,hit.x,48);
        Matrix r=rows[n];r.apply(hit,rows);
        for(w v:r.val)prev.add(v);
        log[j]=prev.rank;
        if(prev.rank>goal)return 0;
    }
    return prev.rank;
}
