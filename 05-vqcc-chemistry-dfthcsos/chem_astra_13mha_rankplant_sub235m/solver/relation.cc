// SPDX-License-Identifier: Apache-2.0
// Search for a 192-feature cover of 151 bank rows. Each retained low plane
// contributes weight to a Walsh spectrum at its two syndromes and their XOR.
#include <cstdint>
#include <bit>
#include <algorithm>
#include <vector>
#include <array>
#include <random>
#include <iostream>
#include <cassert>
#include <numeric>
using namespace std;
using u=uint32_t;
using z=uint64_t;
struct Pair { u a,b,c; z x,y; };
struct System {
    int r,nout; u p[128][63]{};
    z dual[128][30]{};
    mt19937_64 rng;
    z chosen[32]{};
    u table[128][32]{};
    vector<Pair> points;
    System(z seed,int n=30):nout(n),rng(seed){
        assert(n>=24 && n<=30);
        cin>>r; assert(r>32 && r<64);
        for(int i=0;i<7;i++)for(int j=0;j<r;j++)cin>>p[1<<i][j];
        for(int i=1;i<128;i++)for(int j=0;j<r;j++){
            if(i&(i-1))p[i][j]=p[i&(i-1)][j]^p[i&-i][j];
            for(u m=p[i][j];m;m&=m-1)dual[i][__builtin_ctz(m)]|=1ull<<j;
        }
    }
    void addrow(int d,z m){
        chosen[d]=m;
        for(int i=1;i<128;i++){
            u row=0;
            for(z a=m;a;a&=a-1)row^=p[i][__builtin_ctzll(a)];
            table[i][d]=row;
        }
    }
    z syndrome(u i,u c){
        z x=0;
        for(;c;c&=c-1)x^=dual[i][__builtin_ctz(c)];
        return x;
    }
    void pairs(int d){
        points.clear();
        for(int i=1;i<128;i++)for(int j=i+1;j<128;j++)if((i^j)>j){
            u e[30]{},basis[30]{};int m=0;
            for(int t=0;t<d;t++)for(int y:{i,j}){
                u v=table[y][t];while(v){
                    int q=__builtin_ctz(v);
                    if(!e[q]){e[q]=v;break;}
                    v^=e[q];
                }
            }
            for(int t=0;t<nout;t++)if(!e[t]){
                u c=1u<<t;
                for(int s=t-1;s>=0;s--)if(__builtin_parity(e[s]&c))c|=1u<<s;
                basis[m++]=c;
            }
            assert(m<20);
            for(int t=1;t<(1<<m);t++){
                u c=0;
                for(int s=t;s;s&=s-1)c^=basis[__builtin_ctz(s)];
                points.push_back({u(i),u(j),c,syndrome(i,c),syndrome(j,c)});
            }
        }
    }
    void improve(int d,int bits){
        z v[32]{},B[64]{};
        auto insert=[&](z x){
            while(x){
                int j=__builtin_ctzll(x);
                if(!B[j]){B[j]=x;return true;}
                x^=B[j];
            }
            return false;
        };
        for(int i=0;i<d;i++)assert(insert(chosen[i]));
        for(int i=0;i<bits;i++){
            do{v[i]=rng()&((1ull<<r)-1);}while(!insert(v[i]));
        }
        auto proj=[&](z x){u a=0;for(int i=0;i<bits;i++)a|=__builtin_parityll(x&v[i])<<i;return a;};
        int n=1<<bits;
        vector<int> h(n,0);
        for(auto&f:points){
            int a=proj(f.x),b=proj(f.y);
            h[a]++;h[b]++;h[a^b]++;
        }
        for(int k=1;k<n;k*=2){
            for(int j=0;j<n;j+=k+k)for(int i=j;i<j+k;i++){
                int a=h[i],b=h[i+k];h[i]=a+b;h[i+k]=a-b;
            }
        }
        int best=1;
        for(int j=2;j<n;j++)if(h[j]>h[best])best=j;
        z m=0;
        for(int y=best;y;y&=y-1)m^=v[__builtin_ctz(y)];
        addrow(d,m);
        int score=(h[best]+int(points.size()))/4;
        erase_if(points,[&](auto&f){return __builtin_parityll(f.x&m)||__builtin_parityll(f.y&m);});
        assert(int(points.size())==score);
    }
};
int main(int argc,char**argv){
    int trials=atoi(argv[1]);int bits=atoi(argv[2]);int start=atoi(argv[3]);
    int goal=argc>6?atoi(argv[6]):18;
    System s(atoi(argv[4]),argc>5?atoi(argv[5]):30);
    for(int t=0;t<trials;t++){
        for(int i=0;i<start;i++)s.addrow(i,s.rng()&((1ull<<s.r)-1));
        s.pairs(start);
        cout<<t<<" ";
        for(int i=start;i<goal;i++){
            cout<<s.points.size()<<" ";
            s.improve(i,i<goal-1?min(16,bits):bits);
        }
        cout<<s.points.size();
        for(auto &p:s.points)cout<<" "<<p.a<<" "<<p.b<<" "<<p.c;
        cout<<endl;
    }
}
