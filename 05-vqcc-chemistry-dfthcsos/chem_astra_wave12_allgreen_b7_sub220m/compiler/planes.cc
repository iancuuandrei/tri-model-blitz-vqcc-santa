// SPDX-License-Identifier: Apache-2.0
// Search for a variable cover on six-word deltas. Each retained low plane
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
struct Pair { u a,b; z c,x,y; };
struct System {
    int r,n,lim; z p[512][63]{};
    z dual[512][48]{};
    mt19937_64 rng;
    z chosen[32]{};
    z table[512][32]{};
    vector<Pair> points;
    System(z seed,int m):lim(1<<m),rng(seed){
        assert(7<=m && m<=9);
        cin>>r>>n; assert(r>19 && r<64); // Wave 11. Allow small dual spaces.
        for(int i=0;i<m;i++)for(int j=0;j<r;j++)cin>>p[1<<i][j];
        for(int i=1;i<lim;i++)for(int j=0;j<r;j++){
            if(i&(i-1))p[i][j]=p[i&(i-1)][j]^p[i&-i][j];
            for(z m=p[i][j];m;m&=m-1)dual[i][__builtin_ctzll(m)]|=1ull<<j;
        }
    }
    void addrow(int d,z m){
        chosen[d]=m;
        for(int i=1;i<lim;i++){
            z row=0;
            for(z a=m;a;a&=a-1)row^=p[i][__builtin_ctzll(a)];
            table[i][d]=row;
        }
    }
    z syndrome(u i,z c){
        z x=0;
        for(;c;c&=c-1)x^=dual[i][__builtin_ctzll(c)];
        return x;
    }
    void pairs(int d){
        points.clear();
        for(int i=1;i<lim;i++)for(int j=i+1;j<lim;j++)if((i^j)>j){
            z e[48]{},basis[48]{};int m=0;
            for(int t=0;t<d;t++)for(int y:{i,j}){
                z v=table[y][t];while(v){
                    int q=__builtin_ctzll(v);
                    if(!e[q]){e[q]=v;break;}
                    v^=e[q];
                }
            }
            for(int t=0;t<n;t++)if(!e[t]){
                z c=1ull<<t;
                for(int s=t-1;s>=0;s--)if(__builtin_parityll(e[s]&c))c|=1ull<<s;
                basis[m++]=c;
            }
            assert(m<20);
            for(int t=1;t<(1<<m);t++){
                z c=0;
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
    static System s(atoi(argv[4]),argc>6?atoi(argv[6]):7);
    for(int t=0;t<trials;t++){
        for(int i=0;i<start;i++)s.addrow(i,s.rng()&((1ull<<s.r)-1));
        s.pairs(start);
        cout<<t<<" ";
        for(int i=start;i<atoi(argv[5]);i++){
            cout<<s.points.size()<<" ";
            s.improve(i,i+1<atoi(argv[5])?min(14,bits):bits);
        }
        cout<<s.points.size();
        for(auto &p:s.points)cout<<" "<<p.a<<" "<<p.b<<" "<<p.c;
        cout<<endl;
    }
    return 0;
}


