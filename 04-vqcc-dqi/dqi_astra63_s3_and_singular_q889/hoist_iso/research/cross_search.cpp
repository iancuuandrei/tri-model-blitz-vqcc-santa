// SPDX-License-Identifier: Apache-2.0
// Exact enumeration of a binary field tensor in an output parity frame.
// Each rank <= 2 cross matrix corresponds to one mixed product, up to its two self terms.
#include <bit>
#include <vector>
#include <array>
#include <iostream>
#include <cassert>
#include <cstdint>
#include <algorithm>
using namespace std;
using Row=uint32_t;
int mul(int a,int b,int p,int n) {
    int r=0;
    for(;b;b>>=1){ if(b&1) r^=a; a<<=1; if(a>>n)a^=p; }
    return r;
}
int rk(vector<Row> xs) {
    array<Row,32> piv={}; int ct=0;
    for (auto v:xs) while(v){
        int i=countr_zero(v);
        if(!piv[i]){piv[i]=v;++ct;break;}
        v^=piv[i];
    }
    return ct;
}
struct Mat { Row a=0,b=0,c=0,d=0; int rank=3; };
Mat factor(Row v,int n) {
    // M = a*d^T + c*b^T. Choose columns from the matrix itself.
    Mat m;
    for(int j=0;j<n;++j) {
        Row u=0;
        for(int i=0;i<n;++i) u|=((v>>(i*n+j))&1)<<i;
        if(!u) continue;
        if(!m.a)m.a=u;
        if(u!=m.a&&!m.c)m.c=u;
        if(u==m.a)m.d|=1u<<j;
        else if(u==m.c)m.b|=1u<<j;
        else if(u==(m.a^m.c)){ m.d|=1u<<j;m.b|=1u<<j; }
        else return m;
    }
    m.rank=(m.a!=0)+(m.c!=0);
    return m;
}
int main() {
    for(int n:{2,3,4}) {
        int p=n==2?7:n==3?11:19;
        int N=1<<n;
        vector<Row> slice(N);
        for(int t=0;t<N;++t)for(int i=0;i<n;++i)for(int j=0;j<n;++j)
            slice[t]|=(popcount(unsigned(t&mul(1<<i,1<<j,p,n)))&1)<<(i*n+j);
        vector<Mat> fac;
        for(int h=0;h<(1<<(n*n));++h)fac.push_back(factor(h,n));
        int best=99,frames=0,count=0;
        vector<Row> answer,cols;
        // A length n+1 distance-2 code is the parity code, up to output basis.
        // For n=2 both output components directly have matrix rank two.
        for(int mask=0;mask<(1<<N);mask+=2) {
            if(popcount(unsigned(mask))!=n)continue;
            vector<Row> w;
            for(int t=1;t<N;++t)if(mask>>t&1)w.push_back(t);
            if(rk(w)!=n)continue;
            ++frames;
            vector<Row> out;
            for(int i=0;i<n;++i){
                for(int y=1;y<N;++y){
                    int z=0;
                    for(int j=0;j<n;++j)z|=(popcount(w[j]&y)&1)<<j;
                    if(z==(1<<i))out.push_back(y);
                }
            }
            if(n!=2)out.push_back(0);
            if(n!=2)for(int j=0;j<n;++j)out.back()^=out[j];
            for(Row h=0;h<(n==2?1u:(1u<<(n*n)));++h){
                if(fac[h].rank>2)continue;
                bool ok=true;
                for(auto u:w)if(fac[slice[u]^h].rank>2){ok=false;break;}
                if(!ok)continue;
                ++count;
                vector<Row> c;
                for(auto u:w)c.push_back(slice[u]^h);
                if(n!=2)c.push_back(h);
                // Bias towards compact linear controls; rank is fixed in this search.
                int score=0;
                for(auto a:c){auto m=fac[a];score+=popcount(m.a)+popcount(m.b)+popcount(m.c)+popcount(m.d);}
                if(score<best){best=score;answer=c;cols=out;}
            }
        }
        cout<<"{\"n\":"<<n<<",\"frames\":"<<frames<<",\"solutions\":"<<count<<",\"terms\":[";
        for(unsigned j=0;j<answer.size();++j){
            auto m=fac[answer[j]]; if(j)cout<<",";
            cout<<"["<<m.a<<","<<m.b<<","<<m.c<<","<<m.d<<","<<cols[j]<<"]";
        }
        cout<<"]}\n";
    }
}
