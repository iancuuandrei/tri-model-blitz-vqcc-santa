// SPDX-License-Identifier: Apache-2.0
// Independent classical truth oracle for the missing exchanges. Reads S only.
// The augmented matrix, root loop and branch decisions have NO quantum cost assignment.
#include "unit_derivative.cpp"
namespace {
u exponents[36][4096];
int decode(const u* s,u* x,u* g){
    u a[35][70]{};
    for(int i=0;i<35;++i){
        for(int j=0;j<35;++j)a[i][j]=s[i+j];
        a[i][35+i]=1;
    }
    bool used[35]{};
    int row[35]{},k=0;
    for(int j=0;j<35;++j){
        int p=0;while(p<35&&(used[p]||!a[p][j]))++p;
        if(p==35)break;
        row[j]=p;used[p]=true;++k;
        u scale=inv[a[p][j]];
        for(int h=j;h<70;++h)a[p][h]=mul(a[p][h],scale);
        for(int i=0;i<35;++i)if(i!=p&&a[i][j]){
            u factor=a[i][j];
            for(int h=j;h<70;++h)a[i][h]^=mul(factor,a[p][h]);
        }
    }
    for(int j=0;j<k;++j)assert(row[j]<k);
    std::fill(x,x+35,0);std::fill(g,g+35,0);
    if(k==0){for(int i=0;i<70;++i)assert(!s[i]);return 0;}
    u D[36]{},w[35]{};
    D[k]=1;
    for(int i=0;i<k;++i){
        for(int j=0;j<k;++j){
            assert(a[row[i]][j]==(i==j));
            D[i]^=mul(a[row[i]][35+j],s[k+j]);
        }
        w[i]=a[row[i]][35+i];
    }
    for(int i=0;i<70-k;++i){
        u v=0;
        for(int j=0;j<=k;++j)v^=mul(D[j],s[i+j]);
        assert(!v);
    }
    // A dense classical root search provides sorted values, with zero padding on the left.
    u val[4096]{};
    for(int j=0;j<=k;++j)if(D[j]){
        const u* table=expv+lg[D[j]];
        for(int i=1;i<4096;++i)val[i]^=table[exponents[j][i]];
    }
    int t=35-k;
    for(int i=1;i<4096;++i)if(!val[i]){
        assert(t<35);
        u v=0;
        for(int j=k-1;j>=0;--j)v=mul(v,sq[i])^w[j];
        assert(v);
        x[t]=i;g[t]=inv[v];++t;
    }
    assert(t==35);
    return k;
}
}
extern "C" __declspec(dllexport) void from_moments(int n,const u* syn,u* x,u* g){
    init();
    for(int j=0;j<=35;++j)for(int i=1;i<4096;++i)exponents[j][i]=(j*lg[i])%4095;
    for(int i=0;i<n;++i)decode(syn+i*70,x+35*i,g+35*i);
}
