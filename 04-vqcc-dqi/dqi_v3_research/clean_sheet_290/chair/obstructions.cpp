// SPDX-License-Identifier: Apache-2.0
// Reuse the scalar field and test entry point in a single translation unit.
#include "unit_derivative.cpp"
namespace {
bool qd_denominator(const u* s,int k) {
    if(k==0)return false;
    u q[69]{},e[70]{};
    for(int i=0;i<69;++i){
        if(!s[i])return true;
        q[i]=mul(s[i+1],inv[s[i]]);
    }
    int length=69;
    for(int step=1;step<k;++step){
        for(int i=0;i<length-1;++i)e[i]=q[i]^q[i+1]^e[i+1];
        for(int i=0;i<length-2;++i){
            if(!e[i])return true;
            q[i]=mul(q[i+1],mul(e[i+1],inv[e[i]]));
        }
        length-=2;
    }
    for(int i=0;i<length-1;++i)assert((q[i]^q[i+1]^e[i+1])==0);
    return false;
}
bool nonsingular(const u* s,int k){
    u a[35][35];
    for(int i=0;i<k;++i)for(int j=0;j<k;++j)a[i][j]=s[i+j];
    for(int j=0;j<k;++j){
        int r=k-1;while(r>=j&&!a[r][j])--r;
        if(r<j)return false;
        for(int l=j;l<k;++l)std::swap(a[j][l],a[r][l]);
        for(int i=j+1;i<k;++i){
            u z=mul(a[i][j],inv[a[j][j]]);
            for(int l=j+1;l<k;++l)a[i][l]^=mul(z,a[j][l]);
        }
    }
    return true;
}
void obstacles(const u* xs,const u* es,int k,bool audit,u* out){
    u s[70]{};
    bool collision[4]{};
    for(int i=0;i<k;++i){
        u x=xs[i],v=es[i];
        for(int j=0;j<70;++j){v=mul(v,x);s[j]^=v;}
        for(int j=0;j<i;++j){
            int d=x^xs[j];assert(d);
            collision[0]|=d<2;
            collision[1]|=d<4;
            collision[2]|=d<64;
            collision[3]|=lg[x]%63==lg[xs[j]]%63;
        }
    }
    for(int i=0;i<4;++i)out[i]=collision[i];
    out[4]=qd_denominator(s,k);
    // Keep original row indices and pivot in the smallest available row.
    // The top r x r minor is nonzero iff the first r pivots are in those rows.
    u a[35][35];bool seen[35]{};
    for(int r=0;r<k;++r)for(int j=0;j<k;++j)a[r][j]=s[r+j];
    int latest=-1,run=0,longest=0;
    for(int j=0;j<k;++j){
        int r=0;
        while(r<k&&(seen[r]||!a[r][j]))++r;
        assert(r<k);seen[r]=true;latest=std::max(latest,r);
        for(int i=0;i<k;++i)if(!seen[i]){
            u z=mul(a[i][j],inv[a[r][j]]);
            for(int l=j+1;l<k;++l)a[i][l]^=mul(z,a[r][l]);
        }
        bool fail=latest>j;
        if(audit||fail)assert(nonsingular(s,j+1)!=fail);
        out[5]|=fail;
        out[6]|=fail&&j%2==1;
        run=fail?run+1:0;
        longest=std::max(longest,run);
    }
    assert(run==0);
    out[7]=longest;
}
}
extern "C" __declspec(dllexport) void obstacle_trials(int n,const u* weights,const u* xs,const u* es,u* output){
    init();
    for(int j=0;j<n;++j)obstacles(xs+j*35,es+j*35,weights[j],j<2,output+8*j);
}
