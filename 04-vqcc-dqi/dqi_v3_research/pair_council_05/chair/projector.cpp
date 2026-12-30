// SPDX-License-Identifier: Apache-2.0
// Algebraic experiment for a fixed 256-label window. The arrays here are CPU references.
#include "numerator.cpp"
namespace {
Word reduce_poly(F *t,const Word &d){
    for(int j=68;j>=35;j--)if(t[j]){
        auto table=ex+lg[t[j]];
        for(int i=0;i<35;i++)if(d[i])t[j-35+i]^=table[lg[d[i]]];
    }
    Word r;
    std::copy(t,t+35,r.x);
    return r;
}
Word mod_product(const Word &a,const Word &b,const Word &d){
    F tmp[69]{};
    for(int j=0;j<35;j++)if(a[j]){
        auto table=ex+lg[a[j]];
        for(int i=0;i<35;i++)if(b[i])tmp[i+j]^=table[lg[b[i]]];
    }
    return reduce_poly(tmp,d);
}
Word mod_square(const Word &a,const Word &d){
    F tmp[69]{};
    for(int i=0;i<35;i++)tmp[2*i]=mul(a[i],a[i]);
    return reduce_poly(tmp,d);
}
Word shift(const Word &a,const Word &d){
    Word r;
    for(int j=0;j<35;j++)r[j]=(j?a[j-1]:0)^mul(d[j],a[34]);
    return r;
}
void add_product(Word &z,F c,const Word &b){
    for(int i=0;i<35;i++)z[i]^=mul(b[i],c);
}
F traceF(F x){
    F v=0;
    for(int j=0;j<12;j++){v^=x;x=mul(x,x);}
    return v;
}
Word low_bin(const Word &d,F alpha[4][12]){
    // The mask is one at X=0, and is generally not idempotent on the padded quotient.
    Word e[4],m;m[1]=1;
    for(Word &z:e)z[0]=1;
    for(int j=0;j<12;j++){
        for(int b=0;b<4;b++)add_product(e[b],alpha[b][j],m);
        if(j!=11)m=mod_square(m,d);
    }
    return mod_product(mod_product(e[0],e[1],d),mod_product(e[2],e[3],d),d);
}
int classify(const Word &d,const Word &b,F *out,F *s,bool &fake){
    // Projective tests also reject higher rank sequences with misleading leading entries.
    Word u=shift(b,d),v=shift(u,d),w=shift(v,d);
    s[0]=b[34];s[1]=u[34];s[2]=v[34];s[3]=w[34];
    out[0]=out[1]=0;
    if(zero(b))return 0;
    F delta=mul(s[0],s[2])^mul(s[1],s[1]);
    fake=delta!=0;
    if(delta){
        F sigma=mul(s[0],s[3])^mul(s[1],s[2]),pi=mul(s[1],s[3])^mul(s[2],s[2]);
        Word check;
        add_product(check,delta,v);add_product(check,sigma,u);add_product(check,pi,b);
        if(!zero(check))return 3;
        out[0]=mul(si[delta],sigma);out[1]=mul(si[delta],pi);
        return 2;
    }
    if(!s[0])return 3;
    Word check;
    add_product(check,s[0],u);add_product(check,s[1],b);
    if(!zero(check))return 3;
    out[0]=mul(si[s[0]],s[1]);
    return 1;
}
}
extern "C" __declspec(dllexport) int project_one(int count,const F *entries,const F *dd,const F *nn,I *stat,F *output){
    init();
    F alpha[4][12]{};
    for(int j=1;j<4096;j++){
        int func=0;
        for(int bit=0;bit<12;bit++)func|=traceF(mul(F(j),F(1<<bit)))<<bit;
        for(int k=0;k<4;k++)if(func==(1<<(k+8)))alpha[k][0]=F(j);
    }
    for(int k=0;k<4;k++){
        if(!alpha[k][0])return 1;
        for(int j=1;j<12;j++)alpha[k][j]=mul(alpha[k][j-1],alpha[k][j-1]);
        for(int x=0;x<4096;x++)if(traceF(mul(alpha[k][0],F(x)))!=((x>>(k+8))&1))return 2;
    }
    for(int lane=0;lane<count;lane++,entries+=70,dd+=35,nn+=35,output+=8){
        Word d,n;
        std::copy(dd,dd+35,d.x);std::copy(nn,nn+35,n.x);
        Word t=low_bin(d,alpha),b=mod_product(t,n,d);
        stat[4]+=!same(t,mod_square(t,d));
        if(!same(b,mod_product(t,b,d)))return 3;
        bool fake=false;
        int got=classify(d,b,output,output+2,fake);
        Word ref;
        F mom[4]{},a=0,p=0;int k=0,hits=0;
        for(int j=0;j<35;j++){
            F x=entries[j];if(!x)continue;
            k++;
            if(x>=256)continue;
            F z=power(x,35),g=mul(entries[35+j],mul(z^2,z^4));
            if(hits==0)a=x;
            if(hits==1){p=mul(a,x);a^=x;}
            hits++;
            F u=g;
            for(int i=0;i<4;i++){mom[i]^=u;u=mul(u,x);}
            F c=1;
            for(int i=34;i>=0;i--){
                ref[i]^=mul(c,g);c=mul(c,x)^d[i];
            }
            if(c)return 4;
        }
        if(!same(ref,b)||!std::equal(mom,mom+4,output+2))return 5;
        if(got!=std::min(hits,3))return 6;
        if(hits<=2&&(output[0]!=a||output[1]!=p))return 7;
        stat[got]++;
        stat[5]+=(got==3&&fake);
        stat[6]+=(got==3&&!fake);
        stat[7]+=(k==35&&got==2);
        stat[8]+=(k==34&&got==1);
        stat[9]+=(k<=33);
        stat[10]+=(k==35);stat[11]+=(k==34);
        output[6]=F(got);output[7]=F(k);
    }
    return 0;
}
