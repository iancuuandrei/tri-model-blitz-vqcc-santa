// SPDX-License-Identifier: Apache-2.0
// Local polynomial value oracle. Handles the fixed structured DQI data only.
// No verifier dependency. No claim that intermediate arrays are quantum workspace.
#include "../../pair_council_03/chair/locator.cpp"
namespace {
constexpr int N=35;
struct Word {F x[N]{}; F& operator[](int i){return x[i];} F operator[](int i)const{return x[i];}};
bool same(const Word &u,const Word &v){return std::equal(u.x,u.x+N,v.x);}
bool zero(const Word &u){return same(u,Word{});}
F power(F a,int i){return i==0?1:a?ex[(lg[a]*i)%4095]:0;}
Word times(const Word &a,const Word &b,F c){
    F tmp[2*N]{};
    for(int i=0;i<N;i++) if(a[i]){
        const F *table=ex+lg[a[i]];
        for(int j=0;j<N;j++) if(b[j])tmp[i+j]^=table[lg[b[j]]];
    }
    Word r;
    for(int i=0;i<N;i++)r[i]=tmp[i]^mul(c,tmp[N+i]);
    return r;
}
Word phi(const Word &a,F c,int j){
    Word r;for(int i=0;i<N;i++)r[i]=mul(a[i],power(c,(117*i*j)%4095));return r;
}
// Returns a product of the 34 nonidentity Frobenius conjugates.
Word adj(const Word &a,F c){
    Word y=a;
    for(int j=1;j<=8;j*=2)y=times(y,phi(y,c,j),c);
    y=times(y,phi(a,c,16),c);
    y=times(y,phi(y,c,17),c);
    return phi(y,c,1);
}
bool reciprocal(const Word &a,F c,Word &out,F &norm){
    Word b=adj(a,c);F high=0;
    for(int j=1;j<N;++j)high^=mul(a[j],b[N-j]);
    norm=mul(a[0],b[0])^mul(c,high);
    if(!norm)return false;
    for(int j=0;j<N;++j)out[j]=mul(si[norm],b[j]);
    Word one;one[0]=1;
    return same(times(a,out,c),one);
}
int rank_map(const Word &U,const Word &V,Word &recovered){
    // Use the two multiplication operators. No Hankel entries copied from S.
    F a[N][N+1]{};
    for(int j=0;j<N;j++) for(int i=0;i<N;i++){
        int col=N-1-j, k=i-col;if(k<0)k+=N;
        a[i][j]=(i>=col)?(U[k]^V[k]):(mul(2,U[k])^mul(4,V[k]));
    }
    for(int i=0;i<N;i++)a[i][N]=mul(2,U[i])^mul(4,V[i]);
    // Rightmost k columns are independent. Set the other 35-k unknowns to zero.
    int z=0;
    for(int j=0;j<N;j++){
        int p=z;while(p<N && !a[p][j])p++;
        if(p==N)break;
        if(p!=z)for(int i=j;i<=N;i++)std::swap(a[p][i],a[z][i]);
        const F c=si[a[z][j]];
        for(int i=j;i<=N;i++)a[z][i]=mul(c,a[z][i]);
        for(int k=z+1;k<N;k++)if(a[k][j]){
            const F u=a[k][j];
            for(int i=j;i<=N;i++)a[k][i]^=mul(u,a[z][i]);
        }
        z++;
    }
    for(int i=z;i<N;i++)for(int j=z;j<=N;j++)if(a[i][j])return -1;
    recovered=Word{};
    for(int j=z-1;j>=0;j--){
        F v=a[j][N];
        for(int h=j+1;h<z;h++)v^=mul(a[j][h],recovered[N-1-h]);
        recovered[N-1-j]=v;
    }
    return z;
}
bool backward(const Word &d,const Word &u,Word &v,F &normB){
    Word p=d,q=d,inv;p[0]^=2;q[0]^=4;
    if(!reciprocal(q,4,inv,normB))return false;
    v=times(times(p,u,2),inv,4);
    return true;
}
}
extern "C" __declspec(dllexport) int anchor_trial(int count,const F *entries,const F *ss,const F *dd,
                F *savedU,F *savedV,F *restored,F *norms,I *stats){
    init();
    for(F c:{F(2),F(4)}){
        F eta=power(c,117);
        if(power(eta,35)!=1||power(eta,5)==1||power(eta,7)==1)return 1;
        for(int x=0;x<4096;x++)if(power(F(x),35)==c)return 2;
    }
    for(int n=0;n<count;n++,entries+=70,ss+=70,dd+=35,savedU+=35,savedV+=35,restored+=70,norms+=2){
        stats[14]=n;
        Word u,v,d,p,q,P,Q;
        int k=0;
        for(int j=0;j<N;j++){
            d[j]=dd[j];p[j]=q[j]=d[j];
            u[34-j]=ss[35+j]^mul(4,ss[j]);v[34-j]=ss[35+j]^mul(2,ss[j]);
            k+=(entries[j]!=0);savedU[j]=u[34-j];savedV[j]=v[34-j];
        }
        p[0]^=2;q[0]^=4;
        if(zero(p)||zero(q))return 3;
        if((k==0)!=zero(u)||(k==0)!=zero(v))return 4;
        P=times(p,u,2);Q=times(q,v,4);
        if(!same(P,Q))return 5;
        Word calc;
        if(!backward(d,u,calc,norms[1])||!same(calc,v))return 6;
        // Construct all 70 words from D and U alone.
        for(int j=0;j<N;j++){
            F z=mul(u[34-j]^calc[34-j],si[6]);
            restored[j]=z;restored[35+j]=u[34-j]^mul(4,z);
        }
        if(!std::equal(restored,restored+70,ss))return 7;
        Word pi;
        if(!reciprocal(p,2,pi,norms[0])||!same(times(Q,pi,2),u))return 8;
        Word candidate;
        if(rank_map(u,v,candidate)!=k || !same(candidate,d))return 9;
        F na=1,nb=1;
        Word wu,wv;
        for(int i=0;i<N;i++){
            F x=entries[i],g=entries[35+i],a=power(x,35)^2,b=power(x,35)^4;
            na=mul(na,a);nb=mul(nb,b);
            for(int j=0;j<N;j++){
                wu[34-j]^=mul(g,b);wv[34-j]^=mul(g,a);g=mul(g,x);
            }
        }
        if(na!=norms[0]||nb!=norms[1])return 10;
        if(!same(wu,u)||!same(wv,v))return 11;
        stats[0]++;stats[1]+=(k==0);stats[2]+=(k<35);stats[3]+=(k==35);
        stats[4]+=(u[0]==0&&k>0);stats[5]+=(v[0]==0&&k>0);
        stats[6]+=(!ss[0]&&k>0);stats[7]+=(!ss[34]&&k>0);
    }
    return 0;
}


extern "C" __declspec(dllexport) int fromU(int count,const F *dd,const F *uu,F *ss){
    init();
    for(int i=0;i<count;i++,dd+=35,uu+=35,ss+=70){
        Word d,u,v;F norm;
        for(int j=0;j<N;j++){d[j]=dd[j];u[34-j]=uu[j];}
        if(!backward(d,u,v,norm))return 1;
        for(int j=0;j<N;j++){
            ss[j]=mul(u[34-j]^v[34-j],si[6]);ss[j+N]=u[34-j]^mul(4,ss[j]);
        }
    }
    return 0;
}
extern "C" __declspec(dllexport) int toU(int count,const F *ss,F *dd,F *uu){
    init();
    for(int i=0;i<count;i++,ss+=70,dd+=35,uu+=35){
        Word u,v,d;
        for(int j=0;j<N;j++){
            uu[j]=u[34-j]=ss[35+j]^mul(4,ss[j]);
            v[34-j]=ss[35+j]^mul(2,ss[j]);
        }
        if(rank_map(u,v,d)<0)return 1;
        std::copy(d.x,d.x+N,dd);
    }
    return 0;
}
