// SPDX-License-Identifier: Apache-2.0
// Direct S -> h9 via projected Hankel forms with a common rank factor.
// Classical reference, not a gate schedule. All moment indices start at zero.
#include "../../pair_council_03/chair/interval.cpp"
#include <cassert>
namespace pencil {
constexpr int N=35;
struct Word {F a[36]{};};
F eval(const F *f,int d,F x){
    F y=0;
    for(int i=d;i>=0;i--)y=mul(y,x)^f[i];
    return y;
}
F sq(F x){return mul(x,x);}
F proj(F x){return sq(sq(sq(x)))^x;}
void axpy(F *to,const F *from,int n,F w){
    if(!w)return;
    const auto t=ex+lg[w];
    for(int i=0;i<n;i++)if(from[i])to[i]^=t[lg[from[i]]];
}
// LU on the leading columns, eliminating across all 35 rows. If a column is dependent,
// the true support rank is reached. The leading k by k minor is then nonsingular.
struct Factor {
    F a[N][N]{};
    int sw[N]{},k=0;
    void init_h(const F *s){
        for(int i=0;i<N;i++)std::copy(s+i,s+i+N,a[i]);
        for(int j=0;j<N;j++){
            int b=j;while(b<N && !a[b][j])b++;
            if(b==N)break;
            sw[j]=b;
            if(b!=j)for(int c=j;c<N;c++)std::swap(a[j][c],a[b][c]);
            F inv=si[a[j][j]];
            for(int i=j+1;i<N;i++){
                F r=a[i][j]=mul(inv,a[i][j]);
                axpy(a[i]+j+1,a[j]+j+1,N-j-1,r);
            }
            k++;
        }
    }
    void apply(F *b)const{
        for(int j=0;j<k;j++){
            std::swap(b[j],b[sw[j]]);
            if(b[j])for(int i=j+1;i<N;i++)b[i]^=mul(b[j],a[i][j]);
        }
        for(int j=k-1;j>=0;j--){
            b[j]=mul(b[j],si[a[j][j]]);
            for(int i=0;i<j;i++)b[i]^=mul(a[i][j],b[j]);
        }
    }
};
int square_shift(const F *s,const Factor &H,F *u,F *v,F *target){
    // U(x)=1/sqrt(g), V(x)=sqrt(x/g) on the support. No monic global locator.
    for(int i=0;i<N;i++){u[i]=rt[s[2*i]];v[i]=rt[s[2*i+1]];}
    H.apply(u);H.apply(v);
    for(int i=H.k;i<N;i++)if(u[i]||v[i])return 1;
    F p[69];std::copy(s+1,s+70,p);
    for(int r=2;r<=8;r*=2){
        F out[69]{};
        for(int i=0;i<69;i++){
            // Known terms are copies. Only 1,3,7 products of vectors are needed.
            if(i+r<70)out[i]=s[i+r];
            else{
                F z=0;const F *a=(i&1)?v:u;
                for(int j=0;j<H.k;j++)z^=mul(a[j],p[(i>>1)+j]);
                out[i]=sq(z);
            }
        }
        std::copy(out,out+69,p);
    }
    for(int i=0;i<69;i++)target[i]=p[i]^s[i+1];
    return 0;
}
struct Ladder {
    Word w[36],piv[35],comb[35],f;
    bool used[35]{};
    int d=0;
    int build(const F *s,const Factor &H,const F *Y){
        int k=H.k,n=std::max(k,8);
        std::copy(s,s+n,w[0].a);
        // H c_i = (Y_{i+j})_j. For i+8<k the answer is the public vector e_{i+8}+e_{i+1}.
        F h[8][35]{};const int start=n-8;
        for(int i=start;i<n;i++) {
            // When k<8 or a row touches the far end, use top rank k, extending
            // the RHS by zero only if no row exchanges need later coordinates.
            if(i>=35)return 2;
            std::copy(Y+i,Y+i+35,h[i-start]);
            H.apply(h[i-start]);
            for(int j=k;j<N;j++)if(h[i-start][j])return 3;
        }
        for(d=0;d<=k;d++){
            Word row=w[d],rel;rel.a[d]=1;
            bool dependent=true;
            for(int i=0;i<k;i++)if(row.a[i]){
                if(used[i]){
                    F z=row.a[i];axpy(row.a+i,piv[i].a+i,k-i,z);
                    axpy(rel.a,comb[i].a,d,z);
                }else{
                    F z=si[row.a[i]];
                    for(int t=i;t<k;t++)piv[i].a[t]=mul(z,row.a[t]);
                    for(int t=0;t<=d;t++)comb[i].a[t]=mul(z,rel.a[t]);
                    used[i]=true;dependent=false;break;
                }
            }
            if(dependent){
                if(!d)return 4;
                for(int i=0;i<n;i++){
                    F z=0;for(int j=0;j<=d;j++)z^=mul(rel.a[j],w[j].a[i]);
                    if(z)return 5;
                }
                f=rel;return 0;
            }
            if(d==k)return 6;
            for(int i=0;i<start;i++)w[d+1].a[i]=w[d].a[i+1]^w[d].a[i+8];
            for(int i=start;i<n;i++){
                F y=0;
                for(int j=0;j<k;j++)y^=mul(h[i-start][j],w[d].a[j]);
                w[d+1].a[i]=y;
            }
        }
        return 7;
    }
    int moments(F y,F center,F *t)const{
        F q[35]{};q[d-1]=1;
        for(int j=d-2;j>=0;j--)q[j]=f.a[j+1]^mul(y,q[j+1]);
        if(f.a[0]!=mul(y,q[0]))return 8;
        F z=eval(q,d-1,y);if(!z)return 9;
        F raw[8]{};
        for(int j=0;j<d;j++)axpy(raw,w[j].a,8,mul(si[z],q[j]));
        F p[8]{1};for(int i=1;i<8;i++)p[i]=mul(p[i-1],center);
        for(int i=0;i<8;i++)for(int j=i;;j=(j-1)&i){
            t[i]^=mul(p[i-j],raw[j]);
            if(!j)break;
        }
        return 0;
    }
};
int degree(const F *a,int hi){while(hi>=0 && !a[hi])hi--;return hi;}
int divi(const F *a,int n,const F *b,int m,F *q){
    F v[9]{};std::copy(a,a+n+1,v);
    for(int i=n;i>=m;i--){
        F c=q[i-m]=mul(v[i],si[b[m]]);
        axpy(v+i-m,b,m+1,c);
    }
    return degree(v,m-1);
}
int local(const F *t,F *d,F *n){
    // L=Z^8+Z and W=L*sum g/(Z+v). W has the values g on occupied suffixes.
    F a[9]{},b[9]{},full[9]{},num[9]{};
    full[8]=full[1]=a[8]=a[1]=1;
    for(int j=0;j<8;j++)num[7-j]=t[j];
    num[0]^=t[0];
    std::copy(num,num+8,b);
    int l=8,r=degree(b,7);
    if(r<0)return -1;
    while(r>=0){
        F z=si[b[r]];
        for(int j=l;j>=r;j--)axpy(a+j-r,b,r+1,mul(z,a[j]));
        std::swap(a,b);l=r;r=degree(b,r-1);
    }
    F s=si[a[l]];for(int j=0;j<=l;j++)a[j]=mul(a[j],s);
    if(divi(full,8,a,l,d)>=0||divi(num,7,a,l,n)>=0)return -2;
    return 8-l;
}
int forward(const F *s,const F *el,const F *ix,const F *keys,F *out,F *gout,I *stats){
    Factor H;H.init_h(s);int k=H.k;stats[k]++;
    F u[35]{},v[35]{},y[69]{};
    int rc=square_shift(s,H,u,v,y);if(rc)return rc;
    // Witnesses for the separate circuit are outputs, never inputs to this reference.
    std::copy(u,u+35,gout);std::copy(v,v+35,gout+35);std::copy(y,y+69,gout+70);
    int pad=35-k,offset=pad;
    std::fill(out,out+70,F(0));
    if(!k){stats[36]++;return 0;}
    Ladder A;
    rc=A.build(s,H,y);if(rc)return rc;
    stats[36+A.d]++;
    int seen=0;bool cancel=false;
    for(int id=0;id<512;id++){
        F key=keys[id];
        if(eval(A.f.a,A.d,key))continue;
        F t[8]{},d[9]{},n[9]{};
        rc=A.moments(key,el[id<<3],t);if(rc)return rc;
        int m=local(t,d,n);
        if(m<=0||m>8||offset+m>35||d[m]!=1)return 10;
        stats[72+m]++;seen++;
        if(!t[0]){stats[81]++;cancel=true;}
        if(!id)stats[82]++;
        for(int j=0;j<m;j++){
            if(ix[d[j]]>=8)return 11;
            out[offset+j]=(id<<3)^ix[d[j]];
            out[35+offset+j]=ix[n[j]];
        }
        offset+=m;
    }
    stats[83]+=cancel;
    if(seen!=A.d||offset!=35)return 12;
    return 0;
}
int inverse(const F *in,const F *el,const F *keys,F *b){
    // Recover the 70 mixed moments in the order X^a (X^8+X)^j, a+8j ascending.
    // A group need not be split into individual points and repeated zeros require no division.
    std::fill(b,b+70,F(0));
    for(int pos=0;pos<35;){
        int id=in[pos]>>3,stop=pos+1;
        while(stop<35 && in[stop]>>3==id)stop++;
        if(stop<35 && (in[stop]>>3)<id)return 13;
        int m=stop-pos;
        F t[8]{},raw[8]{},p[8]{1};
        for(int i=0;i<8;i++){
            if(i<m)t[i]=el[in[35+stop-1-i]];
            for(int j=1;j<=std::min(i,m);j++)t[i]^=mul(el[in[stop-j]&7],t[i-j]);
            if(i)p[i]=mul(p[i-1],el[id<<3]);
            for(int j=i;;j=(j-1)&i){
                raw[i]^=mul(p[i-j],t[j]);
                if(!j)break;
            }
        }
        F power=1;
        for(int j=0;j<9;j++){
            axpy(b+8*j,raw,std::min(8,70-8*j),power);
            power=mul(power,keys[id]);
        }
        pos=stop;
    }
    return 0;
}
}
extern "C" __declspec(dllexport) int project7(int count,const F *s,const F *elem,const F *coord,F *out,F *reply,F *certificate,I *stats){
    init();F key[512]{};bool seen[4096]{};
    for(int id=0;id<512;id++){
        key[id]=pencil::proj(elem[id<<3]);
        if(seen[key[id]])return 14;
        seen[key[id]]=true;
        for(int j=1;j<8;j++)if(pencil::proj(elem[8*id+j])!=key[id])return 15;
    }
    for(int lane=0;lane<count;lane++,s+=70,out+=70,reply+=70,certificate+=139){
        int e=pencil::forward(s,elem,coord,key,out,certificate,stats);
        if(e)return e;
        e=pencil::inverse(out,elem,key,reply);
        if(e)return e;
    }
    return 0;
}


extern "C" __declspec(dllexport) int after7(int count,const F *in,const F *elem,F *out){
    init();F key[512]{};
    for(int id=0;id<512;id++)key[id]=pencil::proj(elem[id<<3]);
    for(int k=0;k<count;k++,in+=70,out+=70){
        int rc=pencil::inverse(in,elem,key,out);
        if(rc)return rc;
    }
    return 0;
}
