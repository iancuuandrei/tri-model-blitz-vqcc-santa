// SPDX-License-Identifier: Apache-2.0
// S-only check of the Astra/Gemini staircase. Generate mixed columns with the
// two square-root duals. Recover each group directly from its first relation.
#include "pencil.cpp"
namespace stairs {
using namespace pencil;
struct Row {
    int start=0,len=0;
    F relation[35]{};
    F leading(F y) const {F a=1;for(int j=len-1;j>=0;j--)a=mul(y,a)^relation[start+j];return a;}
};
struct Fiber {int id=0,m=0;F y=0,d[9]{},r[8]{};};
int solve(const F *s,const F *elem,const F *ix,const F *keys,F *out,I *stats) {
    Factor H;H.init_h(s);
    int k=H.k;
    std::fill(out,out+70,F(0));
    if(!k){stats[0]++;stats[44]++;stats[80]++;return 0;}
    // For j>=70 all indices used in the dual formula strictly precede j.
    F dual[2][35]{},ext[322]{};
    std::copy(s,s+70,ext);
    for(int b=0;b<2;b++){
        for(int i=0;i<35;i++)dual[b][i]=rt[s[2*i+b]];
        H.apply(dual[b]);
        for(int i=k;i<35;i++)if(dual[b][i])return 10;
    }
    int top=69,n=0,steps=0,free_mixed=0;
    Row row[8];bool live[35]{};
    F val[35]{},piv[35][35]{},history[35][35]{};
    for(int a=0;a<8;a++){
        auto &q=row[a];q.start=n;
        for(int b=0;;b++){
            if(n>k||b>35||steps>=43)return 11;
            steps++;
            int high=k-1+a+8*b;if(high>=322)return 12;
            for(int j=top+1;j<=high;j++){
                F sum=0;
                for(int l=0;l<k;l++)sum^=mul(dual[j&1][l],ext[j/2+l]);
                ext[j]=sq(sum);
            }
            top=std::max(top,high);
            F col[35]{},coeff[35]{};
            for(int u=b;;u=(u-1)&b){
                for(int j=0;j<k;j++)col[j]^=ext[j+a+b+7*u];
                if(!u)break;
            }
            F scalar=col[0];bool fresh=false;
            for(int i=0;i<k;i++)if(col[i]){
                if(live[i]){
                    F z=col[i];
                    axpy(col+i,piv[i]+i,k-i,z);
                    axpy(coeff,history[i],n,z);
                }else{
                    if(n>=k)return 13;
                    live[i]=fresh=true;F z=si[col[i]];
                    for(int t=i;t<k;t++)piv[i][t]=mul(z,col[t]);
                    for(int t=0;t<n;t++)history[i][t]=mul(z,coeff[t]);
                    history[i][n]=z;val[n++]=scalar;
                    free_mixed+=a+8*b<70;break;
                }
            }
            if(!fresh){
                q.len=b;std::copy(coeff,coeff+n,q.relation);
                break;
            }
        }
        if(a&&q.len>row[a-1].len)return 14;
        if(!q.len)break;
    }
    if(n!=k||n-free_mixed>26)return 15;
    stats[steps]++;stats[44+n-free_mixed]++;stats[80+top-69]++;
    Fiber groups[35];int count=0,total=0;
    // Scan public labels in the CPU check only. No individual suffix roots or
    // support, degrees or weights are passed in. No local gcd is needed.
    for(int id=0;id<512;id++){
        F y=keys[id];if(row[0].leading(y))continue;
        if(count>=k)return 16;
        Fiber &g=groups[count++];g.y=y;g.id=id;
        int m=1;while(m<8&&!row[m].leading(y))m++;
        g.m=m;total+=m;g.d[m]=1;
        if(m==8){g.d[1]=1;g.d[0]=y;}
        else {
            F scale=si[row[m].leading(y)];
            for(int j=0;j<m;j++)g.d[j]=mul(scale,eval(row[m].relation+row[j].start,row[j].len-1,y));
        }
        stats[340+m]++;
    }
    if(count!=row[0].len||total!=k)return 17;
    // Only the k scalars val and the relations are read from this point.
    for(int a=0;a<8&&row[a].len;a++){
        const auto &p=row[a];int d=p.len;
        F residual[35]{};std::copy(val+p.start,val+p.start+d,residual);
        int active=0;
        for(int i=0;i<count;i++){
            auto &g=groups[i];
            if(g.m>a){active++;continue;}
            for(int j=0;j<g.m;j++)g.r[a]^=mul(g.d[j],g.r[a-g.m+j]);
            F z=g.r[a];
            for(int j=0;j<d;j++){residual[j]^=z;z=mul(z,g.y);}
        }
        if(active!=d)return 18;
        for(int i=0;i<count;i++){
            auto &g=groups[i];if(g.m<=a)continue;
            F q[35]{};q[d-1]=1;
            for(int j=d-2;j>=0;j--)q[j]=p.relation[p.start+j+1]^mul(g.y,q[j+1]);
            F v=eval(q,d-1,g.y);if(!v)return 19;
            F z=0;for(int j=0;j<d;j++)z^=mul(residual[j],q[j]);
            g.r[a]=mul(z,si[v]);
        }
    }
    int offset=35-k;
    for(int i=0;i<count;i++){
        auto &g=groups[i];stats[349]+=!g.r[0];
        F num[9]{},dd[9]{},nn[9]{},pow[9]{1};
        for(int j=0;j<g.m;j++)for(int l=0;l<=j;l++)num[g.m-1-j]^=mul(g.d[g.m-l],g.r[j-l]);
        for(int j=1;j<=g.m;j++)pow[j]=mul(pow[j-1],elem[g.id*8]);
        for(int j=0;j<=g.m;j++)for(int b=j;;b=(b-1)&j){
            dd[b]^=mul(pow[j-b],g.d[j]);nn[b]^=mul(pow[j-b],num[j]);
            if(!b)break;
        }
        if(dd[g.m]!=1)return 20;
        for(int j=0;j<g.m;j++){
            if(ix[dd[j]]>=8)return 21;
            out[offset]=(g.id<<3)^ix[dd[j]];out[35+offset]=ix[nn[j]];offset++;
        }
    }
    return offset==35?0:22;
}
}
extern "C" __declspec(dllexport) int stairs7(int count,const F *s,const F *el,const F *ix,F *out,F *rev,I *hist){
    init();F key[512];
    for(int i=0;i<512;i++)key[i]=pencil::proj(el[i<<3]);
    for(int i=0;i<count;i++,s+=70,out+=70,rev+=70){
        int rc=stairs::solve(s,el,ix,key,out,hist);if(rc)return rc;
        rc=pencil::inverse(out,el,key,rev);if(rc)return 100+rc;
    }
    return 0;
}
