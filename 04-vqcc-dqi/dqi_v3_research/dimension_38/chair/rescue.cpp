// SPDX-License-Identifier: Apache-2.0
#include "rescue.h"
#include <vector>
#include <array>
#include <numeric>
#include <cassert>
namespace r38 {
namespace par {
using I=unsigned;
constexpr int MAXD=9, N=1<<MAXD;
inline int bit(I x){return std::popcount(x)&1;}
struct Axis{
    U original[16]{},pivot[64]{};
    I rep[64]{},coeff[16]{};int d=0;
    void put(U u,int i){
        U v=u;I c=0;
        while(v){
            int p=std::countr_zero(v);
            if(!pivot[p]){
                pivot[p]=v;original[d]=u;rep[p]=c^(1u<<d);
                c=1u<<d++;break;
            }
            c^=rep[p];v^=pivot[p];
        }
        coeff[i]=c;
    }
    U expand(I u)const{
        U v=0;
        for(;u;u&=u-1)v^=original[std::countr_zero(u)];
        return v;
    }
};
struct Mat{
    I v[MAXD]{};
    void add(I u,I w){
        for(;u;u&=u-1)v[std::countr_zero(u)]^=w;
    }
    int rank(int a)const{
        I p[MAXD]{};int d=0;
        for(int i=0;i<a;++i){
            I t=v[i];
            while(t){
                I& b=p[std::countr_zero(t)];
                if(!b){b=t;++d;break;}
                t^=b;
            }
        }
        return d;
    }
};
void transform(int* v,int n){
    for(int h=1;h<n;h*=2)for(int j=0;j<n;j+=2*h)
        for(int i=j;i<j+h;++i){int u=v[i],w=v[i+h];v[i]=u+w;v[i+h]=u-w;}
}
#include "four_space.inc"
struct Complete{};
struct Budget{};
struct Lift{
    Axis ax[3];
    int k,r,a,b,d,n,H,z,x,y;
    Term* out; Proof38& tr;
    long long fuel;
    Mat tab[N]{};
    int rho[N]{},low[N]{},w[N]{},lo[N]{},hi[N]{},cap[N]{},cols[16]{};
    int len=0,nout=0;
    bool parityOK=false,profileOK=false;
    Lift(const Term* t,int size,int bound,Term* ans,int mode,Proof38& ev,long long work)
        :k(size),r(bound),z(mode),x((mode+1)%3),y((mode+2)%3),out(ans),tr(ev),fuel(work){
        for(int i=0;i<k;++i)for(int q=0;q<3;++q)ax[q].put(t[i].m[q],i);
        if(ax[x].d>ax[y].d)std::swap(x,y);
        a=ax[x].d;b=ax[y].d;d=ax[z].d;n=1<<d;H=n>>1;
    }
    bool ready()const{return a<=MAXD&&b<=MAXD&&d<=MAXD&&d>0&&a>0;}
    void build(){
        for(int m=1;m<n;++m){
            for(int i=0;i<k;++i)if(bit(m&ax[z].coeff[i]))tab[m].add(ax[x].coeff[i],ax[y].coeff[i]);
            rho[m]=tab[m].rank(a);
        }
    }
    void cost(long long v=1){tr.tested+=v;if((fuel-=v)<0)throw Budget{};}
    // A lower bound adjusted to the parity of the total of all factor columns.
    bool screen(int s,int& extra){
        int vals[N],sum=0;vals[0]=0;
        for(int m=1;m<n;++m){
            low[m]=rho[m]+((rho[m]^bit(m&s))&1);
            if(low[m]>r)return false;
            vals[m]=low[m];sum+=low[m];
        }
        extra=r*H-sum;
        if(extra<0||(extra&1))return false;
        transform(vals,n);
        int required=0;cap[n-1]=0;
        for(int u=n-1;u>0;--u){
            int upper=extra-vals[u];
            if(upper<0)return false;
            hi[u]=std::min(r,upper/H);
            lo[u]=std::max(0,(-vals[u]-extra+H-1)/H);
            if(lo[u]>hi[u])return false;
            required+=lo[u];cap[u-1]=cap[u]+hi[u]-lo[u];
        }
        if(required>r||required+cap[0]<r)return false;
        // e=w-low >= 0. For two present columns u,v apply the nonnegative
        // character polynomial (1+chi_u)(1+chi_v) to e. Each neighbor
        // capacity is an upper bound even when a column occurs repeatedly.
        if(extra<2*H && n<=256){
            bool changed;
            int viable=required+cap[0];
            do{
                changed=false;
                for(int u=1;u<n;++u)if(hi[u]){
                    int fit=hi[u];
                    for(int v=1;v<n && fit<r;++v)if(v!=u&&hi[v]&&
                        2*H+vals[u]+vals[v]+vals[u^v]<=extra)fit+=hi[v];
                    if(fit>=r)continue;
                    if(lo[u])return false;
                    viable-=hi[u];hi[u]=0;changed=true;
                    if(viable<r)return false;
                }
            }while(changed);
            for(int u=n-1;u>0;--u)cap[u-1]=cap[u]+hi[u]-lo[u];
        }
        return true;
    }
    struct P{I l,h;};
    bool atom(int u,I l,I h,const std::vector<int>& rows){
        for(int m:rows){
            cost();
            Mat tmp=tab[m];tmp.add(l,h);
            if(tmp.rank(a)>=w[m])return false;
        }
        (void)u;
        return true;
    }
    // Try all possibilities for a single column whose other two factors
    // are constrained by one or more currently saturated slices.
    void dfs(int left){
        ++tr.nodes;
        if(!left){
            for(int m=1;m<n;++m)assert(tab[m].rank(a)==0);
            throw Complete{};
        }
        int j=0,score=-1000000;
        for(int i=0;i<left;++i){
            int c=0,best=20;
            for(int m=1;m<n;++m)if(bit(m&cols[i])&&rho[m]==w[m]){
                ++c;best=std::min(best,rho[m]);
            }
            if(c-1024*best>score){j=i;score=c-1024*best;}
        }
        std::swap(cols[j],cols[left-1]);
        int u=cols[left-1];
        std::vector<int> active,constrained;
        for(int m=1;m<n;++m)if(bit(m&u)){
            assert(rho[m]<=w[m]&&w[m]>0);
            active.push_back(m);
            if(w[m]-rho[m]<2)constrained.push_back(m);
        }
        std::sort(constrained.begin(),constrained.end(),[&](int i,int j2){
            return std::pair(w[i]-rho[i],rho[i])<std::pair(w[j2]-rho[j2],rho[j2]);});
        auto take=[&](I l,I h){
            cost();
            if(!atom(u,l,h,constrained))return;
            if(l){
                Term& t=out[nout++];
                t.m[x]=ax[x].expand(l);t.m[y]=ax[y].expand(h);t.m[z]=ax[z].expand(u);
            }
            for(int m:active){
                tab[m].add(l,h);--w[m];rho[m]=tab[m].rank(a);
                assert(rho[m]<=w[m]);
            }
            dfs(left-1);
            for(int m:active){tab[m].add(l,h);++w[m];rho[m]=tab[m].rank(a);}
            if(l)--nout;
        };
        // Include a zero matrix to allow padding any shorter rank up to r.
        if(constrained.empty()||rho[constrained.front()]<w[constrained.front()])take(0,0);
        std::vector<I> L{0},R{0};
        auto grow=[](std::vector<I>& dst,Space& sp,I w){
            if(!sp.put(w))return;
            int k=int(dst.size());for(int i=0;i<k;++i)dst.push_back(dst[i]^w);
        };
        Space lsp,rsp;
        if(!constrained.empty()&&rho[constrained.front()]==w[constrained.front()]){
            const Mat& M=tab[constrained.front()];
            for(int i=0;i<a;++i)grow(R,rsp,M.v[i]);
            for(int i=0;i<b;++i){
                I col=0;for(int j2=0;j2<a;++j2)col|=((M.v[j2]>>i)&1u)<<j2;
                grow(L,lsp,col);
            }
        }else{
            for(int i=0;i<a;++i)grow(L,lsp,1u<<i);
            for(int i=0;i<b;++i)grow(R,rsp,1u<<i);
        }
        for(I l:L)if(l)for(I h:R)if(h)take(l,h);
        std::swap(cols[j],cols[left-1]);
    }
    void exact(){
        ++tr.profiles;profileOK=true;
        dfs(r);
    }
    void from_low(int start,int left){
        if(!left){
            cost(n);
            int vals[N];std::copy_n(low,n,vals);transform(vals,n);
            len=0;
            for(int u=1;u<n;++u){
                if(vals[u]>0||vals[u]%H)return;
                for(int j=0;j<-vals[u]/H;++j){if(len==r)return;cols[len++]=u;}
            }
            if(len!=r)return;
            std::copy_n(low,n,w);exact();return;
        }
        for(int m=start;m<n;++m)if(low[m]+2<=r){
            low[m]+=2;from_low(m,left-1);low[m]-=2;
        }
    }
    void from_cols(int start,int rem,int parity){
        if(rem==1){
            if(parity>=start && hi[parity]>lo[parity]){
                cols[len++]=parity;from_cols(parity+1,0,0);--len;
            }
            return;
        }
        if(!rem){
            cost();if(parity)return;
            cost(n);
            int vals[N]{};
            for(int j=0;j<r;++j)++vals[cols[j]];
            transform(vals,n);
            for(int m=1;m<n;++m){
                w[m]=(r-vals[m])/2;
                if(w[m]<low[m])return;
            }
            exact();return;
        }
        for(int u=start;u<n&&cap[u-1]>=rem;++u)if(hi[u]>lo[u]){
            cost();
            int lim=std::min(hi[u]-lo[u],rem);
            for(int j=1;j<=lim;++j){
                cols[len++]=u;from_cols(u+1,rem-j,parity^((j&1)?u:0));
            }
            len-=lim;
        }
    }
    bool decide(bool quick){
        // A binary code of length <=13, dimension 6, distance >=5 has
        // minimum 5 or 6 by averaging. Puncturing on a minimum support
        // gives length <=8, dimension 5 and distance >=3, impossible.
        if(d==6&&r<=13&&*std::min_element(rho+1,rho+n)>=5){
            tr.route=9;return true;
        }
        if(a==4&&b==4&&d==4&&r<9&&*std::min_element(rho+1,rho+n)==4){
            tr.route=2;return true;
        }
        for(int s=0;s<n;++s){
            int extra;
            if(!screen(s,extra))continue;
            parityOK=true;if(quick)return false;
            if(extra<=6){from_low(1,extra/2);continue;}
            int q=s;len=0;
            for(int u=1;u<n;++u)for(int j=0;j<lo[u];++j){cols[len++]=u;q^=u;}
            from_cols(1,r-len,q);
        }
        tr.route=(!parityOK?1:!profileOK?3:4);
        return true;
    }
};
}

namespace par {
// A rank-one slice b*c can be killed by quotienting either factor.
// The resulting tensor has a zero contraction in mode z. In any competing
// decomposition choose an active z-column of the original slice and project
// z onto the contraction's kernel along it. At least one product disappears.
bool quotient(const Term* in,int k,int r,Proof38& tr,long long cap){
    for(int z=0;z<3;++z){
        Term unused[16]{};
        Lift src(in,k,r,unused,z,tr,0);
        if(!src.ready())continue;
        src.build();
        for(int m=1;m<src.n;++m)if(src.rho[m]==1){
            auto& mat=src.tab[m];I cy=0,cx=0;
            for(int i=0;i<src.a;++i)if(mat.v[i]){cx|=1u<<i;cy=mat.v[i];}
            for(auto [q,v]:{std::pair(src.x,src.ax[src.x].expand(cx)),std::pair(src.y,src.ax[src.y].expand(cy))}){
                assert(v);Term alt[16]{};int n=0;
                for(int i=0;i<k;++i){
                    Term t=in[i];
                    if(t.m[q]&(v&-v))t.m[q]^=v;
                    if(t.m[q])alt[n++]=t;
                }
                if(n<r)continue;
                for(int t=0;t<3;++t){
                    Lift sub(alt,n,r-1,unused,t,tr,cap);
                    if(!sub.ready())continue;
                    sub.build();
                    if(sub.decide(true)){tr.projected=1;tr.mode=t;return true;}
                }
            }
        }
    }
    return false;
}
}
int rescue38(const Term* in,int k,Term* out,Proof38& tr,long long cap,bool project){
    tr={};if(!in||!out||k<1||k>14)return UNKNOWN;
    for(int i=0;i<k;++i)for(auto x:in[i].m)if(!x)return UNKNOWN;
    for(int q=0;q<3;++q){
        par::Lift run(in,k,k-1,out,q,tr,cap);
        if(!run.ready())return UNKNOWN;
        run.build();
        if(run.decide(true)){tr.mode=q;return PROVED;}
    }
    if(project&&k>2&&par::quotient(in,k,k-1,tr,cap))return PROVED;
    if(cap<=0)return UNKNOWN;
    if(cap>=1000000){
        par::Four four(in,k,out,tr,cap);
        int n=four.solve();
        if(n!=UNKNOWN)return n;
    }
    Profile p(in,k);
    std::array<int,3>order={0,1,2};
    std::sort(order.begin(),order.end(),[&](int i,int j){return p.r[i]<p.r[j];});
    for(int q:order){
        par::Lift run(in,k,k-1,out,q,tr,cap);
        run.build();tr.mode=q;
        try{
            if(run.decide(false))return PROVED;
        }catch(const par::Budget&){continue;}
        catch(const par::Complete&){
            tr.route=5;assert(run.nout<k&&same(in,k,out,run.nout));return run.nout;
        }
    }
    tr.mode=-1;tr.route=0;return UNKNOWN;
}
int cascade38(const Term* in,int k,Term* out,Proof38& ev,long long cap){
    Term core[16],paid[16];int n=k,paidn=0;
    std::copy_n(in,k,core);
    while(n){
        unsigned single[3]{};
        for(int q=0;q<3;++q){
            U cols[64]{};unsigned idx[64]{},used=0;
            for(int i=0;i<n;++i){
                U x=core[i].m[q];unsigned m=1u<<i;
                while(x){
                    int j=std::countr_zero(x);
                    if(!cols[j]){cols[j]=x;idx[j]=m;break;}
                    x^=cols[j];m^=idx[j];
                }
                if(!x)used|=m;
            }
            single[q]=((1u<<n)-1)^used;
        }
        auto [p,q,r]=single;
        unsigned iso=(p&q)|(q&r)|(r&p);if(!iso)break;
        int j=0;for(int i=0;i<n;++i){
            if(iso>>i&1)paid[paidn++]=core[i];else core[j++]=core[i];
        }
        n=j;
    }
    if(!n){ev={};ev.route=6;return PROVED;}
    int m=rescue38(core,n,out,ev,cap);
    if(m>=0){
        for(int j=0;j<paidn;++j)out[m++]=paid[j];
        assert(m<k&&same(in,k,out,m));
    }
    return m;
}
int combined38(const Term* in,int k,Term* out,Trace& front,Proof38& proof,long long perAxis){
    proof={};
    int a=solve38(in,k,out,front,98);
    if(a!=UNKNOWN)return a;
    return cascade38(in,k,out,proof,perAxis);
}
}
