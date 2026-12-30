// Independent integer-only validation of reciprocal digit decisions and phase.
// Compile using g++ -O3 -std=c++17. No floating point decisions.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cassert>
#include <array>
#include <map>
#include <algorithm>
using u64=uint64_t;
using i64=int64_t;
using u128=__uint128_t;
inline int thr(int c,int a){
    u64 t=(c<<15)-a;
    u128 n=u128(c)*c*c*c<<30;
    return int((n+t*t-1)/(t*t));
}
inline int wrap(int z,int bits){int b=1<<(bits-1);return ((z+b)&(2*b-1))-b;}
inline int bit(int x,int i){return (x>>i)&1;}
int parity(int y,int m,bool last){
    int a=m&1;
    for(int i=0;i<6;++i){
        int w=y>>(4*i);
        if(bit(m,1+2*i))a^=last?(bit(w,0)^bit(w,3)):(bit(w,1)^bit(w,2));
        if(bit(m,2+2*i))a^=bit(w,1)^bit(w,3);
    }
    return a;
}
int main(int argc,char **argv){
    assert(argc==4);
    FILE *f=fopen(argv[1],"rb"),*ref=fopen(argv[2],"rb"),*results=fopen(argv[3],"wb");
    assert(f&&ref&&results);
    i64 adj[33];assert(fread(adj,8,33,f)==33);fclose(f);
    int sx[4]={0,4194301,1527887,1600561},off[4]={0,7,4,3};
    int hi[20]={},lo[20]={};int rare=0;
    int64_t minimum=INT64_MAX;int worst=0, angle_fail=0, level=0;
    int ymin=1<<27,ymax=0,pmin=1<<24,pmax=-(1<<24),dmin=pmin,dmax=pmax;
    int phase11=0;
    std::map<u64,int> sep1,sep2,sep3,sep4;
    int lowconf=0,postconf=0,highconf=0,revconf=0;
    auto test=[](auto& tb,u64 key,int v,int& bad){
        auto pair=tb.emplace(key,v);
        if(!pair.second&&pair.first->second!=v)++bad;
    };
    for(int x=1;x<=3133452;++x){
        int n=x,k=0;while(n<(1<<20)){n<<=2;k++;}
        if(x<4){n=sx[x];k=8;}
        int q=32;
        for(int j=4;j>=0;--j){int a=(q|(1<<j))<<5;if(a*a<=n)q|=1<<j;}
        int d=q*2+1,c=d<<4;
        int R=n-c*c,A=0,D=0;
        for(int j=0;j<20;++j){
            int neg=R<0;
            if(!j)D=-(1-neg)*(1<<20);else D+=neg<<(20-j);
            int next=A+(1-2*neg)*(1<<(19-j));
            R-=thr(c,next)-thr(c,A);
            A=next;
            lo[j]=std::min(lo[j],R);hi[j]=std::max(hi[j],R);
        }
        D+=int(R<0);
        assert(R==0||R==-1);
        assert(D==-A-(R>=0));
        assert(thr(c,-D-1)<=n&&n<thr(c,-D));
        dmin=std::min(dmin,D);dmax=std::max(dmax,D);
        rare+=(D<-(1<<19)||D>=(1<<19));
        int code=k==9?3:k==8?1:0;
        D^=code;
        int V=D*2,P=-(D<0)*(1<<20),save=0;
        for(int i=12;i>=-7;--i){
            int neg=V<0,T;
            if(i>=0)T=d<<(i+1);
            else if(i==-1)T=2*((d>>1)+neg);
            else if(i==-2){T=2*((d>>2)+bit(d,1));save=neg;}
            else{
                int a=-i-1;
                T=(d>>a)+bit(d,neg?a-1:a-2);
                if(i==-3)V+=save^(q&1);
            }
            V=wrap(V-(1-2*neg)*T, std::min(21,9+i));
            P+=(V>=0)<<(7+i);
        }
        pmin=std::min(pmin,P);pmax=std::max(pmax,P);
        int v=(1<<27)+2*P;
        int h=v/(2*d);v-=(2*h+1)*d;
        int Y=2*h+(v>=0),refsign=0;
        for(int i=1;i<=5;++i){
            int neg=v<0,tail=i==5;
            if(i==2)refsign=neg;
            int b=i==1?neg:i==2?1-neg:i==3?(refsign==neg?bit(d,i-2):bit(d,i-1)):i==4?bit(d,3):bit(d,5);
            v=wrap(v-(1-2*neg)*(((d>>(i+tail))+b)<<tail),8-i);
            Y=Y*2+(v>=0);
        }
        ymin=std::min(ymin,Y);ymax=std::max(ymax,Y);
        assert(Y>=1<<25&&Y<1<<26);
        u64 w=u64(Y)<<k;
        for(int j=0;j<10&&k>j;++j)w|=u64(bit(Y,(j&~3)+((j-k)&3)))<<j;
        for(int i=0;i<=1;++i)if(((k+3-i)>>2)==3)
            for(int j:{4+i,8+i})w=(w&~(u64(1)<<j))|(u64(bit(Y,(i-k)&3))<<j);
        int F=std::min(7,k);
        w=(w&~u64(1))|(bit(Y,0)^bit(F,0)^bit(F,1));
        if(k==9){
            int e=parity(Y,1158,false);
            assert(e==parity(Y,4385,true));
            phase11|=e<<(x-4);w^=u64(e)<<11;
        }
        if(k>=7){
            test(sep1,(u64(q)<<21)|(D&2097151),k,lowconf);
            test(sep2,(u64(Y)<<4)|((q&3)<<2)|(v&3),k,postconf);
            test(sep3,(u64(q)<<21)|(P&2097151),k,highconf);
        }
        test(sep4,(q<<1)|bit(Y,21),Y>>22,revconf);
        u64 phase=x<4?(u64(off[x])<<61):0;
        for(int j=0;j<36;++j)if((w>>j)&1)phase+=(u64(1)<<(28+j))+(j<33?u64(adj[j]):0);
        u64 target,tol;assert(fread(&target,8,1,ref)==1);assert(fread(&tol,8,1,ref)==1);
        u64 err=std::min(phase-target,target-phase);
        int64_t margin=int64_t(tol)-int64_t(err);
        if(margin<minimum){minimum=margin;worst=x;}
        angle_fail+=(margin<=0);
        int32_t rec[]={D,P,q,k,Y,v};
        if(fwrite(rec,sizeof(rec),1,results)!=1)return 4;
    }
    fclose(ref);fclose(results);
    printf("{\"count\":3133452,\"margin\":%lld,\"worst_x\":%d,\"failures\":%d,\"high_alias\":%d,\"D\":[%d,%d],\"P\":[%d,%d],\"Y\":[%d,%d],\"wide_D\":%d,", (long long)minimum,worst,angle_fail,phase11,dmin,dmax,pmin,pmax,ymin,ymax,rare);
    printf("\"scale_conflict_counts\":[%d,%d,%d],\"upper_recode_conflicts\":%d,\"residual_ranges\":[",lowconf,highconf,postconf,revconf);
    for(int j=0;j<20;++j)printf("%s[%d,%d]",j?",":"",lo[j],hi[j]);
    puts("]}");
}

