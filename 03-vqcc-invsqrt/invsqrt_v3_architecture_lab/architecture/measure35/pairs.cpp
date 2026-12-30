// Exact Q35 reciprocal-coordinate paired transitions, all address lookup gates charged.
// Compile with g++ -O3 -march=native -std=c++20. No input circuit.
// Operations use native Kickmix tags. Each one is its own adjoint.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <map>
#include <utility>
#include <tuple>
#include <array>
#include <algorithm>
#include <cassert>
#include <numeric>
#include <bit>
#include <string>
#include <cmath>
#include <stdexcept>
using namespace std;
using u32=uint32_t;
using u64=unsigned long long;
using O=vector<int>;
using TT=vector<int32_t>;
struct Gate {uint8_t tag,a,b,c;};
static_assert(sizeof(Gate)==4);
constexpr int N=3133452, Q=35;
const int ONE=63;
using I128=__uint128_t;
inline int B(int c,int a){
    u64 y=(c<<15)-a;
    return int(((I128(c)*c*c*c<<30)+y*y-1)/(y*y));
}
inline int wrap(int z,int bits){int b=1<<(bits-1);return ((z+b)&(2*b-1))-b;}
O range(int a,int b){O z;while(a<b)z.push_back(a++);return z;}
O slice(const O&a,int l,int b){return O(a.begin()+l,a.begin()+b);}
O cat(const O&a,const O&b){O z=a;z.insert(z.end(),b.begin(),b.end());return z;}
u64 mask(const O&v){u64 z=0;for(int a:v){assert(a>=0&&a<35&&!(z>>a&1));z|=1ull<<a;}return z;}
O unused(const O&v){u64 m=mask(v);O z;for(int i=0;i<35;i++)if(!(m>>i&1))z.push_back(i);return z;}
int gather(u64 x,const O&w){int z=0;for(int j=w.size();j--;)z=z*2+((x>>w[j])&1);return z;}
u64 scatter(int x,const O&w){u64 z=0;for(int j=0;j<int(w.size());j++)z|=u64((x>>j)&1)<<w[j];return z;}
struct Counters {u64 gates=0,cc=0;};
struct Writer {
    FILE *f=nullptr;
    vector<Gate> g;
    Counters cnt;
    u64 digest=0;
    void flush(){
        if(f)assert(fwrite(g.data(),4,g.size(),f)==g.size());
        g.clear();
    }
    void op(int a,int b=ONE,int c=ONE){
        assert(a<Q&&(b<Q||b==ONE)&&(c<Q||c==ONE));
        assert(a!=b&&a!=c&&(b!=c||c==ONE));
        uint8_t tag=c!=ONE?49:b!=ONE?33:17;
        ++cnt.gates;cnt.cc+=tag==49;
        g.push_back({tag,uint8_t(a),uint8_t(b),uint8_t(c)});
        if(g.size()>=65536)flush();
    }
    void x(int a){op(a);}
    void cx(int a,int b){op(a,b);}
    void ccx(int a,int b,int c){op(a,b,c);}
    // Multi-controlled toggle on borrowed (arbitrary, coherently restored) lines.
    void mcx(const O&a,int t){
        int n=a.size();
        if(n==0){x(t);return;}
        if(n==1){cx(a[0],t);return;}
        if(n==2){ccx(a[0],a[1],t);return;}
        O v=unused(cat(a,{t}));
        if(int(v.size())<n-2){
            O lo=slice(a,0,n/2),hi=slice(a,n/2,n);
            int b=v.at(0); hi.push_back(b);
            for(int j=0;j<2;j++){mcx(lo,b);mcx(hi,t);}
            return;
        }
        // Dirty v-chain. Only the difference between the two traversals survives.
        for(int p=0;p<2;++p){
            ccx(a[n-1],v[n-3],t);
            for(int i=n-2;i>=2;--i)ccx(a[i],v[i-2],v[i-1]);
            ccx(a[0],a[1],v[0]);
            for(int i=2;i<n-1;++i)ccx(a[i],v[i-2],v[i-1]);
        }
    }
};

// Masks of Boolean polynomials on at most 3 variables. Choose unspecified
// values independently to minimize counted products, then CNOTs.
uint8_t best[256][256];
int eval3(int code,int z){
    int u=0;
    for(int j=0;j<8;j++)if((j&z)==j)u^=(code>>j)&1;
    return u;
}
void init3(){
    int weight[256][256];
    for(auto &a:weight)fill(begin(a),end(a),99999);
    for(int m=0;m<256;m++){
        int y=0;
        for(int i=0;i<8;i++)y|=eval3(m,i)<<i;
        int w=100*int(m>1)+2*popcount(unsigned(m&254))+(m&1);
        for(int occ=0;occ<256;occ++){
            int v=y&occ;
            if(w<weight[occ][v]){weight[occ][v]=w;best[occ][v]=m;}
        }
    }
}
struct ROM {
    Writer &w;
    const TT &tt;
    O a,o,fre;
    int n,h=0,m=0,l=0,f,g;
    bool clean;
    O bank;
    int basis[8]={};
    u64 checked=0;
    ROM(Writer&wr,const TT&table,const O&addr,const O&outs,const O&sp)
        :w(wr),tt(table),a(addr),o(outs),fre(sp){
        n=a.size();
        assert(table.size()==size_t(1)<<n);
        mask(cat(cat(a,o),sp));
        if(n<=5){small();return;}
        bool dirty=sp.empty();
        if(dirty)fre.push_back(unused(cat(a,o)).at(0));
        auto &work=fre;
        f=work.at(0);clean=work.size()>1;
        l=n>=9?3:2;
        int terms=(1<<l)-1-l;
        // Upper controls are known zero only where the upper flag is true.
        // On inactive branches every operation on them is uncomputed.
        for(h=1;h<=n-l;++h){
            m=n-l-h;
            if(h+int(work.size())-2 >=terms+max(0,m-1))break;
        }
        assert(h<=n-l);
        bank=slice(a,l+m,n);
        if(clean){g=work[1];bank=cat(bank,slice(work,2,work.size()));}
        else {g=bank.back();bank.pop_back();}
        for(int j=0;j<l;++j)basis[1<<j]=a[j];
        int t=0;
        for(int v:{3,5,6,7})if(v<(1<<l))basis[v]=bank[t++];
        bank.erase(bank.begin(),bank.begin()+t);
        O hi=slice(a,l+m,n);
        // Keep negative controls in their selected orientation between pages.
        int state=0;
        for(int k=0;k<(1<<h);++k){
            const int start=k<<(m+l),end=(k+1)<<(m+l);
            int i=start;while(i<end&&tt[i]<0)++i;
            if(i==end)continue;
            int kneg=((1<<h)-1)^k;
            for(int j=0;j<h;++j)if((state^kneg)>>j&1)w.x(hi[j]);
            state=kneg;
            for(int echo=dirty;echo>=0;--echo){
            w.mcx(hi,f);
            for(auto q:hi)w.x(q);
            build_basis(false);
            if(!m)leaf(start,-1);
            else{
                int q=a[l+m-1];
                walk(m-1,start+(1<<(l+m-1)),q,0);
                w.x(q);walk(m-1,start,q,0);w.x(q);
            }
            build_basis(true);
            for(auto q:hi)w.x(q);
            }
            if(!dirty)w.mcx(hi,f);
        }
        if(dirty)checked/=2;
        for(int j=0;j<h;++j)if(state>>j&1)w.x(hi[j]);
    }
    void small(){
        // Positive polarity transform with a constant extension of empty subtrees.
        O z(tt.begin(),tt.end());
        for(int s=1;s<int(z.size());s*=2)
            for(int j=0;j<int(z.size());j+=2*s)for(int i=j;i<j+s;i++){
                if(z[i]<0)z[i]=z[i+s];
                if(z[i+s]<0)z[i+s]=z[i];}
        for(int &v:z)if(v<0)v=0;
        for(int k=0;k<n;k++)for(int j=0;j<int(z.size());j++)if(j>>k&1)z[j]^=z[j^(1<<k)];
        for(int j=0;j<int(z.size());j++)if(z[j]){
            O controls,targets;
            for(int k=0;k<n;k++)if(j>>k&1)controls.push_back(a[k]);
            for(int k=0;k<int(o.size());k++)if(z[j]>>k&1)targets.push_back(o[k]);
            assert(targets.size());
            for(int k=1;k<int(targets.size());k++)w.cx(targets[0],targets[k]);
            w.mcx(controls,targets[0]);
            for(int k=1;k<int(targets.size());k++)w.cx(targets[0],targets[k]);
        }
        for(int j=0;j<int(z.size());j++)if(tt[j]>=0){
            int val=0;
            for(int b=0;b<=j;b++)if((b&j)==b)val^=z[b];
            assert(val==tt[j]);checked++;
        }
    }
    void build_basis(bool rev){
        for(int j=0;j<4;j++){
            int b=({static constexpr int q[]={3,5,6,7};q[rev?3-j:j];});
            if(b<(1<<l)){int lo=b&-b;w.ccx(basis[lo],basis[b^lo],basis[b]);}
        }
    }
    void walk(int k,int base,int parent,int depth){
        if(!k){leaf(base,parent);return;}
        int ix=base,lim=base+(1<<(l+k));
        while(ix<lim&&tt[ix]<0)ix++;
        if(ix>=lim)return;
        int u=bank.at(depth),ctrl=a[l+k-1];
        w.ccx(ctrl,parent,u);
        walk(k-1,base+(1<<(l+k-1)),u,depth+1);
        w.cx(parent,u);
        walk(k-1,base,u,depth+1);
        w.cx(parent,u);w.ccx(ctrl,parent,u);
    }
    void leaf(int base,int parent){
        int occ=0,cols[12]={};
        for(int v=0;v<(1<<l);v++){
            int b=tt[base+v];if(b<0)continue;
            occ|=1<<v;checked++;
            for(int i=0;i<int(o.size());i++)cols[i]|=((b>>i)&1)<<v;
        }
        if(!occ)return;
        int nz=0,lin=0;
        for(int i=0;i<int(o.size());i++){
            int code=best[occ][cols[i]];
            assert(code<(1<<(1<<l)));
            for(int j=0;j<1<<l;j++)if((occ>>j)&1)assert(eval3(code,j)==((cols[i]>>j)&1));
            cols[i]=code;nz+=bool(code);lin+=int(code>1);
        }
        if(!nz)return;
        if(!lin){
            int t=-1;
            for(int i=0;i<int(o.size());i++)if(cols[i]){
                if(t<0)t=o[i];else w.cx(t,o[i]);}
            if(parent>=0)w.ccx(f,parent,t);else w.cx(f,t);
            for(int i=0;i<int(o.size());i++)if(cols[i]&&o[i]!=t)w.cx(t,o[i]);
            return;
        }
        // A temporary can be dirty: conjugating by the enable AND still
        // selects exactly the desired XOR on every destination.
        auto body=[&](int flag){
            for(int i=0;i<int(o.size());i++){
                int code=cols[i];if(!code)continue;
                if(code&1)w.cx(flag,o[i]);
                code&=~1;
                if(!code)continue;
                int j=countr_zero(unsigned(code)),line=basis[j];code^=1<<j;
                for(int v=1;v<8;v++)if(code>>v&1)w.cx(basis[v],line);
                w.ccx(flag,line,o[i]);
                for(int v=1;v<8;v++)if(code>>v&1)w.cx(basis[v],line);
            }
        };
        if(parent<0)body(f);
        else{
            if(!clean)body(g);
            w.ccx(f,parent,g);
            body(g);
            w.ccx(f,parent,g);
        }
    }
};

// ---- 1

struct Row {
    int a,r,q,code,n;
};
struct Data {
    vector<Row> v;
    TT threshold,update,left,right;
    int reach=0,moved=0,peak=0;
    Data(){
        v.reserve(N);int small[]={0,4194301,1527887,1600561};
        for(int x=1;x<=N;x++){
            int n=x;while(n<(1<<20))n<<=2;
            if(x<4)n=small[x];
            int q=int(sqrt(double(n)))>>5,c=(q*2+1)<<4;
            assert((q<<5)*(q<<5)<=n && ((q+1)<<5)*((q+1)<<5)>n);
            v.push_back({0,n-c*c,q,0,n});
        }
    }
    void prepare(int p,int n,int w){
        int nA=6+2*p;
        if(p<8){threshold.assign(1<<nA,-1);update.assign(2<<nA,-1);}
        else if(p==8){left.assign(1<<24,-1);right.assign(1<<24,-1);}
        else left.assign(1<<24,-1);
        reach=0;moved=0;peak=0;
        for(auto &x:v){
            int neg=x.r<0,s=1-2*neg,c=(2*x.q+1)<<4;
            int z=neg?~x.r:x.r;
            int h=1<<(19-2*p),base=x.n-x.r;
            int T=s*(B(c,x.a+s*h)-base);
            int b=z>=T;
            x.a+=s*(1+2*b)*(h>>1);
            int next=B(c,x.a);
            int U=s*(next-base),r=x.n-next;
            assert(z<(1<<n)&&U>=0&&T>=0);
            assert(r==wrap(r,w));
            x.code=x.code*2+neg;
            int address=((x.q&31)<<(1+2*p))|x.code;
            const int s2=1^neg^b;
            if(p<8){
                int ti=min(T,(1<<n)-1);
                assert((z>=ti)==b);
                auto &e=threshold[address];
                if(e==-1)++reach;
                else assert(e==ti);
                e=ti;
                auto &a=update[2*address+s2];
                int u=U&((1<<n)-1);
                if(a!=-1)assert(a==u);
                a=u;
            }else if(p==8){
                // Here z is in 0..2. The two output signs encode the same
                // restricted state injectively given q and the prior prefix.
                int t=s2*2+(r<0);
                auto &a=left[(address<<2)|z];
                auto &b0=right[(address<<2)|t];
                if(a==-1)++reach;else assert(a==t);
                if(b0!=-1)assert(b0==z);
                a=t;b0=z;
            }else{
                int t=s2*2+(r<0);
                auto &a=left[address];
                if(a==-1)++reach;else assert(a==t);a=t;
            }
            moved+=b;peak=max(peak,neg?~z:z);
            x.r=r;x.code=x.code*2+s2;
        }
    }
};
// Compile to the primitive stream and record a verification boundary for every
// table. Non-lookup regions contain only ordinary reversible ripple gates.
struct Program {
    Writer w;
    FILE *meta;
    int p=0;int calls=0;
    void wires(const O &a){
        fprintf(meta," %zu",a.size());for(int j:a)fprintf(meta," %d",j);
    }
    void lookup(const char* role,const O&addr,const O&out,const O&sp,const TT&table,int shift=0){
        assert(out.size()<=8);
        TT z(table.size());
        for(int i=0;i<int(table.size());i++)z[i]=table[i]==-1?-1:((uint16_t(table[i])>>shift)&((1<<out.size())-1));
        u64 from=w.cnt.gates,before=w.cnt.cc;
        ROM prog(w,z,addr,out,sp);
        assert(prog.checked==u64(count_if(z.begin(),z.end(),[](int j){return j!=-1;})));
        fprintf(meta,"R %d %s %d %llu %llu %llu %llu",p,role,shift,from,w.cnt.gates,w.cnt.cc-before,prog.checked);
        wires(addr);wires(out);wires(sp);
        fprintf(meta," %d %d %d\n",prog.h,prog.m,prog.l);
        calls++;
    }
    // Majority ripple and its exact inverse on the input word.
    void maj(int a,int b,int c){
        w.cx(a,b);if(c>=0){w.cx(a,c);w.ccx(c,b,a);}
        else{assert(false);}
    }
    void unmaj(int a,int b,int c,bool write){
        w.ccx(c,b,a);w.cx(a,c);w.cx(write?c:a,b);
    }
    void carry(const O &a,const O &z,int cin,int cout){
        // For zero carry-in use the first source/target conjunction directly
        // via a borrowed clean ancilla. All clean wires other than cout may
        // be occupied by loaded terms, so split the bottom unit if needed.
        assert(cin>=0);
        int n=a.size();
        for(int j=0;j<n;j++)maj(a[j],z[j],j?a[j-1]:cin);
        w.cx(a.back(),cout);
        for(int j=n;j--;)unmaj(a[j],z[j],j?a[j-1]:cin,false);
    }
    void add(const O &a,const O &z,int zero){
        assert(a.size()&&a.size()<=z.size());
        int n=a.size(),m=z.size();
        for(int i=0;i<n;i++)maj(a[i],z[i],i?a[i-1]:zero);
        // Controlled increment of the remaining high columns.
        for(int j=m-1;j>=n;--j)w.mcx(cat({a.back()},slice(z,n,j)),z[j]);
        for(int i=n;i--;)unmaj(a[i],z[i],i?a[i-1]:zero,true);
    }
    int compare(const O&addr,const O&z,const O&sp,const TT&tab){
        // Compare z with T via carries of ~z+T. No midpoint remainder.
        int n=z.size(),free=sp.size();
        O at={0};
        while(at.back()<n){
            int room=free-int(at.size())-1-int(at.size()==1 && n>free-2);
            assert(room>=1);
            at.push_back(min(n,at.back()+room));
        }
        int count=int(at.size())-1;
        auto segment=[&](int i,bool cleanup){
            int b=at[i],e=at[i+1];
            O source=slice(sp,i+1,i+1+e-b);
            O aux=slice(sp,i+1+e-b,sp.size());
            if(cleanup){ // The final comparison bit is in sp[count-1].
                O avail=slice(sp,i+1,sp.size());
                avail.erase(find(avail.begin(),avail.end(),sp[count-1]));
                source=slice(avail,0,e-b);
                aux=slice(avail,e-b,avail.size());
            }
            assert(i||aux.size()>=1);
            lookup("C",addr,source,aux,tab,b);
            carry(source,slice(z,b,e),i?sp[i-1]:aux[0],sp[i]);
            lookup("C",addr,source,aux,tab,b);
        };
        for(int q:z)w.x(q);
        for(int i=0;i<count;++i)segment(i,false);
        for(int i=count-2;i>=0;i--)segment(i,true);
        for(int q:z)w.x(q);
        w.x(sp[count-1]);
        return sp[count-1];
    }
    void subtract(const O&addr,const O&z,const O&sp,const TT&tab){
        int n=z.size(),free=sp.size();
        int cap=free-2;
        assert(cap>=1);
        for(int q:z)w.x(q);
        int blocks=(n+cap-1)/cap;
        for(int j=0;j<blocks;j++){
            int b=n*j/blocks,e=n*(j+1)/blocks;
            O source=slice(sp,0,e-b);
            O aux=slice(sp,e-b,sp.size());
            lookup("U",addr,source,aux,tab,b);
            add(source,slice(z,b,n),aux[0]);
            lookup("U",addr,source,aux,tab,b);
        }
        for(int q:z)w.x(q);
    }
    O run(Data&data,int stop){
        O R=range(0,17),V=range(17,22),F=range(22,26),prefix;
        int widths[]={16,15,13,11,9,7,5,3,1,1};
        for(p=0;p<=stop;p++){
            auto before=w.cnt;
            int n=int(R.size())-1,ow=widths[p];
            O sp=unused(cat(cat(V,F),cat(prefix,R)));
            fprintf(meta,"S %d %llu",p,w.cnt.gates);wires(R);wires(prefix);fprintf(meta,"\n");
            int neg=R.back();R.pop_back(); prefix.insert(prefix.begin(),neg);
            O addr=cat(prefix,V);
            data.prepare(p,n,ow);
            for(int q:R)w.cx(neg,q);
            if(p<8){
                int b=compare(addr,R,sp,data.threshold);
                w.x(b);w.cx(neg,b); // s2 = 1 ^ neg ^ far
                auto left=sp;left.erase(find(left.begin(),left.end(),b));
                subtract(cat({b},addr),R,left,data.update);
                if(n>ow){
                    assert(n==ow+1);w.cx(R[n-2],R[n-1]);R.pop_back();
                }
                for(int q:R)w.cx(neg,q);
                prefix.insert(prefix.begin(),b);
            }else{
                O t={sp[0],sp[1]};
                O aux=slice(sp,2,sp.size());
                lookup("L",cat(R,addr),t,aux,data.left);
                if(p==8)lookup("I",cat(t,addr),R,aux,data.right);
                prefix.insert(prefix.begin(),t[1]);R={t[0]};
            }
            assert(int(R.size())==ow);
            if(p==9)w.x(prefix.back());
            fprintf(meta,"E %d %llu",p,w.cnt.gates);wires(R);wires(prefix);
            fprintf(meta," %llu %llu\n",w.cnt.cc-before.cc,w.cnt.gates-before.gates);
            printf("pair %d reach %d far %d ops %llu ccx %llu total %llu\n",p,data.reach,data.moved,w.cnt.gates-before.gates,w.cnt.cc-before.cc,w.cnt.cc);
            fflush(stdout);fflush(meta);
        }
        return cat(R,prefix);
    }
};
#ifndef UNIT
int main(int argc,char **argv){
    init3();
    assert(argc>=2);
    string dir=argv[1];
    Data data;Program c;
    c.meta=fopen((dir+"/pair.map").c_str(),"wb");assert(c.meta);
    c.w.f=fopen((dir+"/pair.ops").c_str(),"wb");assert(c.w.f);
    auto out=c.run(data,argc>2?atoi(argv[2]):9);
    c.w.flush();fclose(c.w.f);fclose(c.meta);
    puts("physical D:");for(int a:out)printf("%d ",a);puts("");
}
#endif

// ---- 2

