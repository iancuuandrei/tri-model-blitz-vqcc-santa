// Standalone NVRTC source. No CUDA SDK headers or device runtime libraries needed.
using U=unsigned long long;
using I=unsigned;
struct Args { U x,inv,bound,shift,mul; };
struct Outer { U a,y; };
struct Hit { U a,b,c,y,z,s,kind; };
struct Context {
    const Args *leaf,*pairs;
    const Outer *outer;
    const U *small,*bloom;
    U *deep,*blocks;
    Hit *hits;
    I *count;
    U target,limit,mask,blockMask;
    I nl,np,ny,cap;
};
#define DEV __device__ __forceinline__
DEV U hash64(U v){U h=v*0x9e3779b97f4a7c15ULL;return h^(h>>32);}
DEV U word(U h){return (1ULL<<(h&63))|(1ULL<<((h>>9)&63))|(1ULL<<((h>>18)&63));}
DEV U exact(U x,const Args& a){
    U u=x*a.inv;
    U q=(u>>a.shift)|(u<<((-a.shift)&63));
    return q<=a.bound?q:0;
}
DEV U divdyn(U a,U b){
    int sh=__ffsll(b)-1;
    U odd=b>>sh,inv=odd;
    #pragma unroll
    for(int i=0;i<5;i++)inv*=2-odd*inv;
    U u=a*inv,q=(u>>sh)|(u<<((-sh)&63));
    return q*b==a&&__umul64hi(q,b)==0?q:0;
}
template<class F> DEV void visit(U x,const Args& a,U L,F f){
    if(x!=a.x) f(x>a.x?x-a.x:a.x-x);
    if(x+a.x<=L)f(x+a.x);
    if(x<=a.mul)f(x*a.x);
    U q=x>=a.x?exact(x,a):divdyn(a.x,x);
    if(q)f(q);
}
DEV bool has1(const Context& d,U x){
    U h=hash64(x),m=word(h);
    if((d.bloom[h>>49]&m)!=m)return false;
    I k=(I)h&262143;
    for(;;k=(k+1)&262143){
        U v=d.small[k];if(!v)return false;if(v==x)return true;
    }
}
DEV void add2(const Context& d,U x){
    U h=hash64(x);
    I k=(I)(h&d.mask);
    for(I i=0;i<4096;i++,k=(k+1)&d.mask){
        U prev=atomicCAS(d.deep+k,0ULL,x);
        if(prev==x)return;
        if(!prev){
            // The high hash bits pick a 256 KiB filter shard and a word in it.
            atomicOr(d.blocks+((h>>32)&d.blockMask),word(h));
            return;
        }
    }
    atomicAdd(d.count+1,1u);
}
DEV bool has2(const Context& d,U x){
    U h=hash64(x),m=word(h);
    if((d.blocks[(h>>32)&d.blockMask]&m)!=m)return false;
    I k=(I)(h&d.mask);
    for(I i=0;i<4096;i++,k=(k+1)&d.mask){
        U v=d.deep[k];if(!v)return false;if(v==x)return true;
    }
    return false;
}
DEV void offer(const Context& d,U kind,U a,U b,U c,U y,U z,U s){
    I i=atomicAdd(d.count,1u);
    if(i<d.cap)d.hits[i]={a,b,c,y,z,s,kind};
}
// Complete two-instruction table over all legal pair recipes and independent leaves.
extern "C" __global__ void build2(Context d){
    I idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=d.np*d.nl)return;
    const Args &a=d.leaf[idx/d.np],&p=d.pairs[idx%d.np];
    visit(p.x,a,d.limit,[&](U v){add2(d,v);});
}
// Invert a target against each independent one-step branch. Another inverse
// step gives a key for the (2,1) and (3,1) splits.
template<bool D> DEV void lateral(Context d){
    I idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=d.np*d.nl)return;
    const Args &a=d.leaf[idx/d.np],&p=d.pairs[idx%d.np];
    visit(d.target,p,d.limit,[&](U y){
        if(y==d.target)return;
        visit(y,a,d.limit,[&](U z){
            if(has1(d,z))offer(d,21,p.x,a.x,0,y,z,0);
            if(D && has2(d,z))offer(d,31,p.x,a.x,0,y,z,0);
        });
    });
    if(D){
        visit(p.x,a,d.limit,[&](U y){
            // Invert with known T. This step includes both orders of - and /.
            Args t={d.target,0,0,0,0};
            U x=d.target;
            auto probe=[&](U z){if(y<=z&&has2(d,z))offer(d,22,p.x,a.x,0,y,z,0);};
            if(x!=y) probe(x>y?x-y:y-x);
            if(x+y<=d.limit)probe(x+y);
            if(!__umul64hi(x,y)&&x*y<=d.limit)probe(x*y);
            U q=x>=y?divdyn(x,y):divdyn(y,x);
            if(q)probe(q);
        });
    }
}
extern "C" __global__ void shallow(Context d){lateral<false>(d);}
extern "C" __global__ void split(Context d){lateral<true>(d);}
// X = ((p op q) op a), p and q are one-step values.
extern "C" __global__ void balanced(Context d){
    I idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=d.ny*d.np)return;
    Outer e=d.outer[idx/d.np];
    const Args& p=d.pairs[idx%d.np];
    visit(e.y,p,d.limit,[&](U z){
        if(z<=p.x&&has1(d,z))offer(d,12,e.a,p.x,0,e.y,z,0);
    });
}
// H4 and H5 inverse cascades. Each outer value comes from a legal T op a.
template<bool D> DEV void horner(Context d){
    I idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=d.ny*d.nl*d.nl)return;
    I j=idx/d.nl;
    Outer e=d.outer[j/d.nl];
    const Args& b=d.leaf[j%d.nl];
    const Args& c=d.leaf[idx%d.nl];
    visit(e.y,b,d.limit,[&](U z){
        if(z==d.target||z==e.y)return;
        visit(z,c,d.limit,[&](U s){
            if(has1(d,s))offer(d,4,e.a,b.x,c.x,e.y,z,s);
            if(D&&has2(d,s))offer(d,5,e.a,b.x,c.x,e.y,z,s);
        });
    });
}
extern "C" __global__ void cascade4(Context d){horner<false>(d);}
extern "C" __global__ void cascade5(Context d){horner<true>(d);}
// Extended search for 7+ cuts. Pair i takes a third operation with a fresh
// leaf or a second pair. Probe the complementary two-step branch.
extern "C" __global__ void triple(Context d,I offset,I end){
    I idx=blockIdx.x*blockDim.x+threadIdx.x;
    I j=idx/d.np+offset;
    if(j>=end)return;
    const Args& p=d.pairs[idx%d.np];
    const Args& r=d.pairs[j];
    if(p.x>r.x)return;
    visit(p.x,r,d.limit,[&](U y){
        U x=d.target;
        auto probe=[&](U z){if(has2(d,z))offer(d,32,p.x,r.x,0,y,z,0);};
        if(x!=y)probe(x>y?x-y:y-x);
        if(x+y<=d.limit)probe(x+y);
        if(!__umul64hi(x,y)&&x*y<=d.limit)probe(x*y);
        U q=x>=y?divdyn(x,y):divdyn(y,x);if(q)probe(q);
    });
}
