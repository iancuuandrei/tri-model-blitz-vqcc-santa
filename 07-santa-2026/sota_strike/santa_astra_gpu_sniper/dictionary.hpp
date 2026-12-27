#pragma once
#include "dag.hpp"
using V=__m512i;
constexpr U MUL=0x9e3779b97f4a7c15ULL;
inline U hash64(U x){U h=x*MUL;return h^(h>>32);}
constexpr I TSIZE=1<<18;
struct alignas(64) Bloom {
    U w[1<<15];
    void insert(U h){
        w[h>>49]|=(1ULL<<(h&63))|(1ULL<<((h>>9)&63))|(1ULL<<((h>>18)&63));
    }
    bool maybe(U h)const{
        U b=w[h>>49];return ((b>>(h&63))&(b>>((h>>9)&63))&(b>>((h>>18)&63)))&1;
    }
    // A block is a cache line. All three tests for a key use a single word in it.
    __mmask8 maybe8(V x)const{
        V h=_mm512_mullo_epi64(x,_mm512_set1_epi64(MUL));
        h=_mm512_xor_si512(h,_mm512_srli_epi64(h,32));
        V b=_mm512_i64gather_epi64(_mm512_srli_epi64(h,49),w,8);
        V one=_mm512_set1_epi64(1),mask=_mm512_set1_epi64(63);
        auto bit=[&](V s){return _mm512_sllv_epi64(one,_mm512_and_si512(s,mask));};
        V m=_mm512_or_si512(bit(h),_mm512_or_si512(bit(_mm512_srli_epi64(h,9)),bit(_mm512_srli_epi64(h,18))));
        return _mm512_cmpeq_epu64_mask(_mm512_and_si512(b,m),m);
    }
};
static_assert(sizeof(Bloom)==256*1024);
struct Table {
    Bloom bloom;
    U key[TSIZE];
    I rec[TSIZE];
    vector<U> val;
    vector<Recipe> recipes;
    void reset(){memset(key,0,sizeof key);memset(&bloom,0,sizeof bloom);val.clear();recipes.clear();}
    I slot(U v,U h)const{
        I i=I(h)&(TSIZE-1);
        while(key[i]&&key[i]!=v)i=(i+1)&(TSIZE-1);
        return i;
    }
    void insert(Recipe e){
        U h=hash64(e.z);I i=slot(e.z,h);
        if(key[i])return;
        if(val.size()>=TSIZE*3/4)throw runtime_error("table capacity");
        key[i]=e.z;rec[i]=val.size();
        val.push_back(e.z);recipes.push_back(e);bloom.insert(h);
    }
    const Recipe* find(U v)const{
        U h=hash64(v);
        if(!bloom.maybe(h))return nullptr;
        I i=slot(v,h);
        return key[i]?&recipes[rec[i]]:nullptr;
    }
    void build(const vector<U>& a,U L){
        reset();
        // Keep only genuinely new pair values. Existing leaves are cheaper.
        for(U v:a)key[slot(v,hash64(v))]=v;
        vector<Magic> m;for(U y:a)m.emplace_back(y);
        for(I i=0;i<a.size();i++)for(I j=0;j<=i;j++){
            U x=a[i],y=a[j];if(x<y)swap(x,y);
            if(x!=y)insert({x-y,x,y,'-'});
            if(x+y<=L)insert({x+y,x,y,'+'});
            if(y>1&&W(x)*y<=L)insert({x*y,x,y,'*'});
            U q=m[a[i]==y?i:j].div(x);
            if(q)insert({q,x,y,'/'});
        }
        // Recreate without the leaf sentinels. An empty sentinel would break probe chains.
        memset(key,0,sizeof key);
        for(I i=0;i<val.size();i++){U v=val[i];I k=slot(v,hash64(v));key[k]=v;rec[k]=i;}
    }
};
struct Rows {
    vector<U> v,inv,bound,shift,mulLimit;
    size_t n=0;
    void prepare(const vector<U>& src,U L){
        n=src.size();v=src;inv.clear();bound.clear();shift.clear();mulLimit.clear();
        v.resize((n+7)&~size_t(7),1);
        for(U x:v){
            Magic m(x);inv.push_back(m.inv);bound.push_back(m.bound);shift.push_back(m.shift);mulLimit.push_back(L/x);
        }
    }
};
// Generate every admissible complement of an input and test dictionary membership.
// The quotient screen is exact even for even divisors, by rotation followed by the
// unsigned floor((2^64-1)/d) comparison. Secondary arithmetic is replayed at admission.
template<class Callback>
U scan(const Table& d,U z,const Rows& cols,U L,Callback f){
    Magic mz(z);V x=_mm512_set1_epi64(z),lim=_mm512_set1_epi64(L);
    V inv=_mm512_set1_epi64(mz.inv),sh=_mm512_set1_epi64(mz.shift),bound=_mm512_set1_epi64(mz.bound);
    U count=0;
    for(size_t j=0;j<cols.n;j+=8){
        auto load=[&](const vector<U>& v){return _mm512_loadu_si512(v.data()+j);};
        V a=load(cols.v);
        __mmask8 keep=cols.n-j>=8?0xff:(1u<<(cols.n-j))-1;
        auto offer=[&](V y,__mmask8 ok){
            ok&=keep;if(!ok)return;
            count+=popcount((unsigned)ok);
            unsigned hit=d.bloom.maybe8(y)&ok;
            if(!hit)return;
            alignas(64) U v[8];_mm512_store_si512(v,y);
            do{
                int k=countr_zero(hit);
                if(const Recipe* r=d.find(v[k]);r)f(cols.v[j+k],*r);
                hit&=hit-1;
            }while(hit);
        };
        V diff=_mm512_abs_epi64(_mm512_sub_epi64(x,a)),add=_mm512_add_epi64(x,a);
        offer(diff,_mm512_cmpneq_epi64_mask(x,a));
        offer(add,_mm512_cmple_epu64_mask(add,lim));
        offer(_mm512_mullo_epi64(x,a),_mm512_cmple_epu64_mask(x,load(cols.mulLimit)));
        V q=_mm512_rorv_epi64(_mm512_mullo_epi64(x,load(cols.inv)),load(cols.shift));
        offer(q,_mm512_cmple_epu64_mask(q,load(cols.bound)));
        V p=_mm512_rorv_epi64(_mm512_mullo_epi64(a,inv),sh);
        offer(p,_mm512_cmple_epu64_mask(p,bound)&_mm512_cmpneq_epi64_mask(x,a));
    }
    return count;
}
