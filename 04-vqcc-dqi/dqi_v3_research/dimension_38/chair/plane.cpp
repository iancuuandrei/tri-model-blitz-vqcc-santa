// SPDX-License-Identifier: Apache-2.0
// Local product reduction by rank-two slices and a single remaining triangle.
#include "plane.hpp"
#include <vector>
#include <unordered_map>
#include <numeric>
#include <cstdlib>
#include <cassert>
namespace r38 {
namespace plane {
using V=uint16_t;
struct Axis {
    U orig[16]{},res[16]{};
    unsigned pos[16]{},coeff[16]{};int d=0;
    unsigned coord(U x){
        U v=x;unsigned c=0;
        for(int i=0;i<d;++i)if((v>>pos[i])&1){v^=res[i];c^=coeff[i];}
        if(!v)return c;
        orig[d]=x;res[d]=v;pos[d]=std::countr_zero(v);coeff[d]=c^(1u<<d);
        return 1u<<(d++);
    }
    U unpack(unsigned q)const{
        U v=0;
        for(;q;q&=q-1)v^=orig[std::countr_zero(q)];
        return v;
    }
};
struct Atom {V a=0,b=0;};
struct Mat {
    V a[16]{};
    bool operator==(const Mat&)const=default;
    bool empty()const{unsigned v=0;for(auto x:a)v|=x;return !v;}
    void add(const Mat& x){for(int i=0;i<16;++i)a[i]^=x.a[i];}
    void add(Atom t){for(unsigned u=t.a;u;u&=u-1)a[std::countr_zero(u)]^=t.b;}
    Mat plus(const Mat& b)const{Mat z=*this;z.add(b);return z;}
};
inline Mat product(Atom t){Mat m;m.add(t);return m;}
struct Key {
    size_t operator()(const Mat& x)const noexcept{
        U h=0;
        for(int i=0;i<16;i+=4){
            U v=U(x.a[i])|(U(x.a[i+1])<<16)|(U(x.a[i+2])<<32)|(U(x.a[i+3])<<48);
            h=std::rotl(h,21)^mix(v); 
        }
        return size_t(mix(h));
    }
};
struct MatSpace {
    Mat rows[16]{};int i[16]{};
    unsigned mask[16]{},comb[16]{};int d=0;
    unsigned reduce(Mat& p)const{
        unsigned c=0;
        for(int j=0;j<d;++j)if(p.a[i[j]]&mask[j]){
            p.add(rows[j]);c^=comb[j];
        }
        return c;
    }
    bool insert(Mat p,unsigned& c){
        c=reduce(p);
        int a=0;while(a<16&&!p.a[a])++a;
        if(a==16)return false;
        assert(d<15);
        i[d]=a;mask[d]=unsigned(p.a[a])&(-unsigned(p.a[a]));
        rows[d]=p;comb[d]=c^(1u<<d);c=1u<<d;++d;return true;
    }
};
// Exact factorization up to the requested rank, using the first independent rows.
struct Factors {
    Atom v[3]{};
    int rank=0;
    Factors(const Mat& p,int a,int limit=3){
        unsigned lead[3]={};
        for(int i=0;i<a;++i){
            unsigned y=p.a[i];if(!y)continue;
            for(int j=0;j<rank;++j)if(y&lead[j]){v[j].a|=V(1u<<i);y^=v[j].b;}
            if(y){
                if(rank==limit){++rank;return;}
                v[rank]={V(1u<<i),V(y)};lead[rank]=y&(-y);++rank;
            }
        }
    }
};
struct Low {unsigned t; Mat p; Atom x,y;};
struct Class {
    Mat q; Atom root;
    Space dir; // Includes rank-one core.
    std::vector<std::pair<Atom,Atom>> generators;
};
struct Solver{
    const Term* t;int k;Term* out;
    int z,x,y;
    Evidence& e; long long budget;
    Axis axes[3]; Mat slices[16]{}, basis[16]{};unsigned sc[16]{};
    MatSpace S;int d=0;
    Space core;
    std::vector<Atom> atoms;
    std::vector<Low> low;
    std::vector<Class> groups;
    std::unordered_map<Mat,int,Key> ids;
    Solver(const Term* in,int n,Term* o,int q,Evidence& ev,long long cap):
        t(in),k(n),out(o),z(q),x((q+1)%3),y((q+2)%3),e(ev),budget(cap){}
    void compress(){
        for(int u=0;u<k;++u){
            Atom h{V(axes[x].coord(t[u].m[x])),V(axes[y].coord(t[u].m[y]))};
            unsigned m=axes[z].coord(t[u].m[z]);
            for(;m;m&=m-1)slices[std::countr_zero(m)].add(h);
        }
        for(int i=0;i<axes[z].d;++i){
            if(S.insert(slices[i],sc[i]))basis[d++]=slices[i];
        }
        e.d=d;
    }
    int negative(int why){
        e.decision=-why;return d>=k-3?PROVED:UNKNOWN;
    }
    int timeout(){e.decision=-9;return UNKNOWN;}
    int finish(int route,const Class* p=nullptr,const Class* q=nullptr,const Class* r=nullptr,const Factors* ext=nullptr){
        MatSpace span;Atom selected[16]{};U w[16]{};
        auto use=[&](Atom a){
            unsigned c=0;
            if(span.insert(product(a),c))selected[span.d-1]=a;
        };
        for(auto a:atoms)use(a);
        for(auto h:{p,q,r})if(h)for(auto [a,b]:h->generators){use(a);use(b);}
        if(ext)for(int i=0;i<ext->rank;++i)use(ext->v[i]);
        if(span.d>=k)std::abort();
        for(int i=0;i<axes[z].d;++i){
            Mat a=slices[i];unsigned c=span.reduce(a);
            if(!a.empty())std::abort();
            for(;c;c&=c-1)w[std::countr_zero(c)]^=axes[z].orig[i];
        }
        int n=0;
        for(int i=0;i<span.d;++i)if(w[i]){
            out[n].m[x]=axes[x].unpack(selected[i].a);
            out[n].m[y]=axes[y].unpack(selected[i].b);
            out[n].m[z]=w[i];++n;
        }
        e.decision=route;
        return n;
    }
    void addpair(unsigned m,Atom a,Atom b){
        Mat q=product(a);
        S.reduce(q);
        if(q.empty())std::abort(); // outside core
        auto [it,ins]=ids.try_emplace(q,int(groups.size()));
        if(ins)groups.push_back({q,a,core,{}});
        Class& h=groups[it->second];
        if(h.dir.put(m))h.generators.emplace_back(a,b);
    }
    static void join(Space& s,const Space& b){
        for(int j=0;j<b.dim;++j)s.put(b.v[j]);
    }
    int solve(Atom extra={}){
        compress();
        if(extra.a){
            unsigned coord=0;
            Mat h=product(extra);
            if(!S.insert(h,coord))std::abort();
            basis[d++]=h;
            e.d=d;
        }
        if(d>=k)return negative(1);
        if(!d)return finish(1);
        const int room=k-1-d;
        Mat p;Space all2,all3;
        const int width=axes[x].d;
        for(unsigned i=1;i<(1u<<d);++i){
            p.add(basis[std::countr_zero(i)]);unsigned m=i^(i>>1);
            Factors f(p,width,1+std::min(room,2));++e.scans;
            if(f.rank>1+std::min(room,2))continue;
            if(f.rank==1&&core.put(m)){
                atoms.push_back(f.v[0]);e.core=core.dim;
                if(core.dim==d)return finish(1);
            }
            if(f.rank<=2)all2.put(m);
            if(f.rank==2){++e.rank2;low.push_back({m,p,f.v[0],f.v[1]});}
            if(f.rank==3){++e.rank3;low.push_back({m,p,{}, {}});}
            all3.put(m);
        }
        e.core=core.dim;
        if(!room)return negative(2);
        // Every rank-one lift with <=2 outside dimensions gives a basis of
        // low-rank differences in S, plus at most one independent triangle.
        if(all2.dim<d-1||all3.dim<d)return negative(3);
        if(core.dim+1==d){
            // A single missing direction. A matrix of rank two or three suffices.
            for(int need=2;need<=1+std::min(room,2);++need)for(auto& b:low){
                if((need==2)!=(b.x.a!=0)||!core.reduce(b.t))continue;
                Factors f(b.p,width);return finish(need,nullptr,nullptr,nullptr,&f);
            }
            return negative(4);
        }
        // Every rank-2 matrix has exactly three unordered decompositions.
        for(auto& h:low)if(h.x.a&&core.reduce(h.t)){
            auto [u,v]=h.x;auto [s,t2]=h.y;
            V a=u^s,b=v^t2;
            addpair(h.t,{u,v},{s,t2});
            addpair(h.t,{u,b},{a,t2});
            addpair(h.t,{s,b},{a,v});
        }
        e.active=int(groups.size());e.lines+=groups.size();
        for(auto& a:groups)if(a.dir.dim==d)return finish(4,&a);
        if(room<2)return negative(5);
        // One productive class covers d-1 directions, a rank <=2 residual
        // after adding its representative deals with the last direction.
        for(auto& a:groups)if(a.dir.dim==d-1){
            for(const auto& b:low)if(a.dir.reduce(b.t)){
                if(--budget<0)return timeout();
                ++e.tests;
                Mat m=b.p;m.add(a.root);Factors f(m,width,2);
                if(f.rank<=2)return finish(5,&a,nullptr,nullptr,&f);
            }
        }
        const int g=d-core.dim;
        std::vector<int> order(groups.size()),position(groups.size());
        std::iota(order.begin(),order.end(),0);
        auto size=[&](int i){return groups[i].dir.dim-core.dim;};
        std::sort(order.begin(),order.end(),[&](int i,int j){return size(i)>size(j)||(size(i)==size(j)&&i<j);});
        for(int i=0;i<(int)order.size();++i)position[order[i]]=i;
        for(int i=0;i<(int)order.size();++i){
            auto& a=groups[order[i]];int f=size(order[i]);
            if(3*f<g-1)break;
            for(int j=i+1;j<(int)order.size();++j){
                if(f+2*size(order[j])<g-1)break;
                if(--budget<0)return timeout();
                ++e.pairs;
                auto& b=groups[order[j]];
                auto it=ids.find(a.q.plus(b.q));
                if(it!=ids.end()&&position[it->second]<j)continue;
                const Class* c=it==ids.end()?nullptr:&groups[it->second];
                Space U=a.dir;join(U,b.dir);if(c)join(U,c->dir);
                if(U.dim==d)return finish(6,&a,&b,c);
                if(U.dim!=d-1)continue;
                Mat two=product(a.root);two.add(b.root);
                if(c){
                    two.add(c->root);unsigned code=S.reduce(two);
                    if(!two.empty())std::abort();
                    if(U.reduce(code))return finish(7,&a,&b,c);
                }else{
                    // The last class is absent or contributes only core
                    // differences. A missing triangle can be translated
                    // to the chosen representatives of the other classes.
                    for(const auto& h:low)if(U.reduce(h.t)){
                        if(--budget<0)return timeout();
                        ++e.tests;
                        Factors f2(h.p.plus(two),width,1);
                        if(f2.rank==1)return finish(8,&a,&b,nullptr,&f2);
                    }
                }
            }
        }
        return negative(6);
    }
};
}
int plane38(const Term* in,int k,Term* out,int z,Evidence* detail,long long cap){
    if(k<1||k>14||z<0||z>=3)return UNKNOWN;
    Evidence e;
    int n=plane::Solver(in,k,out,z,e,cap).solve();
    if(detail)*detail=e;
    return n;
}
#include "extension.inc"
}
