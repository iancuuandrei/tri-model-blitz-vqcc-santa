// SPDX-License-Identifier: Apache-2.0
// Compile legal digit relations into reversible 1- or 2-target operations.
// A guard is an AND of literals. The small stack erases and rebuilds
// ancestors of a live guard when the next subtree needs more space.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
using namespace std;
using U=uint32_t;
using Wide=uint64_t;
struct Op{uint8_t kind,a,b,c;};
static_assert(sizeof(Op)==4);
enum {X=1,CX=2,CCX=3,CSWAP=4,ANDC=5,ANDE=6};
constexpr int wire(int bit){return bit<15?bit:bit+12;}
struct GateList{
    vector<Op> op;
    Wide cost=0, splits=0, replay=0, trans=0;
    int live=0,peak=0;
    bool keep;
    explicit GateList(bool k):keep(k){}
    void emit(int type,int a,int b=0,int c=0){
        if(keep)op.push_back({uint8_t(type),uint8_t(a),uint8_t(b),uint8_t(c)});
        if(type==CCX||type==CSWAP||type==ANDC)++cost;
        if(type==CCX||type==CSWAP)++trans;
        if(type==ANDC)peak=max(peak,++live);
        if(type==ANDE)--live;
        assert(live>=0&&peak<=7);
    }
};
static const int forms[6][2]={{0,0},{1,0},{2,0},{3,0},{1,2},{2,1}};
int linear(int x,int f){
    if(f==1)return x^(x>>1);
    if(f==2)return x^((x&1)<<1);
    if(f==3)return (x>>1)|((x&1)<<1);
    return x;
}
int apply_map(int v,int code){
    for(int f:forms[code>>2])v=linear(v,f);
    return v^(code&3);
}
struct Edge{int p,x,s;bool neg;};
struct Stack{int size=0;Edge e[7];};

struct Tree{
    int hi,lo,n;
    U all;
    vector<int> addr;
    vector<U> nodes;
    vector<uint8_t> height;
    U allowed[4][4]={};
    explicit Tree(int j,int arity,const vector<Wide>& legal):hi(j),lo(j-arity+1),n(24-arity){
        const int candidates=arity==1?2:24;
        all=(1u<<candidates)-1;
        for(int p=0;p<candidates;++p)
            for(int i=0;i<1<<arity;++i)allowed[i][apply_map(i,p)]|=1u<<p;
        for(int i=0;i<17;++i)if(i<lo||i>hi)addr.push_back(wire(i));
        for(int i=15;i<22;++i)addr.push_back(i);
        assert(int(addr.size())==n);
        U offset=1u<<n,mask=(1u<<arity)-1;
        nodes.resize(2*offset,all);height.resize(2*offset);
        for(Wide w:legal){
            U q=U(w>>32),g=U(w>>17)&32767,h=U(w)&131071;
            U key=(q<<(17-arity))|((h>>(hi+1))<<lo)|(g&((1u<<lo)-1));
            U& a=nodes[offset+key];a&=allowed[(g>>lo)&mask][(h>>lo)&mask];
            assert(a);
        }
    }
    static int common(U a,U b){
        if(!a||!b)return -1;
        // Same invertible linear part and different translation. The
        // low selector can be multiplied straight into the targets.
        a|=a>>1;b|=b>>1;
        U x=(a|(a>>2))&(b|(b>>2))&0x111111u;
        return x?int(countr_zero(x)):-1;
    }
    void build(){
        for(U i=(1u<<n)-1;i;--i){
            U a=nodes[2*i],b=nodes[2*i+1];nodes[i]=a&b;
            auto h=max(height[2*i],height[2*i+1]);
            height[i]=nodes[i]?0:(a==all||b==all)?h:common(a,b)>=0?0:1+h;
        }
    }
    // A bit permutation is chosen bottom-up on partial permutations.
    // The local criterion counts nontrivial splits and remaining non-free
    // linear actions on leaves, not the numerical values of the outputs.
    vector<int> greedy(int limit) const{
        vector<U> v(nodes.begin()+(1u<<n),nodes.end());
        vector<int> current=addr,order;
        for(int k=n;k>0;--k){
            Wide best=~Wide(0);int pivot=0;
            for(int j=0;j<min(k,limit);++j){
                U bit=1u<<j;
                Wide score=0;
                for(U h=0;h<v.size();h+=bit*2){
                    for(U i=h;i<h+bit;++i){
                        U a=v[i],b=v[i+bit],s=a&b;
                        score+=(!s&&a!=all&&b!=all)*4u+(s&&!(s&15u))*(lo!=hi?2u:0u);
                    }
                }
                if(score<best){best=score;pivot=j;}
            }
            order.push_back(current[pivot]);current.erase(current.begin()+pivot);
            U half=1u<<pivot;
            for(U i=0;i<v.size()/2;++i){
                U p=(i&~(half-1))*2+(i&(half-1));
                v[i]=v[p]&v[p+half];
            }
            v.resize(v.size()/2);
        }
        return order;
    }
    void shuffle(const vector<int>& order){
        assert(order.size()==addr.size());
        for(int j=0;j<n;++j)if(addr[j]!=order[j]){
            int k=int(find(addr.begin()+j,addr.end(),order[j])-addr.begin());
            assert(k<n);
            U a=1u<<j,b=1u<<k;
            for(U i=1u<<n;i<nodes.size();i+=2*b)
                for(U u=i;u<i+b;u+=2*a)
                    for(U t=u;t<u+a;++t)swap(nodes[t+a],nodes[t+b]);
            swap(addr[j],addr[k]);
        }
        build();
    }
    void lower(GateList& g,int policy=1)const{
        auto put=[&](Edge e){
            g.emit(ANDC,e.p,e.x,e.s);
            if(e.neg)g.emit(CX,e.p,e.s);
        };
        auto pop=[&](Edge e){
            if(e.neg)g.emit(CX,e.p,e.s);
            g.emit(ANDE,e.p,e.x,e.s);
        };
        auto leaf=[&](U allowed,int s){
            int k=countr_zero(allowed);
            if(k==0)return;
            assert(s>=0);
            for(int f:forms[k>>2]){
                if(f==1)g.emit(CCX,s,wire(hi),wire(lo));
                if(f==2)g.emit(CCX,s,wire(lo),wire(hi));
                if(f==3)g.emit(CSWAP,s,wire(lo),wire(hi));
            }
            if(k&1)g.emit(CX,s,wire(lo));
            if(k&2)g.emit(CX,s,wire(hi));
        };
        auto walk=[&](auto&&rec,U t,int bit,int s,U pool,Stack& path)->void{
            if(nodes[t]){leaf(nodes[t],s);return;}
            assert(bit>=0);
            if(nodes[t*2]==all||nodes[t*2+1]==all){
                rec(rec,t*2+(nodes[t*2]==all),bit-1,s,pool,path);
                return;
            }
            int x=addr[bit];
            if(s==-1){
                rec(rec,t*2+1,bit-1,x,pool,path);
                g.emit(X,x);
                rec(rec,t*2,bit-1,x,pool,path);
                g.emit(X,x);
                return;
            }
            U left=nodes[2*t],right=nodes[2*t+1];
            int f=policy?common(left,right):-1;
            if(f>=0){
                U a=1u<<(f+countr_zero((left>>f)&15u));
                U b=1u<<(f+countr_zero((right>>f)&15u));
                int delta=countr_zero(a)^countr_zero(b);
                assert(delta&&delta<=3);
                leaf(a,s);
                if(delta==3)g.emit(CX,wire(lo),wire(hi));
                g.emit(CCX,s,x,wire(delta==2?hi:lo));
                if(delta==3)g.emit(CX,wire(lo),wire(hi));
                return;
            }
            if(!pool){
                // Keep only the last guard. None of the live ancestors
                // is used by the active subtree, so ANDE is safe here.
                assert(path.size>=2);
                int start=(policy==1?max(0,path.size-1-int(height[t])):0);
                for(int i=path.size-2;i>=start;--i){
                    pop(path.e[i]);pool|=1u<<(path.e[i].s-29);
                }
                Stack child;
                rec(rec,t,bit,s,pool,child);
                for(int i=start;i+1<path.size;++i){put(path.e[i]);++g.replay;}
                return;
            }
            int z=countr_zero(pool);pool^=1u<<z;
            Edge& e=path.e[path.size++];e={s,x,z+29,false};
            ++g.splits;
            put(e);
            rec(rec,t*2+1,bit-1,e.s,pool,path);
            g.emit(CX,s,e.s);e.neg=true;
            rec(rec,t*2,bit-1,e.s,pool,path);
            pop(e);
            --path.size;
        };
        Stack empty;
        walk(walk,1,n-1,-1,127,empty);
        assert(!g.live&&g.cost==g.splits+g.replay+g.trans);
    }
};
string fn(int j,int arity){return string(arity==2?"pair":"solo")+(j<10?"0":"")+to_string(j);}
int main(int argc,char** argv){
    ifstream in("legal.u64",ios::binary|ios::ate);assert(in);
    vector<Wide> legal(in.tellg()/8);in.seekg(0);
    in.read((char*)legal.data(),legal.size()*8);assert(in&&legal.size()==2350090);
    int last=argc==1?0:stoi(argv[1]);
    for(int arity:{2,1})for(int j=15;j>=max(last,arity-1);j-=arity){
        Tree tree(j,arity,legal);
        tree.build();
        auto order=tree.addr;
        Wide best=~Wide(0);
        string name=fn(j,arity);
        ofstream log(name+".csv");
        log<<"trial,cost,branches,replay,linear,peak,fixed_schedule\n";
        auto test=[&](string tag){
            GateList trial(false),old(false);
            tree.lower(trial);
            tree.lower(old,0);
            log<<tag<<","<<trial.cost<<","<<trial.splits<<","<<trial.replay<<","<<trial.trans<<","<<trial.peak<<","<<old.cost<<"\n";
            if(trial.cost<best){best=trial.cost;order=tree.addr;}
        };
        test("natural");
        auto greedy=tree.greedy(23);
        tree.shuffle(greedy);test("greedy");
        tree.shuffle(order);
        GateList g(true);
        g.op.reserve(best*7);
        tree.lower(g);assert(g.cost==best);
        ofstream out(name+".ops",ios::binary);out.write((char*)g.op.data(),g.op.size()*sizeof(Op));assert(out);
        cout<<name<<" products="<<g.cost<<" replay="<<g.replay<<" ops="<<g.op.size()<<" Q="<<29+g.peak<<endl;
    }
}
