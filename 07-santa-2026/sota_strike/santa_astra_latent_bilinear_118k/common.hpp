#include <bits/stdc++.h>
using namespace std;
#include "chains.inc"
#include "cover.hpp"
using V=vector<u64>;
using Program=vector<Ins>;

vector<Puzzle> load(){
    ifstream f("instances.txt");Puzzle p;vector<Puzzle> all;int k,m;
    while(f>>p.id>>p.L>>p.regs>>k>>m){
        p.start.resize(k);p.targets.resize(m);
        for(auto&v:p.start)f>>v;
        for(auto&v:p.targets)f>>v;
        assert(f&&m<=32&&p.regs==48);
        all.push_back(p);
    }
    assert(all.size()==1000);
    return all;
}
void program(ostream& f,const string& id,const Program& prog){
    f<<id<<",\"[";
    for(size_t i=0;i<prog.size();i++) {
        auto [op,a,b,d]=prog[i];
        if(i)f<<',';
        f<<"[\"\""<<op<<"\"\","<<a<<','<<b<<','<<d<<']';
    }
    f<<"]\"\n";
}
void vec(ostream& f,const V& s) {
    f<<"\"[";for(int i=0;i<(int)s.size();i++)f<<(i?", ":"")<<s[i];
    f<<"]\"";
}
void puzzle(ostream& f,const Puzzle& p){
    f<<p.id<<',';vec(f,p.start);f<<',';vec(f,p.targets);f<<','<<p.L<<','<<p.regs<<'\n';
}
V eval(const Puzzle& p,const Program& prog){
    u64 R[48]={};copy(p.start.begin(),p.start.end(),R);
    V v=p.start;
    for(auto [op,a,b,d]:prog){
        auto x=R[a],y=R[b];
        R[d]=op=='+'?x+y:op=='-'?x-y:op=='*'?x*y:x/y;
        v.push_back(R[d]);
    }
    return v;
}
// Keep only the ancestors of required values. Choose among all earlier
// equivalent recipes, preferring already-needed inputs at the reverse cut.
struct Schedule {
    const Puzzle& p;
    V v;
    vector<vector<Ins>> opts;
    vector<int> roots;
    int k,n;
    Schedule(const Puzzle& P,const V& a):p(P){
        unordered_map<u64,int> ix;
        auto put=[&](u64 x){if(ix.emplace(x,(int)v.size()).second)v.push_back(x);};
        for(auto x:p.start)put(x);
        k=v.size();
        for(auto x:a)put(x);
        n=v.size();opts.resize(n);
        for(auto x:p.targets)roots.push_back(ix.at(x));
        for(int i=0;i<n;i++)for(int j=0;j<=i;j++){
            auto x=v[i],y=v[j];
            auto add=[&](u64 w,char op,int a,int b){
                if(auto q=ix.find(w);q!=ix.end()&&q->second>i&&q->second>=k)opts[q->second].push_back({op,a,b,q->second});
            };
            if(x+y<=p.L)add(x+y,'+',i,j);
            if(x>y)add(x-y,'-',i,j);
            if(x<y)add(y-x,'-',j,i);
            if(x<=p.L/y)add(x*y,'*',i,j);
            if(x%y==0)add(x/y,'/',i,j);
            else if(y%x==0)add(y/x,'/',j,i);
        }
    }
    Program compile(Rng& rng,int runs=9,double sec=.004) const {
        Program best;V minDag;
        for(int trial=0;trial<runs;trial++){
            vector<int> live(n),last(n,-1),addr(n,-1);
            vector<Ins> chosen(n);
            for(auto x:roots)live[x]=1;
            for(int i=n-1;i>=k;i--)if(live[i]){
                double low=1e9;
                if(opts[i].empty())return {};
                for(auto op:opts[i]){
                    double c=0;
                    for(int j:{op.a,op.b})c+=j<k?0:(live[j]?.08:1.0);
                    if(op.a==op.b)c*=.5;
                    if(trial)c+=(trial%3==0?1.4:.38)*rng.u();
                    if(c<low)chosen[i]=op,low=c;
                }
                for(int j:{chosen[i].a,chosen[i].b})live[j]=1,last[j]=max(i,last[j]);
            }
            V dag;
            for(int i=0;i<n;i++)if(i<k||live[i])dag.push_back(v[i]);
            if(minDag.empty()||dag.size()<minDag.size())minDag=dag;
            if(!best.empty()&&dag.size()-k>=best.size())continue;
            uint64_t free=(1ULL<<48)-1;
            for(int i=0;i<k;i++){addr[i]=i;if(last[i]!=-1)free&=~(1ULL<<i);}
            Program prog;bool ok=true;
            for(int i=k;i<n;i++)if(live[i]){
                auto [op,a,b,d]=chosen[i];
                if(last[a]==i)free|=1ULL<<addr[a];
                if(last[b]==i)free|=1ULL<<addr[b];
                if(!free){ok=false;break;}
                addr[i]=63-countl_zero(free);
                prog.push_back({op,addr[a],addr[b],addr[i]});
                if(last[i]>=0)free&=~(1ULL<<addr[i]);
            }
            if(ok&&validateProg(p,prog)==(int)prog.size())best=move(prog);
        }
        if(!minDag.empty()&&(best.empty()||minDag.size()-k<best.size())){
            CleanScheduler sch(p);Program ans,remat;
            if(!sch.schedule(minDag,ans,sec,rng,6,&remat))ans=move(remat);
            if(!ans.empty()&&(best.empty()||ans.size()<best.size())&&validateProg(p,ans)==(int)ans.size())best=move(ans);
        }
        return best;
    }
};
struct Builder {
    using Tab=CleanConstructor::S1Table;
    const Puzzle& p;
    u64 L;
    Rng rng;
    NTBank empty;
    CleanConstructor ctor;
    Tab tab;
    V order;
    Builder(const Puzzle& P,u64 seed):p(P),L(P.L),rng(seed),ctor(P,empty),order(P.start){
        tab.rebuild(p.start,L);
    }
    bool has(u64 w)const{return tab.hasV(w);}
    bool one(u64 w)const{return tab.hasS1(w);}
    bool put(u64 w){
        if(!w||w>L)return false;
        if(has(w))return true;
        if(!one(w))return false;
        order.push_back(w);tab.addValueRaw(w,L);
        return true;
    }
    void add(const V& xs){for(auto x:xs)if(!put(x))break;}
    void binary(u64 x){
        if(has(x))return;
        if(put(x))return;
        if(!put(1))throw runtime_error("unit");
        for(int i=62-countl_zero(x);i>=0;i--){
            u64 a=(x>>(i+1))*2;
            if(!put(a)||((x>>i&1)&&!put(a+1)))throw runtime_error("binary");
        }
    }
    void backward(u64 x,int w=10){
        if(put(x))return;
        tab.syncVec();V z;
        if(ctor.backwardBeam(x,tab,z,w,rng)<999)add(z);
        if(!has(x))binary(x);
    }
    void small(const V& required,int variant){
        if(required.empty())return;
        if(L>=2)put(1);
        static const int cores[4][8]={{2,3,6,9,15,24,39,0},{2,4,5,7,12,17,29,0},{2,3,5,8,13,21,34,55},{2,4,8,16,32,31,0,0}};
        int n=(int)required.size();
        for(int j=0;j<min(8,3+n/2);j++)if(auto v=cores[variant%4][j])put(v);
        V todo=required;
        while(true){
            erase_if(todo,[&](u64 x){return put(x);});
            if(todo.empty())break;
            tab.syncVec();
            double best=1e30;u64 goal=0;V choice;
            for(auto x:todo){
                V z;int c=ctor.fastCheck(x,tab,z);
                double est=min(c,7)-.033*bits(x)+rng.u()*.25;
                if(est<best){best=est;goal=x;choice=z;}
            }
            add(choice);
            if(!has(goal))backward(goal,16);
        }
    }
};
