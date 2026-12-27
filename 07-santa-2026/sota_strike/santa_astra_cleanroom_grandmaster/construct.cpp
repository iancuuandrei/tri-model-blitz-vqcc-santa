// Independent structured and random bank generator. Only puzzle fields on stdin.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
using U=uint64_t;
struct Ins{char op; int x,y,d;};
struct Node{char op;int x,y;U v;};
struct Query{string id;vector<U>s,t;U L;};
struct Factory{
    const Query& q;
    mt19937_64 rnd;
    vector<Node> g;
    struct Def{char op;int x,y;int cost;};
    unordered_map<U,Def> tab;
    vector<U> bank,keys,mults;
    int fixed=0;
    Factory(const Query& q,int trial):q(q),rnd(19287341001ULL*trial+stoull(q.id.substr(7))){
        for(auto v:q.s)g.push_back({0,-1,-1,v});
        for(int i=0;i<int(g.size());i++)add(g[i].v,{'@',i,-1,0});
        if(!tab.count(1))store('/',0,0);
        const int small=trial==0?9:5+rnd()%8;
        for(int j=2;j<=small&&j<=q.L;j++) if(!tab.count(j)){
            int a=1+rnd()%(j-1);
            store('+',tab.at(a).x,tab.at(j-a).x);
        }
        // reserve several sign-symmetric radices and their squares
        for(int r:{3,5,7,9,13,16,19,23,29,31}){
            if(r>small*small||r>q.L||tab.count(r))continue;
            if(trial&&rnd()%2)continue;
            for(int a=small;a>=1;a--)if(tab.count(r-a)){store('+',tab.at(r-a).x,tab.at(a).x); break;}
        }
        int limit=trial?34+rnd()%8:40;
        for(int b:{31,9,16,23,7,19,29,13,5,3}){
            if(!tab.count(b))continue;
            U x=b; int n=trial?1+rnd()%3:2;
            for(int j=0;j<n&&x<=min<U>(q.L,1ULL<<23)/x&&int(g.size())<limit-5;j++){
                if(!tab.count(x*x))store('*',tab.at(x).x,tab.at(x).x);
                x*=x;
            }
        }
        for(int k=0;k<200&&int(g.size())<limit;k++){
            int i=rnd()%g.size(),j=rnd()%g.size();
            U a=g[i].v,b=g[j].v,z;
            if(a<b){swap(i,j);swap(a,b);}
            char op=k%4==0?'-':k%4==1?'+':'*';
            if(op=='*'&&a>q.L/b)continue;
            z=op=='+'?a+b:op=='-'?a-b:a*b;
            if(z<17||z>q.L||z>(1u<<24)||tab.count(z))continue;
            store(op,i,j);
        }
        fixed=g.size();
        for(int i=0;i<fixed;i++)bank.push_back(g[i].v);
        for(int i=0;i<fixed;i++)for(int j=0;j<fixed;j++){
            U a=g[i].v,b=g[j].v;
            if(a+b<=q.L)add(a+b,{'+',i,j,1});
            if(a>b)add(a-b,{'-',i,j,1});
            if(a<=q.L/b)add(a*b,{'*',i,j,1});
            if(a%b==0)add(a/b,{'/',i,j,1});
        }
        for(U d:keys)if(d>1&&d<=(1ULL<<29))mults.push_back(d);
        sort(mults.begin(),mults.end(),greater<U>());
    }
    void add(U x,Def p){if(tab.emplace(x,p).second)keys.push_back(x);}
    int append(char op,int a,int b){
        U u=g[a].v,v=g[b].v;
        assert((op!='/'||u%v==0)&&(op!='*'||u<=q.L/v)&&(op!='-'||u>v));
        U z=op=='+'?u+v:op=='-'?u-v:op=='*'?u*v:u/v;
        assert(z&&z<=q.L);
        g.push_back({op,a,b,z});return (int)g.size()-1;
    }
    void store(char op,int a,int b){
        int i=append(op,a,b);
        add(g[i].v,{'@',i,-1,0});
    }
    int material(U x){
        Def p=tab.at(x);if(!p.cost)return p.x;
        return append(p.op,p.x,p.y);
    }
    struct Path{U x,m,r,y;int cost;float h;};
    unordered_map<U,Path> memo;
    static float bits(U x){return float(bit_width(x));}
    int solve(U x,int width){
        if(auto it=tab.find(x);it!=tab.end())return it->second.cost;
        if(auto it=memo.find(x);it!=memo.end())return it->second.cost;
        Path best{x,0,0,0,999,0};
        array<Path,8> top;
        int n=0;
        auto offer=[&](U y,U d,U r,int ds,int rs){
            if(!y||y>=x||!d||(y>q.L/d))return;
            int c=ds+rs+(r>0)+(d!=1);
            if(auto it=tab.find(y);it!=tab.end()){
                if(c+it->second.cost<best.cost)best={x,d,r,y,c+it->second.cost,0};
                return;
            }
            if(c+2>=best.cost||d==1)return;
            float h=c+bits(y)*.181f+.001f*float(rnd()%430);
            if(n>=width&&top[n-1].h<h)return;
            int idx=0;while(idx<n&&top[idx].h<h)idx++;
            for(int i=0;i<n;i++)if(top[i].y==y)return;
            if(idx>=width)return;
            n=min(n+1,width);
            for(int j=n-1;j>idx;j--)top[j]=top[j-1];
            top[idx]={x,d,r,y,c,h};
        };
        for(U d:bank){
            if(x>d)offer(x-d,1,d,0,0);
            if(d>x&&d-x<x)offer(d-x,1,d,0,0);
            if(x<=q.L-d&&tab.count(x+d)&&tab.at(x+d).cost+1<best.cost)
                best={x,1,d,x+d,tab.at(x+d).cost+1,0};
        }
        if(best.cost>2)for(U d:mults){
            if(d>x)continue;
            U y=x/d,r=x-y*d;
            int dc=tab.at(d).cost;
            if(!r)offer(y,d,0,dc,0);
            else{
                auto a=tab.find(r);if(a!=tab.end())offer(y,d,r,dc,a->second.cost);
                a=tab.find(d-r);if(a!=tab.end())offer(y+1,d,d-r,dc,a->second.cost);
            }
            if(d>=256&&d<=(1u<<22)&&y>=2){
                auto a=tab.find(d+r);if(a!=tab.end())offer(y-1,d,d+r,dc,a->second.cost);
                a=tab.find(2*d-r);if(a!=tab.end())offer(y+2,d,2*d-r,dc,a->second.cost);
            }
        }
        if(best.cost>3&&x<(1ULL<<39))for(U r:keys){
            if(r>=x)continue;
            if(auto a=tab.find(x-r);a!=tab.end()){
                int c=1+tab.at(r).cost+a->second.cost;if(c<best.cost)best={x,1,r,x-r,c,0};
            }
        }
        for(int i=0;i<n;i++){
            Path p=top[i];
            if(p.cost+2>=best.cost)continue;
            p.cost+=solve(p.y,max(width-1,1));
            if(p.cost<best.cost)best=p;
        }
        if(best.cost>=999)throw runtime_error("incomplete decomposition");
        memo[x]=best;return best.cost;
    }
    int realize(U x){
        if(tab.count(x))return material(x);
        auto p=memo.at(x);
        int a=realize(p.y);
        if(p.m!=1)a=append('*',a,material(p.m));
        if(p.r){
            int b=material(p.r);
            if(g[a].v>x)a=append('-',a,b);
            else if(p.r>x)a=append('-',b,a);
            else a=append('+',a,b);
        }
        assert(g[a].v==x);return a;
    }
    vector<Ins> pack(int reuse){
        vector<Node> nodes=g;vector<int> rep(g.size()),wanted;
        unordered_map<U,int> live;
        for(int i=0;i<(int)g.size();i++){
            auto& e=nodes[i];
            if(i>=int(q.s.size())){e.x=rep[e.x];e.y=rep[e.y];}
            rep[i]=i;
            auto a=live.find(e.v);
            if(a!=live.end()&&(a->second<fixed||i-a->second<=reuse))rep[i]=a->second;
            else live[e.v]=i;
        }
        vector<int> last(g.size(),-1),reg(g.size(),-1);
        for(U v:q.t)last[live.at(v)]=int(g.size());
        for(int i=int(g.size())-1;i>=int(q.s.size());i--){
            if(last[i]<0)continue;
            for(auto a:{nodes[i].x,nodes[i].y})
                if(last[a]<0||last[a]==int(g.size()))last[a]=i;
        }
        vector<int> free;vector<Ins> p;
        for(int i=47;i>=0;i--){
            if(i<int(q.s.size()))reg[i]=i;
            if(i>=int(q.s.size())||last[i]<0||last[i]==int(g.size()))free.push_back(i);
        }
        for(int i=q.s.size();i<int(g.size());i++){
            auto e=nodes[i]; if(last[i]<0)continue;
            if(last[e.x]==i)free.push_back(reg[e.x]);
            if(e.y!=e.x&&last[e.y]==i)free.push_back(reg[e.y]);
            if(free.empty())return {};
            reg[i]=free.back();free.pop_back();
            p.push_back({e.op,reg[e.x],reg[e.y],reg[i]});
            if(last[i]==int(g.size()))free.push_back(reg[i]);
        }
        return p;
    }
    vector<Ins> run(int trial){
        vector<U> t=q.t;
        if(trial)shuffle(t.begin(),t.end(),rnd);
        unordered_set<U> have(bank.begin(),bank.end());
        for(U x:t)if(!have.count(x)){
            size_t k=g.size();
            solve(x,3);realize(x);
            for(;k<g.size();k++)have.insert(g[k].v);
        }
        for(int reuse:{4096,96,48,20,8,0}){
            vector<Ins> p=pack(reuse);if(!p.empty())return p;
        }
        throw runtime_error("packing failed");
    }
};
int main(int argc,char** argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    Query q;int n,m;
    while(cin>>q.id>>q.L>>n>>m){
        q.s.resize(n);q.t.resize(m);for(auto& x:q.s)cin>>x;for(auto& x:q.t)cin>>x;
        for(int trial=0;trial<stoi(argv[1]);trial++){
            auto p=Factory(q,trial).run(trial);
            cout<<"R "<<q.id<<" "<<trial<<" "<<p.size()<<'\n';
            for(auto [op,a,b,d]:p) cout<<op<<" "<<a<<" "<<b<<" "<<d<<'\n';
        }
        cout.flush();
    }
}