// Rebuild fresh DAGs in reverse. When another input would break the live
// register bound, unpack a pending value from other live inputs. Keep
// temporary reserve for small substitutions and emit a fully checked program.
#include "common.hpp"
struct Repack {
    const Puzzle& p;Schedule graph;int n,k;
    vector<vector<Ins>> extra;
    vector<int> targets;
    Repack(const Puzzle& P,const Program& prog):p(P),graph(P,eval(P,prog)),n(graph.n),k(graph.k),targets(n){
        for(int x:graph.roots)targets[x]=1;
    }
    Program solve(Rng& rng,int mode,int maxops) {
        vector<int> pending(n),current(n),last(n,-1),live,users(n),events(n);
        vector<vector<int>> next(n);
        vector<Ins> chosen(n);
        vector<int> required=targets;
        vector<Ins> rev;
        auto&opts=graph.opts;
        for(int i=n-1;i>=k;i--)if(required[i]){
            double low=1e20;
            for(auto op:opts[i]){
                double sc=0;
                for(int x:{op.a,op.b})sc+=x<k?0.12:required[x]?0.38:1.55;
                if(op.a==op.b)sc*=.5;
                sc+=rng.u()*(mode%3==0?.02:.75);
                if(sc<low){low=sc;chosen[i]=op;}
            }
            if(low>1e18)return {};
            auto op=chosen[i];
            for(int x:{op.a,op.b}){required[x]=1;next[x].push_back(i);users[x]++;}
        }
        auto take=[&](int x){
            if(!pending[x]){live.push_back(x);pending[x]=1;}
        };
        auto unroll=[&](Ins op){
            if(pending[op.d]){
                auto it=find(live.begin(),live.end(),op.d);
                *it=live.back();live.pop_back();pending[op.d]=0;
            }
            take(op.a);take(op.b);
            rev.push_back(op);events[op.d]++;
        };
        // At fixed cursor, newly requested values have earlier definitions.
        // Look up potential 1-op releases, then two adjacent substitutions.
        int reserve=mode%6;
        for(int i=n-1;i>=k;i--){
            if(!required[i])continue;
            for(int x:{chosen[i].a,chosen[i].b})users[x]--;
            if(!pending[i]&&(!targets[i]||events[i]))continue;
            auto mainOp=chosen[i];
            auto pressure=[&](){return max((int)live.size()+!pending[i],
                (int)live.size()-pending[i]+!pending[mainOp.a]+(mainOp.a!=mainOp.b&&!pending[mainOp.b]));};
            for(int steps=0;pressure()>48-reserve&&steps<80;steps++){
                double low=1e9;Ins action{};int found=-1;
                for(int x:live)if(x>=k&&x!=i&&x!=mainOp.a&&x!=mainOp.b){
                    for(auto op:opts[x]){
                        if(!required[op.a]||!required[op.b])continue;
                        int d=!pending[op.a]+(op.a!=op.b&&!pending[op.b]);
                        if(live.size()+d>49)continue;
                        if(d&&pressure()<=48)continue;
                        int nx=-1;
                        for(auto j:next[x])if(j<i){nx=j;break;}
                        double cost=5.0*d+1.3*(users[x]>0&&x<i)-.009*(i-nx);
                        if(op.a==op.b)cost-=.45;
                        if(op.a==mainOp.a||op.a==mainOp.b)cost-=1;
                        if(op.b==mainOp.a||op.b==mainOp.b)cost-=1;
                        cost+=(mode?.7:.01)*rng.u();
                        if(cost<low)low=cost,action=op,found=x;
                    }
                }
                if(found<0)break;
                unroll(action);
                if((int)rev.size()>=maxops)return {};
            }
            if(pressure()>48)return {};
            unroll(mainOp);
            if((int)rev.size()>=maxops)return {};
        }
        for(int x:live)if(x>=k)return {};
        Program out;vector<int> loc(n,-1),uses(n);
        for(auto op:rev){
            for(int x:{op.a,op.b})uses[x]++;
        }
        // Separate occurrences of the same value in the final schedule.
        reverse(rev.begin(),rev.end());
        vector<int> lastRead(rev.size()+k,-1),slot(n,-1);
        for(int x=0;x<k;x++)slot[x]=x;
        for(int j=0;j<(int)rev.size();j++){
            auto &o=rev[j];int a=slot[o.a],b=slot[o.b];
            if(min(a,b)<0)return {};
            lastRead[a]=lastRead[b]=j;slot[o.d]=j+k;o.a=a;o.b=b;
        }
        uint64_t free=(1ULL<<48)-1;loc.resize(lastRead.size(),-1);
        for(int i=0;i<k;i++){loc[i]=i;if(lastRead[i]>=0)free&=~(1ULL<<i);}
        for(int j=0;j<(int)rev.size();j++){
            auto o=rev[j];
            for(auto x:{o.a,o.b})if(lastRead[x]==j)free|=1ULL<<loc[x];
            if(!free)return {};
            int d=63-countl_zero(free);loc[k+j]=d;
            if(lastRead[k+j]>=0)free&=~(1ULL<<d);
            out.push_back({o.op,loc[o.a],loc[o.b],d});
        }
        return validateProg(p,out)>=0?out:Program{};
    }
};
int main(int argc,char**argv){
    if(argc!=4)return 2;
    auto all=load();map<string,Puzzle> ps;
    for(auto&p:all)ps[p.id]=p;
    ifstream f(argv[1]);ofstream file(argv[2]);int attempts=atoi(argv[3]);
    string i;int n;file<<"id,program\n";int saved=0,improve=0,runs=0;
    while(f>>i>>n){
        Program prog(n);
        for(auto&x:prog)f>>x.op>>x.a>>x.b>>x.d;
        auto&p=ps.at(i);assert(validateProg(p,prog)==n);
        auto vals=eval(p,prog);unordered_set<u64>d(vals.begin(),vals.end());
        if(d.size()<vals.size()){
            Repack rep(p,prog);Rng rng(p.L^76215038);runs++;
            for(int j=0;j<attempts;j++){
                auto pr=rep.solve(rng,j,prog.size());
                if(!pr.empty()&&pr.size()<prog.size())prog=move(pr);
            }
            auto try1=Schedule(p,vals).compile(rng,5,.021);
            if(!try1.empty()&&try1.size()<prog.size())prog=move(try1);
            if(n>(int)prog.size())saved+=n-prog.size(),improve++;
        }
        program(file,i,prog);
    }
    cerr<<"repeated="<<runs<<" improved="<<improve<<" saved="<<saved<<'\n';
}
