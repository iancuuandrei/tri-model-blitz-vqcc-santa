// An independent paired-cut move over the Apache 2.0 GC value-set machinery.
// Structured dives alternate a short cooling pass and a shared-parent cut.
// The final emitter accepts only shorter, exactly replayed register programs.
#include <bits/stdc++.h>
#include <x86intrin.h>
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main gc_library_main
namespace {
#include "gcg.cpp"
}
#undef main
struct Bridge:GC {
    using GC::GC;
    ll probes=0,placed=0,joint=0;
    vector<pair<int,int>> pack;
    void pairsOfUsers(){
        pack.clear();
        int a[MV],b[MV],n[MV]={};
        for(int i=0;i<nal;i++){
            int u=al[i];if(fre(u)||sup[u]<0)continue;
            int t=sup[u];
            auto add=[&](int h){
                if(h==u||fre(h)||!removable(h))return;
                if(!n[h])a[h]=u;
                if(n[h]==1)b[h]=u;
                ++n[h];
            };
            add(ta[t]);if(tb[t]!=ta[t])add(tb[t]);add(tc[t]);
        }
        for(int i=0;i<nal;i++){
            int h=al[i];if(n[h]==2)pack.emplace_back(a[h],b[h]);
        }
        for(int i=pack.size();i>1;i--)swap(pack[i-1],pack[rng(i)]);
    }
    bool twin(int x,int y,bool lateral){
        ++probes;
        if(!alive[x]||!alive[y]||fre(x)||fre(y)||x==y)return false;
        int n=computeRmMulti({x,y},7);
        if(n<2) {releaseRm();return false;}
        closureK();loadK();syncPairs();
        u64 X=val[x],Y=val[y];
        vector<int> rem=rb.Rm;
        struct Offer{u64 a,b,c;};
        Offer best={};int minc=n+(lateral?0:-1),ties=0;bool valid=false;
        auto offer=[&](u64 a=0,u64 b=0,u64 c=0){
            if(a==b)b=0;if(a==c||b==c)c=0;
            int cost=(a>0)+(b>0)+(c>0);if(cost>minc)return;
            if(cost==n&&(!a||look(a)>=0)&&(!b||look(b)>=0)&&(!c||look(c)>=0))return;
            if(cost<minc){minc=cost;ties=0;}
            if(!rng(++ties)){best={a,b,c};valid=true;}
        };
        // One new shared middle can serve both dependent branches. A second
        // witness may be either a sibling or a continuation of that middle.
        auto search=[&](u64 a,u64 b){
            vector<u64> direct,other;
            if(derK(a))direct.push_back(0);
            if(derK(b))other.push_back(0);
            auto add=[&](vector<u64>& v,u64 z){
                if(z==a||z==b||inKv(z))return;
                if(z!=1&&(pt.count(z)<2||!derK(z)))return;
                if(find(v.begin(),v.end(),z)==v.end()&&v.size()<12)v.push_back(z);
            };
            for(int i=0;i<nk;i++){
                invOps(a,kv[i],L,[&](u64 z,int){add(direct,z);});
                invOps(b,kv[i],L,[&](u64 z,int){add(other,z);});
            }
            for(u64 u:direct){
                for(u64 v:other)offer(u,v);
                invOps(a,b,L,[&](u64 z,int){
                    if(z==u||inKv(z))offer(u);
                    else if(z!=a&&z!=b&&(z==1||(pt.count(z)&&derK(z))))offer(u,z);
                });
                if(u)invOps(u,b,L,[&](u64 z,int){
                    if(z==a||inKv(z))offer(u);
                    else if(z!=b&&(z==1||(pt.count(z)&&derK(z))))offer(u,z);
                });
                if(minc<2||(!other.empty()&&valid))continue;
                // b = k o z, with z = k' o u or z = k' o a.
                for(int i=0;i<nk;i++)invOps(b,kv[i],L,[&](u64 z,int){
                    if(!z||z==a||z==b||inKv(z))return;
                    auto from=[&](u64 t){
                        invOps(z,t,L,[&](u64 s,int){if(inKv(s))offer(u,z);});
                    };
                    from(a);if(u)from(u);
                });
            }
        };
        search(X,Y);if(!valid||rng(3)==0)search(Y,X);
        releaseRm();
        if(!valid)return false;
        vector<u64> v;
        for(u64 z:{best.a,best.b,best.c})if(z)v.push_back(z);
        int before=cost();
        // Always ask the full closure test before actually erasing old values.
        if(!applyPlan(x,rem,v,0))return false;
        joint+=before-cost();
        placed++;return true;
    }
    void dive(double t,int repeats,vector<Ins>& inc){
        auto start=clk();int lim=inc.size();best=startLen=lim;
        reuseRm=false;rbShare=.48;cap=4;rbUpP=.075;oDeep=1;oH=1;oM=160;oRmCap=10;oPref=1;gHot=.80;
        auto win=[&](){
            gcMode=false;pruneAll(-1);int c=cost();
            if(c>=lim)return;
            vector<Ins> o;
            if(place(o,min(.055,t*.09),5)&&validateProg(P,o)==(int)o.size()&&(int)o.size()<lim){
                lim=o.size();inc=move(o);
            }
        };
        auto vs=curSetOrdered();
        win();
        for(int k=0;k<repeats;k++){
            if(k&&cost()>(int)vs.size())loadSet(vs);
            double end=start+t*(k+1)/repeats;
            gcMode=true;
            auto bridgeSteps=[&](double until){
                int rounds=0;
                while(clk()<until&&rounds++<18){
                    pairsOfUsers(); if(pack.empty())break;
                    while(!pack.empty()&&clk()<until){
                        auto [x,y]=pack.back();pack.pop_back();
                        if(twin(x,y,true))break;
                    }
                }
            };
            bridgeSteps(clk()+.05*t/repeats);
            double left=end-clk();
            if(left>0)coolLoop(clk(),left*.87,k?0.34:1.04,.012);
            pruneAll(-1);gcMode=true;
            bridgeSteps(end);
            win();if(cost()<=(int)vs.size())vs=curSetOrdered();
        }
    }
};
int main(int argc,char** argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);cerr<<nounitbuf;
    if(argc!=5)return 1;
    auto puzzles=loadPuzzles(argv[1]);double secs=stod(argv[2]);int loops=stoi(argv[3]);
    gCpuClk=true;string tag,op;
    while(cin>>tag&&tag=="J"){
        Job j; int n;cin>>j.id>>j.secs>>j.seed>>n;j.prog.resize(n);
        for(auto& x:j.prog){cin>>op>>x.a>>x.b>>x.d;x.op=op[0];}
        auto& p=puzzles.at(j.id);if(!cin||validateProg(p,j.prog)!=n) throw runtime_error(j.id);
        vector<u64> r=p.start,v;r.resize(48);
        for(auto& [ch,a,b,d]:j.prog){u64 x=r[a],y=r[b];r[d]=ch=='+'?x+y:ch=='-'?x-y:ch=='*'?x*y:x/y; v.push_back(r[d]);}
        auto w=make_unique<Bridge>(p,j.seed*7919+stoull(argv[4]));
        if(!w->loadSet(v))throw runtime_error("initial");
        double t=clk();w->dive(secs*j.secs,loops,j.prog);
        if((int)j.prog.size()<n){
            if(validateProg(p,j.prog)!=(int)j.prog.size())throw runtime_error("output");
            cout<<"R "<<j.id<<" "<<n<<" "<<j.prog.size()<<"\n";
            for(auto& [o,a,b,d]:j.prog)cout<<o<<" "<<a<<" "<<b<<" "<<d<<"\n";
        }
        cerr<<j.id<<" "<<n<<" "<<j.prog.size()<<" "<<w->probes<<" "<<w->placed<<" "<<w->joint<<" "<<clk()-t<<"\n";
        if(w->probes%5==0){cerr.flush();cout.flush();}
    }
}