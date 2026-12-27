#include "joint.hpp"
#include "walk.hpp"
#include "pressure.hpp"
// SPDX-License-Identifier: Apache-2.0
#include "forest.hpp"
Program Search::solve(const Puzzle& p,int rounds,int level){
    if(level==9)return Walk(*this).run(p,rounds);
    if(level==8)return pressure(*this,p,rounds);
    best=p.prog; Program work=best;
    int stale=0;int maxsteps=80+rounds*2;
    while(maxsteps-->0){
        Dag d(p,work);
        if(d.cost()<(int)best.size()){
            Program shorter;if((d.schedule(shorter,rng)||d.sift(shorter,rng,250))&&shorter.size()<best.size())work=best=shorter;
        }
        init(d);neutralCount=0;
        if(simplify(rounds>stale)){work=best;stale=0;continue;}
        if((level>=12&&level<=15) && Joint(*this).latent(level>=13,level>=14,level==15)){work=best;stale=0;continue;}
        if((level==10||level==11) && Joint(*this).run(level==11)){work=best;stale=0;continue;}
        if(level>0 && level<8 && Forest(*this,level).run()){work=best;stale=0;continue;}
        if(!neutralCount||stale++>=rounds)break;
        Program next;
        if(plateau.schedule(next,rng)&&next.size()<=best.size())work=next;
        else work=best;
    }
    return best;
}
int main(int argc,char** argv){
    if(argc<5){cerr<<"synth input.csv seed.csv out.csv rounds [level=0] [seed=73] [start=0] [end=1000] [order=1]\n";return 1;}
    auto P=load(argv[1],argv[2]);
    int rounds=atoi(argv[4]),level=argc>5?atoi(argv[5]):0;
    U seed=argc>6?strtoull(argv[6],nullptr,10):73;
    int first=argc>7?atoi(argv[7]):0,last=argc>8?atoi(argv[8]):1000;
    int order=argc>9?atoi(argv[9]):1;
    auto t0=chrono::steady_clock::now();
    vector<int> idx(1000);iota(idx.begin(),idx.end(),0);
    if(order==1)stable_sort(idx.begin(),idx.end(),[&](int i,int j){return P[i].priority<P[j].priority;});
    if(order==2)stable_sort(idx.begin(),idx.end(),[&](int i,int j){return P[i].prog.size()>P[j].prog.size();});
    Search s;
    string name=argv[3];ofstream ledger(name+".tsv");
    ledger<<"rank\tid\tinitial\tfinal\tgain\tcuts\tbridges\tneutral\tproved\tunscheduled\tgroups\ttrees\tshared\tlinked\tseconds\n";
    int total=0,gain=0,wins=0;
    for(auto& p:P)total+=int(p.prog.size());
    auto publish=[&](){
        ofstream csv(name,ios::binary);csv<<"id,program\n";
        for(auto& p:P)csv<<p.raw<<'\n';
        if(!csv)throw runtime_error("write fail");
    };
    for(int r=first;r<last;r++){
        Puzzle& p=P.at(idx.at(r));
        s.st={};s.rng.state=mix(seed+idx[r]+1);
        auto now=chrono::steady_clock::now();auto ans=s.solve(p,rounds,level);
        int delta=int(p.prog.size())-int(ans.size());
        if(delta>0){
            Dag check(p,ans);
            p.raw=encode(p,ans);gain+=delta;++wins;
        }
        auto end=chrono::steady_clock::now();Stats& a=s.st;
        ledger<<r<<'\t'<<p.id<<'\t'<<p.prog.size()<<'\t'<<ans.size()<<'\t'<<delta<<'\t'<<a.cuts<<'\t'<<a.tested<<'\t'<<a.neutral<<'\t'<<a.proved<<'\t'<<a.rejected<<'\t'<<a.groups<<'\t'<<a.trees<<'\t'<<a.shared<<'\t'<<a.linked<<'\t'<<chrono::duration<double>(end-now).count()<<endl;
        if(r%25==0||r+1==last){
            cout<<r+1<<" "<<p.id<<" wins="<<wins<<" gain="<<gain<<" total="<<total-gain<<" seconds="<<chrono::duration<double>(end-t0).count()<<endl;
            if((r%100==0&&gain)||r+1==last)publish();
        }
    }
}











