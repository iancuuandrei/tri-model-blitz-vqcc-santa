// Final pressure pass for the high-ranked cohort plus every remaining
// schedule at the limit. Equal-size rows are published separately.
#include "ideal.hpp"
struct Wall:Ideal{
    using Ideal::Ideal;
    using Quality=tuple<int,int,int,int>;
    Quality quality(){
        auto c=profile();int live48=0,pressure=0;
        for(int i=0;i<p.n;++i){live48+=before[i]==48;pressure+=need[i];}
        return {c.peak,c.wall,live48,pressure};
    }
    void runWall(int rank,int rounds,const string& name){
        if(p.n!=(int)P.prog.size())return;
        auto initial=quality(),low=initial;Plan ans=p;
        if(get<0>(low)<48&&rank>250)return;
        for(int k=0;k<rounds;++k){
            p=ans;profile();
            int goal=max(1,get<0>(low)-1);int h=0,m=0;
            for(int i=0;i<p.n;++i)if(need[i]>=goal+1&&rng(++m)==0)h=i;
            if(k%4==1){
                int w=min(p.n,13),l=clamp(h-w/2,0,p.n-w);window(l,l+w);
            }else if(k%4==2){
                int span=20+rng(40);
                cut(max(0,h-span),min(p.n,h+span),h,15+rng(30));
            }else if(k%4==3){
                int l=max(0,h-10),r=min(p.n,h+18);
                solve(l,r,goal,500);
            }
            optimize(6500+(int)rng(4000),k%3?.55:1.55,.02,goal,.055);
            auto after=quality();
            if(after<low){low=after;ans=p;}
        }
        p=ans;profile();
        bool useful=get<0>(low)<get<0>(initial)||
           (get<1>(low)<get<1>(initial)&&get<2>(low)<=get<2>(initial))||
           (get<1>(low)==get<1>(initial)&&get<2>(low)<get<2>(initial));
        if(useful)save(name+"_"+P.id+".schedule");
        else low=initial;
        auto [p0,w0,l0,a0]=initial;auto [p1,w1,l1,a1]=low;
        cout<<P.id<<","<<rank<<","<<p.n<<","<<p0<<","<<w0<<","<<l0<<","<<a0<<","<<p1<<","<<w1<<","<<l1<<","<<a1<<","<<useful<<endl;
    }
};
int main(int argc,char**argv){
    if(argc<3)return 2;
    int i=0;Puzzle p;CPU_CLOCK=true;
    cout<<"id,rank,ops,peak_before,writes48_before,live48_before,area_before,peak_after,writes48_after,live48_after,area_after,saved"<<endl;
    while(readPuzzle(cin,p)){
        ++i;rng.s=hsh(4793991)^hash<string>{}(p.id);
        auto h=make_unique<Wall>(p);
        if(!h->init(p.prog)||!h->check())throw runtime_error("invalid input");
        h->runWall(i,stoi(argv[2]),argv[1]);
    }
}