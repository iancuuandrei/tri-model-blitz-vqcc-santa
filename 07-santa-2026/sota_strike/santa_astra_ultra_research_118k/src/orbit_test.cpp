#include "closure.h"
#include "schedule.h"
void probe(string id,bool pressure,int maxvis){
 Dag d;d.read(id);d.trim();Closure c(d);
 auto st=stars(c);
 Set locked=c.locked(),drop=c.hmask&~locked;
 int poss=0,passed=0,removed=0,win=0,fired=0;
 int cheapest=d.n; int bestwidth=100;vector<pair<int,ll>> choices;Sched sch;
 for(auto &s:st){
    Set check=(s.can_open&s.can_start) | drop;
    Set yes;
    for(int u=check._Find_first();u<d.n;u=check._Find_next(u)){
       poss++;
       Dag h=d; h.v[h.n++]=s.y;
       Set exc;exc.set(u);
       if(!c.realize(h,exc,s.edges))continue;
       passed++;
       choices.emplace_back(u,s.y);yes.set(u);cheapest=min(cheapest,h.length());
       if(pressure || h.length()<d.length()){
          auto w=h.width();int peak=*max_element(w.begin(),w.end());bestwidth=min(bestwidth,peak);
          bool ok=peak<=48;
          for(int k:{105,95,85,75,65,56,48})if(!ok && k<h.length()){
             ok=sch.solve(h,k,48,maxvis);
          }
          if(ok && h.replay("results/"+id+"_orbit.json")<=48){
             cout<<"improvement? "<<id<<" removed "<<u<<" y "<<s.y<<" len "<<h.length()<<"\n";
             ++win;break;
          }
       }
    }
    if(win)break;
    // Any multi-deletion feasible with a given one-helper extension remains
    // feasible for each pair of those deletions by monotonicity.
    if(yes.count()>1){
      for(int u=yes._Find_first();u<d.n;u=yes._Find_next(u))for(int v=yes._Find_next(u);v<d.n;v=yes._Find_next(v)){
        removed++;
        Dag h=d; h.v[h.n++]=s.y;Set exc;exc.set(u);exc.set(v);
        if(c.realize(h,exc,s.edges)){
          fired++;cheapest=min(cheapest,h.length());
          if(h.replay("results/"+id+"_orbit.json")<=48 || (sch.solve(h,0,48,maxvis) && h.replay("results/"+id+"_orbit.json")<=48)){
            win++;cout<<"joint "<<id<<" removed "<<u<<" "<<v<<" y "<<s.y<<" len "<<h.length()<<endl;
          }
        }
      }
    }
    if(win)break;
 }
 cout<<id<<","<<d.length()<<","<<c.helpers.size()<<","<<locked.count()<<","<<c.r.size()<<","<<st.size()<<","<<poss<<","<<passed<<","<<removed<<","<<fired<<","<<win<<","<<cheapest<<","<<bestwidth<<endl;
}
int main(int argc,char**argv){
 cout<<"id,n,helpers,locked,rules,stars,trials,possible,pairs,reachable,win,shortest_attempt,min_width\n";
 if(argc>1 && string(argv[1])!="all")probe(argv[1],true,argc>2?atoi(argv[2]):500);
 else for(auto id:names(argc>1?"data/all.txt":"cohort.txt"))probe(id,false,500);
}
