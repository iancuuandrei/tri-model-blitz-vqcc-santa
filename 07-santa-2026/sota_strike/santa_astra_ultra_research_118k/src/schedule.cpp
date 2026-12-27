#include "schedule.h"
int main(int argc,char**argv){
 string id=argc>1?argv[1]:"scored_0051";
 Dag d;d.read(id);d.trim();
 auto w=d.width();
 cout<<id<<" after merging "<<d.length()<<" width "<<*max_element(w.begin(),w.end())<<" above K before/after "<<count_if(w.begin(),w.end(),[](int a){return a>48;})<<"\n";
 Sched sc;
 for(int pos:{105,103,100,95,90,88,84,80,74,63,59,50,45,43,40,38,35,30,20,10,0}){
    if(pos>d.length())continue;
    int k=argc>2?atoi(argv[2]):48;
    auto t=seconds();Dag x=d;
    bool ok=sc.solve(x,pos,k,argc>3?atoi(argv[3]):700000);
    cout<<pos<<" cut "<<sc.width0<<" visits "<<sc.states<<" branches "<<sc.branches<<" deepest "<<sc.deepest<<" status "<<(ok?"success":sc.aborted?"limit":"excluded")<<" elapsed "<<seconds()-t<<endl;
    if(ok){
       int b=x.replay("results/"+id+"_schedule.json",k);cout<<"WITNESS "<<b<<" "<<x.length()<<endl;
       for(int u:x.order)cout<<u<<" ";
       cout<<endl;break;
    }
 }
}
