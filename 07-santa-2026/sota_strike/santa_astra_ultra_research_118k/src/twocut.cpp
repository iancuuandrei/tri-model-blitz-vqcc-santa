#include "twocut.h"
int main(int argc,char**argv){
   vector<string> ids;
   if(argc>1 && string(argv[1]).ends_with(".txt"))ids=names(argv[1]);
   else if(argc>1)ids.push_back(argv[1]);
   else ids=names();
   int k=argc>2?atoi(argv[2]):3;
   string tag=argc>3?argv[3]:"two";
   cout<<"id,n,helpers,k,anchored,multilink,unlinked,linked_events,orphan_events,tests,passes,single_checks,simultaneous_checks,relaxed_events,legal_events,build_s,unlinked_s,linked_s\n";
   for(auto id:ids){
     double a=seconds();Dag d;d.read(id);d.trim();
     Two m(d,k,tag);
     double b=seconds();m.independent();double c=seconds();m.connected();double e=seconds();
     auto &q=m.cnt;
     cout<<id<<","<<d.length()<<","<<m.c.helpers.size()<<","<<k<<","<<m.t.card.size()<<","<<m.t.multi.size()<<","<<q.unlinked<<","<<q.linked<<","<<q.orphan<<","<<q.tests<<","<<q.passes<<","<<q.singles<<","<<q.triples<<","<<q.relaxed<<","<<q.legal<<","<<b-a<<","<<c-b<<","<<e-c<<endl;
   }
}
