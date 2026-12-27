#include "relay.h"
int main(int argc,char**argv){
   string file=argc>1?argv[1]:"cohort.txt";int skip=argc>2?atoi(argv[2]):1;
   string tag=argc>3?argv[3]:"relay";
   cout<<"id,n,pool,columns,available,graphs,bad,direct,considered,singles,feasible,simultaneous,relaxed,distinct,legal,seconds\n";
   for(auto id:names(file)){
      double start=seconds();Domino m;m.setup(id,tag);
      if(skip<1)return 1;
      for(int i=0;i<m.exchange.size();i+=skip){
         auto [x,y,a,b]=m.exchange[i];
         Layer w=m.refset;w.reset(a);w.reset(b);w.set(x);w.set(y);
         m.test(w);
      }
      cout<<id<<","<<m.ref.length()<<","<<m.n<<","<<m.candidates.size()<<","<<m.exchange.size()<<","<<m.graphs<<","<<m.impossible<<","<<m.direct_drop<<","<<m.offers<<","<<m.tries<<","<<m.activated<<","<<m.two<<","<<m.bonus<<","<<m.distinct.size()<<","<<m.winning<<","<<seconds()-start<<endl;
   }
}
