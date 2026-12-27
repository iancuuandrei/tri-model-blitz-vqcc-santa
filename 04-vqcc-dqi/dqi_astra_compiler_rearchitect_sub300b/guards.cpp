// SPDX-License-Identifier: Apache-2.0
#include "stream.h"
struct R{int start,t=0,h=0,mut=0;W seen;};
int main(int argc,char**argv){
 Data d(argv[1]);vector<R> s;int st=0;auto w=new Witness(d);
 FILE*f=fopen("scopes.csv","w");fprintf(f,"stage,begin,end,depth,T,HMR,mutating,used\n");
 for(int i=0;i<N;i++){
   if(i==stages[st].hi)st++;
   auto o=d.op(i);
   if(o.t==129)s.push_back(R{i});
   else if(o.t==1){
      R r=s.back();if(r.mut)fprintf(f,"%s,%d,%d,%d,%d,%d,%d,%d\n",stages[st].name,r.start,i,int(s.size()),r.t,r.h,r.mut,int(r.seen.count()));s.pop_back();
   }else if(o.k)for(auto&r:s){
      if(o.k==3)r.t++;if((o.t&127)==80)r.h++;if((o.t&15)||(o.t&127)==80)r.mut++;
      for(int j=0;j<o.k;j++)r.seen[o.w[j]]=true;
   }
 }
 fclose(f);
}