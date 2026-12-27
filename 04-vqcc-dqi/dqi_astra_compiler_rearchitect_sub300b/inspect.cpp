// SPDX-License-Identifier: Apache-2.0
#include "stream.h"
int main(int argc,char**argv){
 Data d(argv[1]);auto w=new Witness(d),v=new Witness(d,true);
 int pts[]={38302206,47690047,47766177,52824655,52824819,52890819,53881272,58572895,58999957,61635230};
 Ids zeroat{},type{},recent{},other{},init{},tz{}; W born;
 vector<W> bb;W a;
 for(int h:d.s)a[h]=1;
 for(int i=0;i<N;i++){
   auto o=d.op(i);auto[x,y,z]=o.w;
   if(binary_search(begin(pts),end(pts),i)){
     printf("\n%d ",i);
     for(int h=0;h<Q;h++)if(a[h]&&!(w->q[h]|v->q[h]))printf("%d:%d/%d/%d/%d ",h,zeroat[h],tz[h],recent[h],type[h]);
   }
   if(o.t==129)bb.push_back(a);else if(o.t==1){a|=bb.back();bb.pop_back();}
   else {
    switch(o.t&127){
     case 17:a[x]=1;break;case 18:case 80:if(o.t<128)a[x]=0;break;
     case 33:if(a[x])a[y]=1;break;
     case 34:if(o.t<128){bool z=a[x];a[x]=a[y];a[y]=z;}else a[x]=a[y]=a[x]||a[y];break;
     case 49:if(a[x]&&a[y])a[z]=1;break;
     case 50:if(a[x])a[y]=a[z]=a[y]||a[z];break;
    }
   }
   w->step(o);v->step(o);
   for(int k=0;k<o.k;k++){int h=o.w[k];recent[h]=i;type[h]=o.t;
     if(w->q[h]|v->q[h])born[h]=true;
     else if(born[h]){zeroat[h]=i;tz[h]=o.t;born[h]=false;}
   }
 }
}
