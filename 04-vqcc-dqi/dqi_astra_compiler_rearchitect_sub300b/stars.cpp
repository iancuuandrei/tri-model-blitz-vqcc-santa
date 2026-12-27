// SPDX-License-Identifier: Apache-2.0
#include "stream.h"
// Screen affine-equivalent ANDs and any dependencies with a common binary
// factor, even if it is the XOR of the two written controls.
struct Item { U u,v;int t,op; };
int main(){
 vector<Item> edges;edges.reserve(900000);
 char line[1024],s[128];FILE*f=fopen("gates.csv","r");fgets(line,sizeof line,f);
 int total=0,lin=0;map<pair<U,U>,int> seen;
 FILE*fo=fopen("star_candidates.csv","w");fprintf(fo,"earlier,last,op,type\n");
 while(fgets(line,sizeof line,f)){
   int i,op,t,x,y,z,g,l,c,w,p,q;U a,b;
   assert(sscanf(line,"%d,%d,%127[^,],%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%llx,%llx",&i,&op,s,&t,&x,&y,&z,&g,&l,&c,&w,&p,&q,&a,&b)==15);
   if(t!=49||g)continue;
   total++;a>>=1;b>>=1;U v[]={a,b,a^b};sort(v,v+3);
   if(!v[0]){lin++;continue;}
   auto [it,ok]=seen.emplace(make_pair(v[0],v[1]),i);
   if(!ok){if(q<0)fprintf(fo,"%d,%d,%d,affine\n",it->second,i,op);continue;}
   for(int k=0;k<3;k++)edges.push_back({v[k],v[k==0],i,op});
 }
 fclose(f);sort(edges.begin(),edges.end(),[](auto&a,auto&b){return a.u!=b.u?a.u<b.u:a.t<b.t;});
 int groups=0,maxd=0,dep=0,two=0;set<int> extra;
 for(int i=0,j;i<int(edges.size());i=j){
   j=i+1;while(j<int(edges.size())&&edges[j].u==edges[i].u)j++;
   groups++;two+=j-i>=2;maxd=max(j-i,maxd);
   U basis[64]={};
   for(int k=i-1;k<j;k++){
      U x=k<i?edges[i].u:edges[k].v;
      while(x){int h=__builtin_ctzll(x);if(!basis[h]){basis[h]=x;break;}x^=basis[h];}
      if(!x){dep++;extra.insert(edges[k].t);fprintf(fo,"%d,%d,%d,linear_candidate\n",edges[i].t,edges[k].t,edges[k].op);}
   }
 }
 fclose(fo);
 FILE*r=fopen("stars.json","w");
 fprintf(r,R"({"unguarded_CCX":%d,"projected_degenerate":%d,"affine_distinct":%d,"groups":%d,"multi":%d,"max":%d,"extra_defects":%d,"extra_targets":%d})",total,lin,int(seen.size()),groups,two,maxd,dep,int(extra.size()));fclose(r);
}
