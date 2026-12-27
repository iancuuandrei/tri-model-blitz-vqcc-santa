// SPDX-License-Identifier: Apache-2.0
// Packed binary elimination of the *polar* moment equations of 1..6 rows.
// No bit of the unknown polynomial D enters the search.
#define main survey_main
#include "schedule.cpp"
#undef main
#include <cstring>
#include <memory>
#include <chrono>
constexpr int maxword=296;
struct alignas(64) Row { U u[maxword]; };
static Row mat[maxword*64+1];
static int owner[maxword*64];
static int where[maxword*64];
static const int norm_exp[6]={0,273,91,364,182,728};
int runs(const Vec& xs,int k,bool norms,string order,bool full=false){
  auto t0=chrono::steady_clock::now();
  vector<pair<int,int>> eqs;
  for(int d:{1,3,5}){
    if(d>1&&!norms)break;
    for(int e=0;e<=35*(1+(1<<d));e++)eqs.emplace_back(d,e);
  }
  int top=(eqs.size()*12+63)/64;assert(top<=maxword);
  memset(owner,0,sizeof(owner));
  int id=0,used=0,free_row=0;
  Schedule list;
  vector<array<int,3>> items;
  for(int j=0;j<(int)xs.size();j++){
    for(int z=0;z<k;z++){
      int row_id=free_row;
      int left=++id;
      Row* v=mat+row_id;
      fill_n(v->u,top,0);
      int p=0;
      for(auto [d,e]:eqs){
        int w=norms?(1+(1<<d))*norm_exp[z]:z;
        U a=F[(w+L[xs[j]]*e)%n];
        v->u[p/64]|=a<<(p%64);
        if(p%64>52)v->u[p/64+1]|=a>>(64-p%64);
        p+=12;
      }
      int a=top-1;
      while(true){
        while(a>=0&&!v->u[a])a--;
        if(a<0){
          list.push_back({(left-1)/k,j});free_row=row_id;
          break;
        }
        int q=a*64+63-__builtin_clzll(v->u[a]);
        if(!owner[q]){
          owner[q]=left;where[q]=row_id;free_row=++used;
          break;
        }
        if(owner[q]<left){
          swap(owner[q],left);swap(where[q],row_id);
          v=mat+row_id;
        }
        const Row* src=mat+where[q];
        assert(v!=src);
        for(int w=0;w<=a;w++)v->u[w]^=src->u[w];
      }
    }
  }
  // Sorting decreasing starts within equal right endpoints is harmless.
  // Leave their order unchanged to reproduce scalar refinement.
  assert(used+(int)list.size()==id);
  int minlen=(int)xs.size()+1,l106=0,l316=0,l1156=0;
  for(auto [l,r]:list){
    int len=r-l+1;
    minlen=min(minlen,len);
    l106+=len<=106;l316+=len<=316;l1156+=len<=1156;
  }
  assert(!l106);
  if(norms&&k<=3)assert(l1156==0);
  if(norms&&k<=5)assert(l316==0);
  cout<<order<<','<<(norms?"F4":"trace")<<','<<k<<','<<xs.size()<<','<<used<<','<<list.size()<<','<<minlen<<','<<l316<<','<<l1156;
  for(int lanes:{14,20,25})cout<<','<<countplan(list,lanes);
  cout<<endl;
  cerr<<order<<" "<<norms<<" "<<k<<" "<<chrono::duration<double>(chrono::steady_clock::now()-t0).count()<<" seconds"<<endl;
  if(norms&&k==6&&full)assert(used==12416);
  return used;
}
int main(int argc,char**argv){
  columns();
  string what=argc>1?argv[1]:"all";
  cout<<"order,rows,k,points,rank,relations,min_span,le316,le1156,W14,W20,W25"<<endl;
  vector<pair<string,Vec>> orders{{"fft",flat(1)},{"cyclic",power(4095)},{"H117",power(117)},{"H195",power(195)},{"H273",power(273)},{"H315",power(315)},{"H455",power(455)}};
  if(what=="all"||what=="traces")for(auto& [nm,v]:orders)for(int k=1;k<=6;k++)runs(v,k,false,nm);
  if(what=="all"||what=="norms")for(auto& [nm,v]:orders)for(int k=1;k<=6;k++)runs(v,k,true,nm);
  if(what=="all"||what=="full"){
    Vec x(4095);iota(x.begin(),x.end(),1);runs(x,6,true,"full",true);
  }
  return 0;
}


