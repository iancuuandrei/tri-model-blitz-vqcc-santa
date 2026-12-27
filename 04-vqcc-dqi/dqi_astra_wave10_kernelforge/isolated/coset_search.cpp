// SPDX-License-Identifier: Apache-2.0
// Exhaustive search through the 8-flats containing the native FFT-32 subspace.
// Translation preserves all 106 power checks. A flag that maximizes the rank
// defect at dimension eight is extended to full-field orders and ranked.
#define main survey_main
#include "schedule.cpp"
#undef main
int main(int argc,char**argv){
  columns();
  H[0].a[0]=1;
  int trials=argc==1?70:atoi(argv[1]);
  vector<Vec> good;
  int peak=0;Vec hist(257);
  auto gen=[](Vec u, int v){
    if(find(u.begin(),u.end(),v)!=u.end())return u;
    int m=int(u.size());
    for(int k=0;k<m;k++)u.push_back(v^u[k]);
    return u;
  };
  auto flag=[&](auto&& fun,const Vec& v,int prev)->void{
    if(v.size()==8){
      Vec xs;
      for(int a:v)for(int j=0;j<32;j++)xs.push_back(a*32+j);
      int c=spans(xs).size();hist[c]++;
      if(c>peak){peak=c;good.clear();}
      if(c==peak)good.push_back(v);
      return;
    }
    for(int u=prev+1;u<128;u++){
      bool ok=true; for(int z:v)if((u^z)<u)ok=false;
      if(ok)fun(fun,gen(v,u),u);
    }
  };
  flag(flag,Vec{0},0);
  assert(accumulate(hist.begin(),hist.end(),0)==11811);
  for(int j=0;j<=256;j++)if(hist[j])cerr<<j<<" relations in "<<hist[j]<<" spaces"<<endl;
  mt19937 rng(1540982);
  int best=-1;
  auto test=[&](Vec v){
    for(int k=1;k<128;k++)v=gen(v,k);
    auto xs=expand(v,32);
    int val=countplan(spans(xs),14);
    if(val>best){
      best=val;
      ofstream out("receipts/chosen_cosets.txt");
      for(int a:v)out<<a<<" ";out<<endl;
      emit("flag"+to_string(val),xs);
      cerr<<"new best "<<val<<endl;
    }
    return val;
  };
  test({0});
  shuffle(good.begin(),good.end(),rng);
  for(int i=0;i<min(trials,(int)good.size());i++)test(good[i]);
  for(int t=0;t<trials;t++){
    Vec u=good[rng()%good.size()];
    shuffle(u.begin(),u.end(),rng);
    test(u);
  }
  for(int t=0;t<trials;t++){
    Vec u;
    ifstream in("receipts/chosen_cosets.txt");
    int a;while(in>>a)u.push_back(a);in.close();assert(u.size()==128);
    int k=1<<(rng()%4);
    int high=(rng()%(128/(k*2)))*2*k;
    for(int j=high;j<128;j+=2*k)if(rng()%2)swap_ranges(u.begin()+j,u.begin()+j+k,u.begin()+j+k);
    test(u);
  }
  return 0;
}
