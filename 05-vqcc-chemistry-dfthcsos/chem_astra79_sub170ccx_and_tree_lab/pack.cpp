// Meet in the middle for disjoint even low-slice XOR checks, respecting (rho,b).
#include <vector>
#include <random>
#include <algorithm>
#include <cstdint>
#include <array>
#include <unordered_map>
#include <bit>
using namespace std;
struct Four{ int a[4]; };
struct Task{int h,start,B;};
extern "C" __declspec(dllexport) int layout(int n,int width,int m,int count,int size,int seed,int tries,const uint32_t*delta,int* order){
  mt19937 gen(seed);
  auto block=[width](int a){return a<76?0:1+(a-76)/width;};
  int nb=block(n-1)+1; int half=size/2;
  vector<Task> tasks;
  for(int h=0;h<n/16;h++)for(int k=0;k<count;k++){
    int pos=16*h+3+k*size;
    tasks.push_back({h,pos,block(pos)!=block(pos+size-1)});
  }
  int best=0;
  vector<vector<int>>pool(nb);
  for(int t=0;t<tries;t++){
    for(auto&v:pool)v.clear();
    for(int i=0;i<n;++i){pool[block(i)].push_back(i);order[i]=-1;}
    for(auto&v:pool)shuffle(v.begin(),v.end(),gen);
    shuffle(tasks.begin(),tasks.end(),gen);
    stable_sort(tasks.begin(),tasks.end(),[](auto&a,auto&b){return a.B>b.B;});
    int done=0;
    for(auto task:tasks){
      int first=task.start;int b=block(first);
      array<int,8> bins;
      for(int i=0;i<size;i++)bins[i]=block(first+i);
      shuffle(bins.begin(),bins.begin()+size,gen);
      Four ans[2];
      auto sample=[&](int side,Four& f)->uint32_t{
        uint32_t s=0;
        for(int j=0;j<half;j++){
          auto&v=pool[bins[side*half+j]];
          int x;
          do{x=v[gen()%v.size()];}while(find(f.a,f.a+j,x)!=f.a+j);
          f.a[j]=x;s^=delta[x+(width==63?task.h*n:0)];
        }
        return s;
      };
      bool ok=false;
      int samples=12*(1<<((m+1)/2));
      if(samples>1200000)samples=1200000;
      unordered_map<uint32_t,Four> seen;
      seen.reserve(samples/5);
      for(int it=0;it<samples&&!ok;it++){
        Four a{},d{};
        auto x=sample(0,a);
        seen[x]=a;
        auto y=sample(1,d);
        auto hit=seen.find(y);
        if(hit==seen.end())continue;
        a=hit->second; ok=true;
        for(int j=0;j<half;j++)for(int l=0;l<half;l++)if(a.a[j]==d.a[l])ok=false;
        if(ok){ans[0]=a;ans[1]=d;}
      }
      if(!ok)break;
      for(int j=0;j<size;j++){
        int x=ans[j/half].a[j%half];
        auto&v=pool[block(x)];
        auto it=find(v.begin(),v.end(),x); *it=v.back();v.pop_back();
        for(int z=first;z<first+size;z++)if(order[z]<0&&block(z)==block(x)){order[z]=x;break;}
      }
      done++;
    }
    best=max(best,done);
    if(done!=(int)tasks.size())continue;
    for(int z=0;z<n;z++)if(order[z]<0){auto&v=pool[block(z)];order[z]=v.back();v.pop_back();}
    return 0;
  }
  return (int)tasks.size()-best;
}