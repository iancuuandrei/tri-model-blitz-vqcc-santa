// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cmath>
#include <array>
using namespace std;
struct sub { double d;int mask;array<int,4> v;bool operator<(const sub& z)const{return d<z.d;} };
extern "C" __declspec(dllexport) double bank(int n,int m,const int* sets,const float* price,const float* penalty,int* perm){
 // The full-bank assignment may use a bounded branch search. Only complete
 // permutations respecting the input sector penalties are returned.
 int count=n==16?3:2;
 int g[4][5]={{0,1,8,9},{2,3,10,11},{4,5,12,13},{6,7,14,15}};
 if(n==13){g[2][0]=4;g[2][1]=5;g[2][2]=6;g[2][3]=7;g[2][4]=12;}
 vector<sub> choices[3];
 for(int i=0;i<m;i++){
   array<int,4> a;int mask=0;
   for(int j=0;j<4;j++){a[j]=sets[4*i+j];mask|=1<<a[j];}
   for(int x=0;x<count;x++){
     sub r={1.e25,mask,a};
     do{
       double v=price[i];
       for(int j=0;j<4;j++)v+=penalty[g[x][j]*n+a[j]];
       if(v<r.d){r.v=a;r.d=v;}
     }while(next_permutation(a.begin(),a.end()));
     if(r.d<1.e18)choices[x].push_back(r);
   }
 }
 for(int j=0;j<count;j++)sort(choices[j].begin(),choices[j].end());
 double best=1.e25;int take[16];int scans=0;
 auto leaf=[&](int used,double total){
   int a[5],r=0;
   for(int j=0;j<n;j++)if(!(used>>j&1))a[r++]=j;
   do {
     double v=total;
     for(int j=0;j<r;j++)v+=penalty[g[count][j]*n+a[j]];
     if(v<best){
       for(int j=0;j<r;j++)take[g[count][j]]=a[j];
       copy_n(take,n,perm);best=v;
     }
   }while(next_permutation(a,a+r));
 };
 for(auto& u:choices[0]){
   if(u.d+choices[1][0].d>=best)break;
   for(int j=0;j<4;j++)take[g[0][j]]=u.v[j];
   for(auto& v:choices[1]){
     if(u.mask&v.mask)continue;
     double t=u.d+v.d;
     if(t>=best)break;
     for(int j=0;j<4;j++)take[g[1][j]]=v.v[j];
     if(count==2){leaf(u.mask|v.mask,t);continue;}
     for(auto& w:choices[2]){
       if(++scans>5000000 && best<1.e18)return best;
       if(t+w.d>=best)break;
       if((u.mask|v.mask)&w.mask)continue;
       for(int j=0;j<4;j++)take[g[2][j]]=w.v[j];
       leaf(u.mask|v.mask|w.mask,t+w.d);
     }
   }
 }
 return best;
}

