// SPDX-License-Identifier: Apache-2.0
// Enumerate all 4095^2 rank-one forms modulo a fixed matrix span.
// The 40-bit sort key is only a partition. Equality tests use all 144 bits.
#include <bit>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <map>
#include <algorithm>
#include <cassert>
using namespace std;
using U=uint32_t;
using L=uint64_t;
struct Mat{
 L a[3]{};
 void set(int j){a[j/64]|=1ull<<(j%64);}
 Mat& operator^=(const Mat&x){for(int i=0;i<3;i++)a[i]^=x.a[i];return *this;}
 bool has(int j)const{return (a[j/64]>>(j%64))&1;}
 int last()const{for(int j=2;j>=0;j--)if(a[j])return 64*j+63-countl_zero(a[j]);return -1;}
 bool operator==(const Mat&x)const=default;
 L key()const{
  L q=(a[0]*0x9e3779b97f4a7c15ull)^(a[1]*0xbf58476d1ce4e5b9ull)^(a[2]*0x94d049bb133111ebull);
  return (q^(q<<37)^(q<<13))&~0xffffffull;
 }
};
Mat outer(U a,U b){
 Mat z;
 for(;a;a&=a-1)for(U x=b;x;x&=x-1)z.set(countr_zero(a)*12+countr_zero(x));
 return z;
}
Mat base[144],proj[144];
Mat reduce(Mat m){for(int i=143;i>=0;i--)if(m.has(i))m^=base[i];return m;}
int main(int argc,char**argv){
 assert(argc==3);
 FILE*f=fopen(argv[1],"r");assert(f);
 U a,b,c;int rank=0;
 while(fscanf(f,"%u%u%u",&a,&b,&c)==3){
  auto z=reduce(outer(a,b));int j=z.last();assert(j>=0);base[j]=z;rank++;
 }
 fclose(f);
 for(int j=0;j<144;j++){Mat e;e.set(j);proj[j]=reduce(e);}
 vector<L> v;v.reserve(4095*4095);
 Mat col[12]{};
 for(U i=1;i<4096;i++){
  U r=i^(i>>1);int h=countr_zero(i);
  for(int j=0;j<12;j++)col[j]^=proj[12*h+j];
  Mat p{};
  for(U j=1;j<4096;j++){
   p^=col[countr_zero(j)];U y=j^(j>>1);
   v.push_back(p.key()|(r<<12)|y);
  }
 }
 sort(v.begin(),v.end());
 FILE*out=fopen(argv[2],"w");assert(out);map<int,int> hist;int inside=0;
 for(unsigned i=0;i<v.size();){
  unsigned j=i+1;while(j<v.size()&&(v[i]>>24)==(v[j]>>24))j++;
  if(j==i+1){hist[1]++;i++;continue;}
  vector<pair<Mat,vector<U>>> rows;
  for(unsigned k=i;k<j;k++){
   U u=v[k]&0xffffff;auto q=reduce(outer(u>>12,u&4095));
   if(q.last()<0){inside++;continue;}
   bool ok=false;
   for(auto &[w,list]:rows)if(w==q){list.push_back(u);ok=true;break;}
   if(!ok)rows.push_back({q,{u}});
  }
  for(auto &[w,list]:rows){
   hist[list.size()]++;
   if(list.size()>=4){
    fprintf(out,"%u",U(list.size()));for(U u:list)fprintf(out," %u",u);fprintf(out,"\n");
   }
  }
  i=j;
 }
 fclose(out);int total=inside;
 printf("rank %d members %d\n",rank,inside);
 for(auto [n,count]:hist){printf("size %d count %d\n",n,count);total+=n*count;}
 assert(total==4095*4095);
}