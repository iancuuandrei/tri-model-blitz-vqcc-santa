// SPDX-License-Identifier: Apache-2.0
#define main preliminary_main
#include "quotient.cpp"
#undef main
#include <map>
#include <set>
#include <fstream>
#include <algorithm>
struct Entry{ U key=0,labels=0; };
constexpr int HH=1<<21;
static Entry dict[HH];
void search9(U*t,int a,int b,int number){
 fill(dict,dict+HH,Entry{});
 auto get=[](U key)->Entry&{
  int i=int((key*0x9E3779B97F4A7C15ULL)>>(64-21));
  while(dict[i].key&&dict[i].key!=key)i=(i+1)&(HH-1);
  return dict[i];
 };
 Basis B;
 for(int i=0;i<11;i++)assert(B.add(t[i]));
 for(int j=0;j<6;j++)assert(B.add(Z[j],1<<j));
 U tab[8][256]{},v[2048]{};
 for(int i=0;i<8;i++)for(U j=0;j<256;j++){
  auto [r,m]=B.reduce(j<<(8*i));int k=6;U val=m;
  for(int z=0;z<64;z++)if(!B.b[z]){val|=((r>>z)&1)<<k;k++;}
  tab[i][j]=val;
 }
 for(int i=1;i<2048;i++)v[i]=v[i&(i-1)]^t[countr_zero(unsigned(i))];
 vector<U> keys,rep;
 for(int i=1;i<2048;i++)for(int j=i+1;j<2048;j++)if((i^j)>j){
  U s=v[i]&v[j],z=0;
  for(int u=0;u<8;u++,s>>=8)z^=tab[u][s&255];
  if(!(z>>6)){assert(z==0);continue;}
  auto &g=get(z>>6);if(!g.key){keys.push_back(z>>6);g.key=z>>6;}
  U bit=1ull<<(z&63);
  if(popcount(g.labels)==1&&!(g.labels&bit))rep.push_back(g.key);
  g.labels|=bit;

 }

 long long dim1=0,dim2=0,dim3=0,found=0;
 auto rank=[&](U x,U y,U w){
    Basis D;
    for(int i=1;i<(w?8:4);i++){
       U u=(i&1?x:0)^(i&2?y:0)^(i&4?w:0);
       for(U f=get(u).labels;f;f&=f-1)D.add((U(countr_zero(f))<<3)|i);
    }
    if(D.rank==9){
       if(!found)cout<<"witness "<<a<<" "<<b<<" "<<x<<" "<<y<<" "<<w<<endl;
       found++;
    }
    return D.rank;
 };
 map<U,vector<U>> near;
 auto adj=[&](U x)->const vector<U>&{
    if(!near.count(x)){
       auto &list=near[x];
       for(U q:keys)if(q<(q^x)&&get(q^x).key)list.push_back(q);
    }
    return near[x];
 };
 for(U x:rep){
    assert(popcount(get(x).labels)<=3);
    if(popcount(get(x).labels)==3){
       // At most six single directions outside one repeated class.
       for(U y:adj(x))for(U w:adj(x))if(y<w&&get(y^w).key&&get(x^y^w).key){
          dim1++;rank(x,y,w);
       }
    }
    for(U y:rep)if(y>x){
       U z=x^y;
       int r=rank(x,y,0);
       if(r>=5){
          assert(r<=7);
          for(U h:{x,y,z}){
             if(r<=6&&h!=x)continue;
             for(U q:adj(h))if(q!=x&&q!=y&&q!=z){
                if(r==5&&(!get(q^y).key||!get(q^z).key))continue;
                if(r==6&&!get(q^y).key&&!get(q^z).key)continue;
                dim2++;rank(x,y,q);
             }
          }
       }
       for(U w:rep)if(w>y&&w!=z){
          dim3++;rank(x,y,w);
       }
    }
 }
 cout<<"case "<<a<<" "<<b<<" repeated "<<rep.size()<<" checks "<<dim1<<" "<<dim2<<" "<<dim3<<" covers "<<found<<endl;
}
int main(int argc,char**argv){
 init();ifstream in(argv[1]);assert(in);int orbit,a,b,w;U t[11];
 while(in>>orbit>>a>>b>>w){for(U&x:t)in>>x;search9(t,a,b,w);}
}