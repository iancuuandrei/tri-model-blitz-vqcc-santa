// SPDX-License-Identifier: Apache-2.0
// Enumerate every low-weight simplex representation of the norm's alternating part.
#define main preliminary_main
#include "quotient.cpp"
#undef main
#include <map>
#include <set>
using namespace std;
struct Red {
 U v[64]{};int p[64]{};int rank=0;
 int add(U x,int m=0){
  while(x){int i=countr_zero(x);if(!v[i]){v[i]=x;p[i]=m;rank++;return 0;}
   x^=v[i];m^=p[i];}
  return m;
 }
};
int wedge(U x){
 int k=0,r=0;
 for(int i=0;i<6;i++)for(int j=0;j<i;j++){
  int ij=(1<<i)|(1<<j);
  r|=int(((x>>ij)^(x>>(1<<i))^(x>>(1<<j))^x)&1)<<k++;
 }
 return r;
}
U lin(int a){U t=0;for(int j=0;j<6;j++)if(a>>j&1)t^=X[j];return t;}
int mul64(int i,int j){
 int a=i&7,b=i>>3,c=j&7,d=j>>3;
 int l=mul(b,d);
 return (mul(a,c)^mul(5,l))|((mul(a,d)^mul(b,c)^l)<<3);
}
int rref(array<int,6> &x){
 int n=0;
 for(int bit=14;bit>=0;bit--){
  int j=n;while(j<6&&!(x[j]>>bit&1))j++;
  if(j==6)continue;
  swap(x[n],x[j]);
  for(int i=0;i<6;i++)if(i!=n&&(x[i]>>bit&1))x[i]^=x[n];
  n++;
 }
 return n;
}
int main(){
 init();
 U truth[1<<15]{};
 vector<int> all;
 for(int a=1;a<64;a++)for(int b=a+1;b<64;b++)if((a^b)>b){
  U v=lin(a)&lin(b);int w=wedge(v);
  assert(w&&!truth[w]);truth[w]=v;all.push_back(w);
 }
 assert(all.size()==651);
 int mask[8]{};
 using Tri=array<int,3>;
 vector<Tri> list[8];
 static vector<pair<int,int>> lut[8][1<<15]; // use static storage below on Windows
 for(int m=1;m<8;m++){
  for(int j=0;j<3;j++)if(m>>j&1)mask[m]^=wedge(N[j]);
  for(int a:all)for(int b:all)if(a<b){
   int c=a^b^mask[m];if(c<=b||!truth[c])continue;
   list[m].push_back({a,b,c});
   lut[m][a].push_back({b,c});lut[m][b].push_back({a,c});lut[m][c].push_back({a,b});
  }
  assert(list[m].size()==1120);
 }
 using Code=array<int,6>;
 map<Code,Code> spaces;
 int total=0;
 for(int missing=1;missing<8;missing++){
  vector<int> lo;
  for(int j=1;j<8;j++)if(popcount(unsigned(j&missing))&1)lo.push_back(j);
  assert(lo.size()==4&&(lo[0]^lo[1]^lo[2])==lo[3]);
  int num=0;
  for(auto tri:list[lo[0]]) {
   sort(tri.begin(),tri.end());
   do{
    auto [a,b,c]=tri;
    for(auto [d,e]:lut[lo[1]][a])for(int j=0;j<2;j++){
     swap(d,e);
     int f=mask[lo[2]]^b^d;
     if(!truth[f])continue;
     assert((c^e^f)==mask[lo[3]]);
     Code h={a,b,c,d,e,f},s=h;
     assert(rref(h)==6);
     num++;total++;
     spaces[h]=s;
    }
   }while(next_permutation(tri.begin(),tri.end()));
  }
  cout<<"missing "<<missing<<" supports "<<num<<endl;
 }
 if(FILE* f=fopen("receipts/norm-planes.txt","w")){
  for(const auto &[basis,gen]:spaces){
    for(auto g:gen)fprintf(f,"%d ",g);
    fprintf(f,"\n");
  }
  fclose(f);
 }
 cout<<"total "<<total<<" distinct_spans "<<spaces.size()<<endl;
 set<Code> visited;
 FILE *reps=fopen("receipts/orbit-planes.txt","w");assert(reps);
 int tested=0,passed=0;
 for(auto&entry:spaces){
  if(visited.count(entry.first))continue;
  auto s=entry.second;
  for(int x:s)fprintf(reps,"%d ",x);fprintf(reps,"\n");
  vector<U> v(X,X+6);v.insert(v.end(),W,W+3);
  for(int a:s)v.push_back(truth[a]);
  Red B;
  for(U x:v)B.add(x);
  for(int j=0;j<6;j++)B.add(Z[j],1<<j);
  assert(B.rank==21);
  U a=0;
  int ok=0;
  for(unsigned i=1;i<32768;i++){
   a^=v[countr_zero(i)];
   Red D=B;
   for(U b:v)if(D.add(a&b)){ok++;break;}
  }
  tested++;
  for(int f=0;f<6;f++)for(int b=1;b<64;b++){
   Code S{};
   for(int k=0;k<6;k++){
    U v=0;
    for(int x=0;x<64;x++){
     int y=x;for(int l=0;l<f;l++)y=mul64(y,y);
     y=mul64(y,b);
     v|=((truth[s[k]]>>y)&1)<<x;
    }
    S[k]=wedge(v);
   }
   assert(rref(S)==6&&spaces.count(S));
   visited.insert(S);
  }
  cout<<"orbit "<<tested<<" visited "<<visited.size()<<" admissible "<<ok<<endl;
  passed+=ok;
 }
 cout<<"orbits "<<tested<<" allowed_first_controls "<<passed<<" seen "<<visited.size()<<endl;
 assert(visited.size()==spaces.size());fclose(reps);
}