// SPDX-License-Identifier: Apache-2.0
// Test all 2D raw-product subspaces for an at-most-9 gate mixed final layer.
// For each output mask compute its exact minimum alternating rank modulo
// Boolean identities of the eleven available signals.
#define main preliminary_main
#include "quotient.cpp"
#undef main
#include <map>
#include <algorithm>
#include <string>
using namespace std;
struct Quot{
 U b[64]{},p[64]{};
 U add(U x,U m=0){
  while(x){int i=countr_zero(x);
   if(!b[i]){b[i]=x;p[i]=m;return 0;}
   x^=b[i];m^=p[i];
  }return m;
 }
 U solve(U x){
  U m=0;
  while(x){int j=countr_zero(x);assert(b[j]);x^=b[j];m^=p[j];}
  return m;
 }
};
U form(int m){U r=0;for(int j=0;j<6;j++)if(m>>j&1)r^=P[j];return r;}
int weight(U c){
 unsigned a[11]{};
 for(int i=1;i<11;i++){a[i]|=unsigned(c)&((1<<i)-1);c>>=i;
  for(unsigned v=a[i];v;v&=v-1)a[countr_zero(v)]^=1u<<i;}
 unsigned b[11]{};int d=0;
 for(unsigned x:a){
  while(x){int j=countr_zero(x);if(!b[j]){b[j]=x;d++;break;}x^=b[j];}
 }
 assert(!(d&1));return d/2;
}
#include "triads.inc"
int main(int argc,char**argv){
 init();
 int seen=0,passed=0,unchecked=0,orbit=0;
 FILE* uncertain=fopen("receipts/narrow-open.txt","w");
 int xw[32768]{};
 for(int a=1;a<64;a++)for(int b=a+1;b<64;b++)if((a^b)>b){
   int r=0,k=0;for(int u=0;u<6;u++)for(int v=0;v<u;v++)r|=((((a>>u)&(b>>v))^((b>>u)&(a>>v)))&1)<<k++;
   xw[r]=64*a+b;
 }
 auto assign=[&](int a){U z=0;for(int i=0;i<6;i++)if(a>>i&1)z^=X[i];return z;};
 map<int,int>dims,counts,ph;
 int low=1000;
 FILE* file=argc>1?fopen(argv[1],"r"):nullptr;
 if(argc>1)assert(file);
 do{
 if(file){
   int w=0;if(fscanf(file,"%d",&w)!=1)break;
   for(int i=0;i<6;i++){
      if(i)assert(fscanf(file,"%d",&w)==1);
      int ab=xw[w];assert(ab);P[i]=assign(ab>>6)&assign(ab&63);
   }
 }
 cout<<"orbit "<<++orbit<<endl;
 for(int a=1;a<64;a++)for(int b=a+1;b<64;b++)if((a^b)>b){
  U t[11]={X[0],X[1],X[2],X[3],X[4],X[5],W[0],W[1],W[2],form(a),form(b)};
  Quot Q;for(U f:t)Q.add(f);
  vector<U> ker={0};int k=0;
  for(int j=0;j<11;j++)for(int i=0;i<j;i++){
   auto h=Q.add(t[j]&t[i],1ull<<k++);
   if(h){int n=ker.size();for(int j=0;j<n;j++)ker.push_back(h^ker[j]);}
  }
  int null=bit_width(ker.size())-1;dims[null]++;
  U z[6];for(int j=0;j<6;j++)z[j]=Q.solve(Z[j]);
  seen++;
  int cnt[6]{},sum=0;Basis B;
  if(null>16){cout<<"large nullity "<<null<<endl;return 2;}
  for(int h=1;h<64;h++){
   U w=0;for(int j=0;j<6;j++)if(h>>j&1)w^=z[j];
   int best=6;
   for(U x:ker){best=min(best,weight(w^x));if(best<=2)break;}
   assert(best>=2&&best<=3);
   cnt[best]++;sum+=best;if(best<=2)B.add(h);
  }
  counts[cnt[2]]++;ph[B.rank]++;low=min(low,sum);
  if(B.rank>=2){
   passed++;if(cnt[2]==2){if(argc<=2)search9(t,a,b);}else{
    unchecked++;fprintf(uncertain,"%d %d %d %d",orbit,a,b,cnt[2]);
    for(U q:t)fprintf(uncertain," %llu",(unsigned long long)q);
    fprintf(uncertain,"\n");fflush(uncertain);
   }

  }
 }
 }while(file);
 fclose(uncertain);
 cout<<"separate_cases "<<unchecked<<endl;
 cout<<"planes "<<seen<<" survivors "<<passed<<" low "<<low<<endl;
 for(auto [k,v]:dims)cout<<"nullity "<<k<<" count "<<v<<endl;
 for(auto [k,v]:counts)cout<<"weight2 "<<k<<" count "<<v<<endl;
 for(auto [k,v]:ph)cout<<"weight2_dimension "<<k<<" count "<<v<<endl;
}