// SPDX-License-Identifier: Apache-2.0
// Exact test for a 6-product completion after the GF(8) norm and inverse.
#define main preliminary_main
#include "quotient.cpp"
#undef main
#include <string>
struct Fast {
 U piv[64]{};int tag[64]{};int r=0;
 int add(U x,int m=0){
  while(x){int i=countr_zero(x);if(!piv[i]){piv[i]=x;tag[i]=m;r++;return 0;}
   x^=piv[i];m^=tag[i];}
  return m;
 }
};
void scan(const string&name,vector<U> v){
 int n=v.size();
 Fast B;
 for(U x:v)B.add(x);
 assert(B.r==n);
 for(int j=0;j<6;j++)B.add(Z[j],1<<j);
 assert(B.r==n+6);
 U a=0,passed=0;
 for(unsigned i=1;i<1u<<n;i++){
  a^=v[countr_zero(i)];
  Fast c=B;
  for(U b:v)if(c.add(a&b)){
   if(++passed==1) cout<<"first allowed L "<<(i^(i>>1))<<" "<<name<<endl;
   break;
  }
 }
 cout<<"space="<<name<<" dim="<<n<<" first_forms="<<((1u<<n)-1)<<" admissible="<<passed<<endl;
}
int main(int argc,char**argv){
 init();
 vector<U> base(X,X+6);base.insert(base.end(),W,W+3);
 auto t=base;t.insert(t.end(),N,N+3);scan("X_W_N",t);
 t=base;t.insert(t.end(),P,P+6);scan("X_W_Raw",t);
 t=base;for(int j=0;j<3;j++)for(int k=3;k<6;k++)t.push_back(X[j]&X[k]);scan("X_W_AllCross",t);
 if(argc>=2){
 t=base;for(int j=0;j<6;j++)for(int k=j+1;k<6;k++)t.push_back(X[j]&X[k]);scan("X_W_AllQuadratic",t);
 }
}