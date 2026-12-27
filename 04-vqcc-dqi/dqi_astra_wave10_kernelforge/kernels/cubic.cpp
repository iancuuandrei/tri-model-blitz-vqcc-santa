// SPDX-License-Identifier: Apache-2.0
// The other usual reciprocal tower. Adjugate x^20, norm x^21 in GF(4).
#define main oldmain
#include "quotient.cpp"
#undef main
#include <map>
#include <set>
int fmul(int a,int b){int c=0;for(;b;b>>=1){if(b&1)c^=a;a*=2;if(a>=64)a^=0x43;}return c;}
int power(int x,int n){int y=1;for(;n;n>>=1){if(n&1)y=fmul(y,x);x=fmul(x,x);}return y;}
unsigned wedge(U v){
 unsigned s=0;int k=0;
 for(int i=1;i<6;i++)for(int j=0;j<i;j++)
  s|=unsigned((v>>((1<<i)+(1<<j))^v>>(1<<i)^v>>(1<<j)^v)&1)<<k++;
 return s;
}
struct Fac{U table;int a,b;};
vector<Fac> all[512];
struct Gate{int a,b;U table;};
int main(){
 U adj[6]{},norm[6]{},v[64]{};set<int> values;
 for(int i=0;i<64;i++){
    int c=power(i,20),t=power(i,21);values.insert(t);
    assert(power(t,4)==t&&fmul(c,fmul(t,t))==power(i,62));
    for(unsigned j=0;j<6;j++){
       X[j]|=U(i>>j&1)<<i;adj[j]|=U(c>>j&1)<<i;norm[j]|=U(t>>j&1)<<i;
       Z[j]|=U(power(i,62)>>j&1)<<i;
    }
 }
 for(int i=1;i<64;i++)v[i]=v[i&(i-1)]^X[countr_zero(unsigned(i))];
 Basis Y,nonlin;
 for(U x:adj)assert(Y.add(wedge(x)));
 vector<U> norm2;
 for(U x:norm)if(nonlin.add(x))norm2.push_back(x);
 assert(values.size()==4&&norm2.size()==2);
 int index[9]{},n=0;
 for(int i=0;i<15;i++)if(!Y.b[i])index[n++]=i;
 assert(n==9);
 for(int a=1;a<64;a++)for(int b=a+1;b<64;b++)if((a^b)>b){
   U q=v[a]&v[b],r=Y.reduce(wedge(q)).first;
   int key=0;for(int i=0;i<9;i++)key|=int(r>>index[i]&1)<<i;
   all[key].push_back({q,a,b});
 }
 assert(all[0].empty());
 map<int,int> sizes;int mult[512]{};
 for(int i=1;i<512;i++){mult[i]=all[i].size();sizes[mult[i]]++;}
 cout<<"adjugate_dim 6 norm_dim 2 quotient_dim 9 "<<endl;
 for(auto [k,num]:sizes)cout<<"multiplicity "<<k<<" count "<<num<<endl;
 long long tried[4]{},sol[4]{};
 vector<vector<Fac>> spaces;
 auto test=[&](int dim,int u,int v,int w){
    tried[dim]++;
    int elements[8]={0,u,v,u^v,w,u^w,v^w,u^v^w};
    int c=0;for(int k=1;k<(1<<dim);k++)c+=mult[elements[k]];
    if(c<dim+6)return;
    Basis B;vector<Fac> gates;
    for(int k=1;k<(1<<dim);k++)for(auto t:all[elements[k]])if(B.add(wedge(t.table)))gates.push_back(t);
    if(B.rank==dim+6){
       sol[dim]++;
       for(U y:adj)assert(!B.reduce(wedge(y)).first);
       if(dim==2)spaces.push_back(gates);
    }
 };
 for(int x=1;x<512;x++){
    test(1,x,0,0);
    for(int y=x+1;y<512;y++)if((x^y)>y){
        test(2,x,y,0);
        for(int z=y+1;z<512;z++)if((z^x)>z&&(z^y)>z&&(z^x^y)>z)test(3,x,y,z);
    }
 }
 for(int i=1;i<=3;i++)cout<<"products "<<6+i<<" subspaces "<<tried[i]<<" solutions "<<sol[i]<<endl;
 if(!spaces.empty()){
    cout<<"first";for(auto t:spaces.front())cout<<" ("<<t.a<<","<<t.b<<")";cout<<endl;
 }
 assert(!sol[1]&&sol[2]==1120&&sol[3]);
 assert(spaces.size()==sol[2]);
 int found=0;long long usable=0;
 for(auto& space:spaces){
   vector<U> s(X,X+6);for(auto t:space)s.push_back(t.table);
   Basis b;for(auto u:s)assert(b.add(u));for(int i=0;i<2;i++)assert(b.add(norm2[i],1<<i));
   for(auto z:Z)assert(b.add(z));
   // Check for a productive first bit of the norm in S+norm.
   b=Basis{};for(auto u:s)assert(b.add(u));for(int i=0;i<2;i++)assert(b.add(norm2[i],1<<i));
   U a=0;bool ok=false;
   for(unsigned i=1;i<16384;i++){
     a^=s[countr_zero(i)]; Basis t=b;
     for(U u:s){
        U z=a&u;auto [r,h]=t.reduce(z);
        if(!r&&h){ok=true;usable++;break;}
        if(r)t.add(r,h);
     }
   }
   if(ok)found++;
 }
 cout<<"spans_with_first_norm_gate "<<found<<" admissible_controls "<<usable<<endl;
}