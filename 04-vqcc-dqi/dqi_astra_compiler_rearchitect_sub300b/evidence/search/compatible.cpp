// SPDX-License-Identifier: Apache-2.0
// Cross-check first-half quotient planes with all admissible second-half bases.
#include <bit>
#include <array>
#include <iostream>
#include <vector>
#include <map>
#include <algorithm>
#include <fstream>
#include <string>
#include <sstream>
#include <cassert>
using namespace std;
struct Basis{
 unsigned pivot[24]={},n=0;
 void add(unsigned x){
   while(x){int j=countr_zero(x);if(!pivot[j]){pivot[j]=x;n++;return;}x^=pivot[j];}
 }
};
struct Product{unsigned k,a,b,m;};
using Triple=array<unsigned,3>;
unsigned long long sub(Triple r){
 unsigned long long m=0;
 for(unsigned i=1;i<8;i++){
   unsigned x=0;for(int j=0;j<3;j++)if(i>>j&1)x^=r[j];
   m|=1ull<<x;
 }
 return m;
}
int main(int argc,char**argv){
 map<unsigned long long,vector<Triple>> valid;
 ifstream ins("tmp/cuts.txt");
 Triple t,u;while(ins>>t[0]>>t[1]>>t[2]>>u[0]>>u[1]>>u[2])valid[sub(t)].push_back(u);
 assert(valid.size()==1395);
 for(int arg=1;arg<argc;arg++){
   ifstream f(argv[arg]);string line;unsigned orb=0;
   map<unsigned long long,vector<Product>> all;
   while(getline(f,line)){
     if(line[0]!='P')continue;
     stringstream ss(line);char p;unsigned long long key;Product g;
     ss>>p>>orb>>key>>g.a>>g.b>>g.m;g.k=key&63;
     all[key>>6].push_back(g);
   }
   long long choices=0,compatible=0,rawhist[7]={},eligible=0,lower=0;int low=30;
   for(auto &[key,gs]:all){
     int n=gs.size();
     for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)if(gs[i].k!=gs[j].k)
     for(int k=j+1;k<n;k++)if(gs[k].k!=gs[j].k)
     for(int l=k+1;l<n;l++)if(gs[l].k!=gs[k].k){
        array<Product,4> g{gs[i],gs[j],gs[k],gs[l]};
        Triple out{g[0].k^g[1].k,g[0].k^g[2].k,g[0].k^g[3].k};
        auto id=sub(out);
        if(id&1)continue;
        choices++;
        Basis need,raw;
        for(int v:{64,128,256})need.add(v);
        for(auto h:g)for(auto s:{h.a,h.b,h.m^g[0].m}){need.add(s);raw.add(s>>9);}
        rawhist[raw.n]++;
        if(need.n>12)continue;
        for(auto r:valid.at(id)){
           auto pre=need;for(auto a:r)pre.add(a);
           if(pre.n>12)continue;
           compatible++;
           // In every reachable state retain controls of future gates,
           // partial sums of output coordinates and the nine cut signals.
           Basis states[16];
           for(int m=0;m<16;m++){
             auto &b=states[m];for(auto a:r)b.add(a);
             for(int v:{64,128,256})b.add(v);
             for(int j=0;j<4;j++)if(!(m>>j&1)){b.add(g[j].a);b.add(g[j].b);}
             for(int j=1;j<4;j++)b.add(g[j].m^g[0].m^((m&1)<<15)^((m>>j&1)<<(15+j)));
           }
           int peak[16];peak[0]=states[0].n;
           for(int m=1;m<16;m++){
             peak[m]=30;
             for(int j=0;j<4;j++)if(m>>j&1){
                auto v=states[m];v.add(g[j].a);v.add(g[j].b);
                peak[m]=min(peak[m],max(peak[m^(1<<j)],int(v.n)));
             }
           }
           low=min(low,peak[15]);
           if(peak[15]<=12){
             if(true){
               cerr<<"possible "<<orb<<" "<<key;
               for(auto a:r)cerr<<" "<<a;
               for(auto h:g)cerr<<" "<<h.k<<" "<<h.a<<" "<<h.b<<" "<<h.m;
               cerr<<"\n";
             }
             ++eligible;
           }
        }
     }
   }
   cout<<"orbit "<<orb<<" groups "<<all.size()<<" choices "<<choices<<" raw";
   for(auto n:rawhist)cout<<" "<<n;
   cout<<" initial_feasible "<<compatible<<" lower "<<low<<" narrow "<<eligible<<endl;
 }
}

