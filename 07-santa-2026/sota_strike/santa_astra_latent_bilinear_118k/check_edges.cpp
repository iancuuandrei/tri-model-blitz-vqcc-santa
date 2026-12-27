// Streaming verification of every persisted pair and triple witness.
#include <cstdint>
#include <fstream>
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>
#include <set>
#include <cassert>
using namespace std;
struct Item {uint32_t a,b,c;int16_t d;uint16_t t;};
using U=uint64_t;
static_assert(sizeof(Item)==16);
void closure(U x,U y,U L,set<U>& out){
    if(x+y<=L)out.insert(x+y);
    if(x>y)out.insert(x-y);
    if(x<=L/y)out.insert(x*y);
    if(x%y==0)out.insert(x/y);
}
int main(){
    ifstream f("instances.txt"),bin("all.edges",ios::binary);
    U L,edges=0,pairs=0,triples=0;
    string id;int r,n,m,N=0;
    vector<Item> v;
    while(f>>id>>L>>r>>n>>m){
        vector<U>s(n),t(m);for(auto& x:s)f>>x;for(auto& x:t)f>>x;
        set<U> a,b;
        for(auto x:s)for(auto y:s)closure(x,y,L,a);
        for(auto x:a){
            closure(x,x,L,b);
            for(auto y:s){closure(x,y,L,b);closure(y,x,L,b);}
        }
        b.insert(s.begin(),s.end());b.insert(a.begin(),a.end());
        for(int i=0;i<=32;i++)b.insert(i);
        bool ok[4097]={};
        for(auto x:b)if(x<=4096)ok[x]=true;
        U count;bin.read((char*)&count,8);assert(bin&&count<=10000000);
        v.resize(count);bin.read((char*)v.data(),count*16);assert(bin);
        for(auto e:v){
            assert(e.t<t.size()&&e.a>=2048&&e.a<=e.b&&e.b<(1U<<26));
            assert(abs(e.d)<=4096&&ok[abs(e.d)]);
            U prod=U(e.a)*e.b;
            if(e.c){assert(e.c>=e.b&&e.c<(1U<<26)&&prod<=L/e.c);prod*=e.c;triples++;}
            else pairs++;
            assert(prod<=L&&int64_t(prod)+e.d==int64_t(t[e.t]));
        }
        N++;edges+=count;
    }
    assert(N==1000&&bin.peek()==EOF);
    cout<<"{\"puzzles\":"<<N<<",\"witnesses\":"<<edges<<",\"pairs\":"<<pairs<<",\"triples\":"<<triples<<",\"errors\":0}\n";
}
