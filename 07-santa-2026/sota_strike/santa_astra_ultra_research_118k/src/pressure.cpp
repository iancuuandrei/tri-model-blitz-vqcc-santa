#include "pressure.h"
void test(const string& id,int n,int steps,U seed,string mode){
 Dag d;d.read(id);
 if(mode!="base"){
    string nm="results/"+id+"_"+mode+".witness";ifstream f(nm);
    string line;getline(f,line);getline(f,line);
    int u,a,b;char o;ll v;d.order.clear();
    while(f>>u>>o>>a>>b>>v){d.n=max(d.n,u+1);d.v[u]=v;d.e[u]={a,b,o};d.order.push_back(u);}
    d.trim();
    if(d.length()<1)throw runtime_error(nm);
    // A reference-biased topological order with incoming new edges as early as required.
    vector<int> sorted;bitset<MAXD> seen;for(int i=0;i<d.s;i++)seen[i]=1;
    function<void(int)> generate=[&](int i){
       if(seen[i])return;
       generate(d.e[i].a);generate(d.e[i].b);
       seen[i]=1;sorted.push_back(i);
    };
    for(int j=d.s;j<d.n;j++)if(d.enabled[j])generate(j);
    d.order=sorted;
 }
 for(int j=0;j<n;j++){
    Dag h=d;double t=seconds();
    auto rec=pack(h,48,1+(j%3),steps,seed+1000003*j);
    int peak=h.replay("results/"+id+"_press"+mode+".json",48);
    if(rec.excess==0 && peak>48)throw runtime_error("invalid width");
    cout<<id<<","<<mode<<","<<j<<","<<h.length()<<","<<rec.excess<<","<<rec.peak<<","<<rec.tried<<","<<rec.accepted<<","<<seconds()-t<<endl;
    if(!rec.excess)break;
 }
}
int main(int argc,char**argv){
   cout<<"id,method,trial,len,excess,peak,tried,accepted,seconds\n";
   int n=argc>1?atoi(argv[1]):10;int steps=argc>2?atoi(argv[2]):200000;
   for(string mode:{"base","proof_1","proof_2","proof_3"})test("scored_0051",n,steps,13434071,mode);
}
