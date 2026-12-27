// SPDX-License-Identifier: Apache-2.0
#include "stream.h"
// Separate source-compatible and whole-program fingerprints. Neither approves a rewrite.
using Key=pair<U,U>;
struct Sym{
 U seed=3346977665432ull;
 U a[889]{};
 map<Key,pair<U,int>> tab;
 void fresh(){tab.clear();for(U&v:a)v=rng(seed);}
 int step(const Op&o,bool top,int ordinal){
   auto [x,y,z]=o.w;int rep=-1;
   switch(o.t&127){
    case 17:a[x]^=top?1:rng(seed);break;
    case 18:case 80:a[x]=top?0:rng(seed);break;
    case 33:a[y]^=top?a[x]:rng(seed);break;
    case 34:if(top)swap(a[x],a[y]);else a[x]=rng(seed),a[y]=rng(seed);break;
    case 49:if(top){
      Key p=minmax(a[x],a[y]);auto [it,f]=tab.emplace(p,make_pair(0ull,-1));
      auto&[v,n]=it->second;if(f)v=rng(seed);rep=n;n=ordinal;a[z]^=v;
    }else a[z]=rng(seed);break;
    case 50:a[y]=rng(seed);a[z]=rng(seed);break;
   }
   return rep;
 }
};
struct Range{
 int id,l,h;W entry,seen,loan,dirty;W witstart,unconf; int mn=Q,mx=0,wn=Q,wx=0,guard=0,peak=-1;
 void visit(const W& touched,const W& live,const W& witness,int i,bool top){
   if(i==l){witstart=witness;entry=live;loan=~entry;dirty=entry;}
   if(!top)guard++;
   seen|=touched;loan&=~touched;dirty&=~touched;
   int n=live.count(),w=witness.count();
   if(n>mx||(n==mx&&w>wx))mx=n,peak=i,unconf=live&~witness;
   mn=min(mn,n);wn=min(wn,w);wx=max(wx,w);
 }
};
// A rolling exact affine certificate. Forgetting a relation makes a new
// independent atom and cannot ever justify clearing a wire incorrectly.
struct Affine{
 bitset<1792> a[Q];int pos=1792;
 void fresh(int x){a[x].reset();a[x].set(pos++);}
 void rebase(W&v){pos=1;for(int j=0;j<Q;j++){a[j].reset();if(v[j])fresh(j);}}
 void update(const Op&o,W&v,bool pushed){
   if(pos>=1788)rebase(v);
   auto [x,y,z]=o.w;
   switch(o.t&127){
    case 17:if(o.t<128)a[x].flip(0);else fresh(x);break;
    case 18:case 80:if(o.t<128)a[x].reset();else if(v[x])fresh(x);break;
    case 33:if(v[x]){if(o.t<128)a[y]^=a[x];else fresh(y);}break;
    case 34:if(o.t<128)swap(a[x],a[y]);else if(v[x]||v[y]){fresh(x);fresh(y);}break;
    case 49:if(v[x]&&v[y])a[z].flip(pos++);break;
    case 50:if(v[x]&&(v[y]||v[z])){a[y].flip(pos);a[z].flip(pos++);}break;
    default:return;
   }
   for(int j=0;j<o.k;j++)v[o.w[j]]=a[o.w[j]].any();
 }
};
int main(int argc,char**argv){
 assert(argc>=2);Data d(argv[1]);auto w=new Witness(d);auto probe=new Witness(d,true);
 W live,wit;vector<W> backup;int mut=0;
 vector<int> scoped;U on_entry[889],entry_probe[889];int frame_count=0;
 Sym orig,global;for(int x:d.s){live[x]=true;global.a[x]=rng(global.seed);wit[x]=bool(w->q[x]|probe->q[x]);}
 vector<Range> regions;
 FILE*fo=fopen("gates.csv","w"),*fl=fopen("live.csv","w"),*fs=fopen("stage_live.csv","w");
 setvbuf(fo,NULL,_IOFBF,262144);setvbuf(fl,NULL,_IOFBF,262144);
 FILE*fr=fopen("ranges.txt","r");Range tmp;
 while(fscanf(fr,"%d%d%d",&tmp.id,&tmp.l,&tmp.h)==3)regions.push_back(tmp);
 fclose(fr);sort(regions.begin(),regions.end(),[](auto&a,auto&b){return a.l<b.l;});
 int next=0;vector<int> active;auto af=new Affine();bool changed=true;Ids prev;prev.fill(-1);
 FILE*fd=fopen("usage.csv","w");
 fprintf(fd,"id,live0,mn,mx,witness0,wmin,wmax,untouched_clean,untouched_dirty,possible_idle,peak,unknown0,loan,throughcut,peak_unresolved\n");
 setvbuf(fd,NULL,_IOFBF,262144);
 FILE*fq=fopen("uncertain.csv","w");fprintf(fq,"op,wire,last,opcode\n");
 fprintf(fo,"ordinal,op,stage,t,x,y,z,guard,L,C,witness_L,prev_stage,prev_global,form_x,form_y\n");
 fprintf(fl,"start,stop,L,C,witness_L\n");
 fprintf(fs,"stage,start,stop,entry,exit,min_L,max_L,peak_op,witness_entry,witness_exit,witness_peak,dirty_idle,clean_idle,dirty_idle_ids,clean_entry_ids,live_unwitnessed_entry,live_unwitnessed_exit\n");
 int st=0,from=0,tc=0,local=0;Range stage{};W firstwit;
 int L=live.count(),Wn=wit.count(),namb=0,opsfull=0;
 int reps=0,repG=0;Ids last;last.fill(-1);
 auto flush=[&](int i){if(from<i){fprintf(fl,"%d,%d,%d,%d,%d\n",from,i,L,Q-L,Wn);from=i;}};
 for(int i=0;i<N;i++){
    auto o=d.op(i);
    if(i==stages[st].lo){
      if(st==4)assert((probe->q[848]&1)!=0);
      orig.fresh();local=0;stage=Range{st,i,stages[st].hi-1};firstwit=wit;flush(i);
    }
    bool top=backup.empty()&&o.t<128;
    W touched;
    for(int j=0;j<o.k;j++){touched[o.w[j]]=true;last[o.w[j]]=i;}
    
    W joined=live;for(auto&r:backup)joined|=r;
    if(wit==joined)opsfull++;stage.visit(touched,joined,wit,i,top);
    while(next<int(regions.size())&&regions[next].l==i)active.push_back(next++);
    if(changed||o.k==3)for(int k=0;k<int(active.size());){
       auto&r=regions[active[k]];
       if(i==r.l)r.visit(touched,joined,wit,i,top);
       else {
         
         if(L>r.mx||(L==r.mx&&Wn>r.wx))r.mx=L,r.peak=i,r.unconf=joined&~wit;
         r.mn=min(r.mn,L);r.wn=min(r.wn,Wn);r.wx=max(r.wx,Wn);
       }
       if(i==r.h){
         for(int h=0;h<Q;h++)if(last[h]>=r.l)r.loan[h]=r.dirty[h]=false;
         fprintf(fd,"%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%s,%d,%s\n",r.id,int(r.entry.count()),r.mn,r.mx,int(r.witstart.count()),r.wn,r.wx,int(r.loan.count()),int(r.dirty.count()),int(r.loan.count()+(r.dirty&~r.witstart).count()),r.peak,wires(r.entry&~r.witstart).c_str(),wires(r.loan).c_str(),889-r.wx,wires(r.unconf).c_str());
         active[k]=active.back();active.pop_back();
       }else k++;
    }
    auto [x,y,z]=o.w;
    U gx=o.k==3?global.a[x]:0,gy=o.k==3?global.a[y]:0;
    int a=orig.step(o,top,tc),b=global.step(o,top,tc);
    if(o.k==3){
      fprintf(fo,"%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%016llx,%016llx\n",tc,i,stages[st].name,o.t&127,x,y,z,!top,L,Q-L,Wn,a,b,(long long)gx,(long long)gy);
      reps+=a>=0;repG+=b>=0;tc++;local++;
    }
    w->step(o);probe->step(o);
    if(o.t==129){
      if(backup.empty())mut=0;
      backup.push_back(live);scoped.push_back(tc);
      if(backup.size()==1&&st>=8){
         memcpy(on_entry,w->q,sizeof on_entry);memcpy(entry_probe,probe->q,sizeof entry_probe);
      }
    }
    else if(o.t==1){
       int cost=tc-scoped.back();scoped.pop_back();
       // Audited phase-only source calls. Guarded classical scaling at their exit
       // restores the factor register AND the clean auxiliary. T=0 inner
       // exchanges are not assigned this contract.
       if(st>=8&&backup.size()==1&&cost>0&&mut>0){
          assert(cost==4||cost==10||cost==19||cost==22||cost==27||cost==62||cost==76);
          assert(!memcmp(on_entry,w->q,sizeof on_entry)&&!memcmp(entry_probe,probe->q,sizeof entry_probe));
          live=backup.back();frame_count++;
       }else live|=backup.back();
       backup.pop_back();af->pos=1792;
    }else if(o.k){if((o.t&15)||(o.t&127)==80)mut++;af->update(o,live,!backup.empty());}
    for(int j=0;j<o.k;j++){int h=o.w[j];wit[h]=bool(w->q[h]|probe->q[h]);}
    W unionlive=live;for(auto&r:backup)unionlive|=r;
    assert((wit&~unionlive).none());
    if(!backup.empty()){
      // Branch-joined state must include the skipped branch while it is open.
      // Within these branches, reset of a previously live wire is counted conservatively.
      // Active-only values are joined with every possible skip edge above.
    }
    int l=unionlive.count(),wc=wit.count();
    changed=l!=L||wc!=Wn;if(changed){flush(i+1);L=l;Wn=wc;}
    for(int j=0;j<o.k;j++){int h=o.w[j];if(unionlive[h]&&!wit[h]&&o.t!=32&&o.t!=16&&o.t!=48){
       if(namb++<250000)fprintf(fq,"%d,%d,%d,%d\n",i,h,prev[h],o.t);
    }prev[h]=i;}
    if(i+1==stages[st].hi){
       assert(local==stages[st].cost&&backup.empty());auto&r=stage;
       fprintf(fs,"%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%s,%s,%s\n",stages[st].name,r.l,i+1,int(r.entry.count()),L,r.mn,r.mx,r.peak,int(firstwit.count()),Wn,r.wx,int(r.dirty.count()),int(r.loan.count()),wires(r.dirty).c_str(),wires(~r.entry).c_str(),wires(r.entry&~firstwit).c_str(),wires(live&~wit).c_str());
       st++;
    }
 }
 printf("all probe lanes value-correct=%d, total ambiguous touches %d, windows %d\n",int(!memcmp(probe->original,probe->q,sizeof probe->q)),namb,next);
 assert(active.empty()&&next==int(regions.size()));fclose(fd);fclose(fq);d.done();flush(N);fclose(fl);fclose(fs);fclose(fo);
 printf("T=%d stage_pairs=%d global_pairs=%d L_equal_witness_at=%d phase_bad=%llx\n",tc,reps,repG,opsfull,(long long)(w->phase^w->correct));
 U eb=0,sb=0,pb=0;
 for(int k=0;k<Q;k++){
    U v=w->original[k]^w->q[k];eb|=v;if(k>=840)sb|=v;
    pb|=probe->original[k]^probe->q[k];
 }
 printf("phase frames checked %d\n",frame_count);
 assert(frame_count==121);assert(tc==327469&&eb==65534&&sb==0&&pb==65534&&(w->phase^w->correct)==0xf6e6);
 FILE*meta=fopen("scan_stats.json","w");
 fprintf(meta,R"({"T":%d,"N":%d,"witness_equal":%d,"ambiguous_touches":%d,"base_value_mask":"%llx","base_scratch_mask":"%llx","base_phase_mask":"%llx","gauge_value_mask":"%llx"})",tc,N,opsfull,namb,eb,sb,w->phase^w->correct,pb);
 fclose(meta);
}
