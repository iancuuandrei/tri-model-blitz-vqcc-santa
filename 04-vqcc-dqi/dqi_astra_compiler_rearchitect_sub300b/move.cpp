// SPDX-License-Identifier: Apache-2.0
#include "stream.h"
// Bidirectional placement of a CCX through a propagated GF(2) target vector.
// For a postponed write, HMR on a displaced wire creates only a classical
// phase debt, paid with CZ on the repeated controls at the final use.
using B=bitset<1536>;
struct Entry{int i,l,r;};
struct V{B d[Q],active,seen,got;int blocker[1536]={},where[1536]={},size[1536]={},debt[1536]={};};
struct Move:V{
 bool fwd;int dep=0;map<int,int> start,stop;
 Move(bool b):fwd(b){}
 void block(B v,int t,int i){v&=active;active&=~v;
  for(size_t h=v._Find_first();h<v.size();h=v._Find_next(h))blocker[h]=t,where[h]=i;
 }
 void step(Op o){
   if(o.t==129){dep+=fwd?1:-1;return;}
   if(o.t==1){dep+=fwd?-1:1;return;}
   if(!o.k)return;
   auto [x,y,z]=o.w;int t=o.t&127;bool top=!dep&&o.t<128;
   if(t==49&&top){
     auto it=stop.find(o.i);
     if(it!=stop.end()){
        int h=it->second;
        if(active[h]){
          active[h]=0;
          if(d[x][h]||d[y][h])blocker[h]=149,where[h]=o.i;
          else{
            got[h]=true;for(int a=0;a<Q;a++)size[h]+=(d[a][h]^(a==z));
          }
        }
     }
   }
   if(active.any())switch(t){
    case 17:break; // X commutes
    case 18:case 80:
     if(!fwd||!top||t==18)block(d[x],o.t,o.i);
     else{auto v=d[x]&active;for(size_t h=v._Find_first();h<v.size();h=v._Find_next(h))debt[h]++;}
     d[x].reset();break;
    case 16:if(!fwd)block(d[x],o.t,o.i);break;
    case 32:block(d[x]|d[y],o.t,o.i);break;
    case 33:if(top)d[y]^=d[x];else block(d[x],o.t,o.i);break;
    case 34:if(top)swap(d[x],d[y]);else block(d[x]^d[y],o.t,o.i);break;
    case 48:block(d[x]|d[y]|d[z],o.t,o.i);break;
    case 49:block(d[x]|d[y],o.t,o.i);break;
    case 50:block(d[x]|(d[y]^d[z]),o.t,o.i);break;
    default:assert(false);
   }
   if(t==49&&top){
     auto it=start.find(o.i);
     if(it!=start.end()){int h=it->second;assert(!seen[h]);seen[h]=1;active[h]=1;d[z].set(h);}
   }
 }
};
#include "reverse.h"
int main(int argc,char**argv){
 auto a=new Move(true),b=new Move(false);
 FILE*f=fopen("ranges.txt","r");vector<Entry> v;Entry e;
 while(fscanf(f,"%d%d%d",&e.i,&e.l,&e.r)==3)if(e.i>=1000)v.push_back(e);
 fclose(f);
 for(int k=0;k<int(v.size());k++){auto [h,l,r]=v[k];a->start[l]=k;a->stop[r]=k;b->start[r]=k;b->stop[l]=k;}
 assert(a->start.size()==v.size()&&a->stop.size()==v.size());
 Data d(argv[1]);Rev rev[7];for(int i=0;i<7;i++)rev[i].init(d.cols[i]);
 // Separate reader for reverse direction.
 stages.clear();Data forward(argv[1]);int flag=-1,flag_hmr=-1,flag_swap=-1,nextuse=-1,prevhmr=-1;int tc=0;
 vector<int> hmrorder;
 for(int ix=0;ix<N;ix++){
    auto o=forward.op(ix);a->step(o);
    if(ix>=stages[3].lo&&ix<stages[3].hi-12){
       if(o.t==50){flag=o.w[0];flag_swap=ix;flag_hmr=-1;nextuse=-1;hmrorder.clear();}
       else if(flag>=0&&nextuse<0){
          if(o.t==80)hmrorder.push_back(o.b);
          for(int k=0;k<o.k;k++)if(o.w[k]==flag){nextuse=ix;if(o.t==80)flag_hmr=ix;}
       }
    }
    int t=rev[0].next<unsigned char>(),k=(t>>4)&3;
    Op r{N-ix-1,t,k,{-1,-1,-1},-1,-1};
    int j=k==3?1:k==2?4:6;
    for(int q=0;q<k;q++)r.w[q]=rev[j+q].next<I>();b->step(r);
 }
 assert(a->seen.count()==v.size()&&b->seen.count()==v.size()&&!a->active.any()&&!b->active.any());
 f=fopen("moves.csv","w");fprintf(f,"id,postpone,gate_blocking_postpone,at,debt,targets,advance,gate_blocking_advance,at2,targets2\n");
 for(int k=0;k<int(v.size());k++)fprintf(f,"%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",v[k].i,int(a->got[k]),a->blocker[k],a->where[k],a->debt[k],a->size[k],int(b->got[k]),b->blocker[k],b->where[k],b->size[k]);
 fclose(f);assert(flag_hmr>flag_swap&&nextuse==flag_hmr);
 f=fopen("flag.json","w");fprintf(f,R"({"q":%d,"last_swap":%d,"first_touch_HMR":%d,"moved_bit":%d,"intervening_HMR":%d})",flag,flag_swap,flag_hmr,hmrorder.back(),int(hmrorder.size())-1);fclose(f);
 printf("movable postpone %d advance %d any %d\n",int(a->got.count()),int(b->got.count()),int((a->got|b->got).count()));
}

