// Round 1 engine: exact-valued arithmetic DAG + explicit schedule + incremental one-operation pair index.
// Every state is a real program: all values exact, all operands computed before use.
// Mode B (experiment b): all outputs present, minimise length + lam * excess slots.
// Mode A (experiment a): at most N instructions, always <=48 slots, minimise output error.
#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
typedef long long i64; typedef unsigned long long u64; typedef unsigned u32; typedef __int128 i128;
#ifndef NODES
#define NODES 448
#endif
constexpr int NID=NODES, MT=32, WALL=48, SOFTW=44;

inline double cpuSeconds(){ FILETIME c,e,k,u; GetProcessTimes(GetCurrentProcess(),&c,&e,&k,&u);
  auto f=[](FILETIME t){return ((u64)t.dwHighDateTime<<32|t.dwLowDateTime)*1e-7;}; return f(k)+f(u); }

struct Rng{ u64 s0,s1;
  explicit Rng(u64 seed=1){ auto sm=[&]{seed+=0x9E3779B97F4A7C15ull;u64 z=seed;z=(z^(z>>30))*0xBF58476D1CE4E5B9ull;z=(z^(z>>27))*0x94D049BB133111EBull;return z^(z>>31);}; s0=sm();s1=sm(); }
  inline u64 next(){u64 a=s0,b=s1;s0=b;a^=a<<23;s1=a^b^(a>>17)^(b>>26);return s1+b;}
  inline int pick(int n){return (int)(((next()>>32)*(u64)n)>>32);}
  inline double uni(){return ((next()>>11)+0.5)*0x1p-53;}
  inline double expo(){return -log(uni());} };

struct Puzzle{ string id; int s=0,m=0,k=48; i64 L=0; vector<i64> st,tg; struct I{char op;int a,b;i64 v;}; vector<I> prog; };
inline Puzzle loadPuzzle(const string&path){ ifstream f(path); if(!f) throw runtime_error("open "+path); Puzzle p;int len;
  f>>p.s>>p.m>>len>>p.k>>p.L; p.st.resize(p.s);p.tg.resize(p.m);for(auto&x:p.st)f>>x;for(auto&x:p.tg)f>>x;
  p.prog.resize(len);for(auto&q:p.prog)f>>q.op>>q.a>>q.b>>q.v; if(!f) throw runtime_error("parse "+path);
  size_t c=path.find("scored_");p.id=path.substr(c,11);return p; }

inline i64 evalop(char op,i64 x,i64 y,i64 L){ switch(op){case '+':return x<=L-y?x+y:0;case '-':return x>y?x-y:0;case '*':{i128 z=(i128)x*y;return z<=L?(i64)z:0;}case '/':return y>0&&x%y==0?x/y:0;}return 0; }
// z in terms of a and unknown w. rel 0:z=a+w 1:z=w-a 2:z=a-w 3:z=a*w 4:z=w/a 5:z=a/w
template<class F> inline void relations(i64 z,i64 a,i64 L,F&&fn){
  if(z>a)fn(z-a,0);else if(a>z)fn(a-z,2);
  if(z<=L-a)fn(z+a,1);
  if(a>1){ if(z>a){if(z%a==0)fn(z/a,3);} if((i128)z*a<=L)fn(z*a,4); }
  if(a>z&&a%z==0)fn(a/z,5); }
inline void mkop(int rel,int a,int w,char&op,int&x,int&y){ switch(rel){case 0:op='+';x=a;y=w;break;case 1:op='-';x=w;y=a;break;case 2:op='-';x=a;y=w;break;
  case 3:op='*';x=a;y=w;break;case 4:op='/';x=w;y=a;break;default:op='/';x=a;y=w;} }

struct ValueHash{ static constexpr int LG=11,M=(1<<LG)-1; i64 k[1<<LG]; int16_t id[1<<LG];
  void clear(){memset(k,0,sizeof k);} static inline u32 h(i64 x){return (u64)x*0x9E3779B97F4A7C15ull>>(64-LG);}
  inline int get(i64 x)const{u32 i=h(x);while(k[i]){if(k[i]==x)return id[i];i=(i+1)&M;}return -1;}
  void put(i64 x,int v){u32 i=h(x);while(k[i]&&k[i]!=x)i=(i+1)&M;k[i]=x;id[i]=(int16_t)v;}
  void del(i64 x){u32 i=h(x);while(k[i]!=x)i=(i+1)&M;u32 j=i;for(;;){j=(j+1)&M;if(!k[j])break;u32 q=h(k[j]);if(((j-q)&M)>=((j-i)&M)){k[i]=k[j];id[i]=id[j];i=j;}}k[i]=0;} };

// value -> number of pairs (a op b) over present values that give it, plus the XOR of their codes.
struct PairIndex{ int LG=18;u32 M=(1u<<18)-1; struct E{i64 key;u32 cnt,code;}; vector<E> t; u32 used=0;
  void reset(int lg){LG=lg;M=(1u<<lg)-1;t.assign((size_t)M+1,E{0,0,0});used=0;}
  inline u32 h(i64 x)const{return (u64)x*0x9E3779B97F4A7C15ull>>(64-LG);}
  inline void pre(i64 x)const{__builtin_prefetch(&t[h(x)]);}
  inline const E*find(i64 x)const{u32 i=h(x);while(t[i].key){if(t[i].key==x)return &t[i];i=(i+1)&M;}return nullptr;}
  void add(i64 x,u32 c){u32 i=h(x);while(t[i].key&&t[i].key!=x)i=(i+1)&M;if(!t[i].key){t[i]=E{x,0,0};if(++used>M*0.85)throw runtime_error("pair index full");}t[i].cnt++;t[i].code^=c;}
  void sub(i64 x,u32 c){u32 i=h(x);while(t[i].key!=x){if(!t[i].key)throw runtime_error("pair index miss");i=(i+1)&M;}t[i].code^=c;if(--t[i].cnt==0){used--;u32 j=i;
    for(;;){j=(j+1)&M;if(!t[j].key)break;u32 q=h(t[j].key);if(((j-q)&M)>=((j-i)&M)){t[i]=t[j];i=j;}}t[i].key=0;}} };

struct Prog{ int n=0; u32 miss=0; int16_t ord[NID],pos[NID],a[NID],b[NID],cnt[NID]; char op[NID]; uint8_t alive[NID],pin[NID]; int8_t tj[NID]; int16_t proxy[MT]; i64 v[NID]; };
struct Rec{ int k=0; i64 v[3]; char op[3]; int x[3],y[3]; char zop=0; int zx=0,zy=0; }; // operand <0 : new node -(i+1)
enum {TP1=0,TP2A,TP2B,TP3,TREW,TSPLIT,TMERGE,TDROP,TNEAR,TPROP,NTYPE};
static const char*TN[NTYPE]={"one_new","chain2","balanced2","three_new","rewire","split","merge","drop","near","propagate"};
struct Stats{ u64 look=0,cand=0,eval=0,smv=0,sacc=0; u64 acc[NTYPE][3]={}; // down, equal, up
  u64 multi[3]={},single[3]={}; u64 rescued=0; };

struct State{
  const Puzzle*P=nullptr; int s=0; i64 L=0; double logL=1; Prog cur,scr; ValueHash vh; PairIndex pi; Rng rng{1};
  int ns=0; int16_t slist[NID],spos[NID],srep[NID],nslot[NID]; i64 sval[NID]; vector<int16_t> freeId,freeSl; int ndup=0;
  int added[NID],na=0,removed[NID],nr=0,changed[NID],nc=0,taken=0; bool dupEdit=false;
  int X=0,peak=0,psi=0,sX=0,speak=0,spsi=0;
  int16_t pc[NID],rst[NID+1],rl[2*NID],nrd[NID],zl[4][NID],leaf[NID]; int nz[4]={0,0,0,0},nleaf=0; uint8_t dc[NID];
  Stats st;
  // objective
  int mode=1; bool hard=true; int cap=48; double lam=0; int N=0; double alpha=1,eps=0.05,F=0,Fs=0;

  // ---------- value slots and pair index ----------
  template<class G> void pairs(i64 x,int i,G&&g){ // all results of x with every active slot, and with itself
    for(int q=0;q<ns;q++){int j=slist[q]; if(j==i)continue; i64 y=sval[j]; u32 lo=min(i,j),hi=max(i,j),sym=lo<<10|hi;
      if(x<=L-y)g(x+y,sym); if(x>y){g(x-y,1u<<20|(u32)i<<10|j);if(y>1&&x%y==0)g(x/y,3u<<20|(u32)i<<10|j);}else{g(y-x,1u<<20|(u32)j<<10|i);if(x>1&&y%x==0)g(y/x,3u<<20|(u32)j<<10|i);}
      if(x>1&&y>1&&(i128)x*y<=L)g(x*y,2u<<20|sym);}
    u32 self=(u32)i<<10|i; if(x<=L-x)g(2*x,self); if(x>1&&(i128)x*x<=L)g(x*x,2u<<20|self); if(x>1)g(1,3u<<20|self); }
  static constexpr const char*OPC="+-*/";
  void addSlot(i64 v,int id){ int i=freeSl.back();freeSl.pop_back(); sval[i]=v;srep[i]=id;nslot[id]=i; spos[i]=ns;slist[ns++]=i; vh.put(v,i);
    static thread_local vector<pair<i64,u32>> buf;buf.clear();pairs(v,i,[&](i64 r,u32 c){buf.emplace_back(r,c);pi.pre(r);});for(auto&z:buf)pi.add(z.first,z.second); }
  void dropSlot(int i){ i64 v=sval[i]; static thread_local vector<pair<i64,u32>> buf;buf.clear();pairs(v,i,[&](i64 r,u32 c){buf.emplace_back(r,c);pi.pre(r);});for(auto&z:buf)pi.sub(z.first,z.second);
    vh.del(v); int q=spos[i],l=slist[--ns];slist[q]=l;spos[l]=q; freeSl.push_back(i); }
  void decode(u32 c,char&op,int&x,int&y)const{op=OPC[c>>20];x=srep[c>>10&1023];y=srep[c&1023];}

  // ---------- load ----------
  void load(const Prog&p,int lg){ cur=p; vh.clear(); pi.reset(lg); ns=0;ndup=0;freeSl.clear();freeId.clear(); for(int i=NID-1;i>=0;i--)freeSl.push_back(i);
    for(int i=NID-1;i>=0;i--)if(!cur.alive[i])freeId.push_back(i);
    for(int i=0;i<s;i++)addSlot(cur.v[i],i);
    for(int i=0;i<cur.n;i++){int u=cur.ord[i];int sl=vh.get(cur.v[u]);if(sl>=0){nslot[u]=sl;ndup++;}else addSlot(cur.v[u],u);}
    analyze(); X=pressure(cur,cur.ord,cur.n,peak,psi); }
  static Prog fromPuzzle(const Puzzle&P){ Prog p; memset(&p,0,sizeof p); memset(p.tj,-1,sizeof p.tj);memset(p.proxy,-1,sizeof p.proxy);
    for(int i=0;i<P.s;i++){p.v[i]=P.st[i];p.alive[i]=1;p.pos[i]=-1;p.a[i]=p.b[i]=-1;}
    for(size_t i=0;i<P.prog.size();i++){int u=P.s+i;auto&q=P.prog[i];p.v[u]=q.v;p.op[u]=q.op;p.a[u]=q.a;p.b[u]=q.b;p.alive[u]=1;p.cnt[q.a]++;p.cnt[q.b]++;p.ord[p.n]=u;p.pos[u]=p.n++;
      if(evalop(q.op,p.v[q.a],p.v[q.b],P.L)!=q.v)throw runtime_error("bad program");}
    p.miss=0;for(int j=0;j<P.m;j++){bool f=false;for(int u=0;u<P.s+(int)P.prog.size();u++)if(p.v[u]==P.tg[j]){p.tj[u]=j;f=true;}if(!f)p.miss|=1u<<j;}
    return p; }
  void init(const Puzzle&p,u64 seed){ P=&p;s=p.s;L=p.L;logL=log2(1.0+(double)L);rng=Rng(seed);load(fromPuzzle(p),lgFor(p.prog.size())); }
  static int lgFor(int n){return n>600?21:n>380?20:n>215?19:18;}
  void shrink(){int g=lgFor(cur.n);if(g<pi.LG){static Prog t;t=cur;load(t,g);}}

  // ---------- liveness: width(i) = values still needed after reading operands + the result written ----------
  int pressure(const Prog&p,const int16_t*ord,int n,int&pk,int&ps)const{ int16_t last[NID];memset(last,-1,sizeof last);
    for(int i=0;i<n;i++){int u=ord[i];last[p.a[u]]=i;last[p.b[u]]=i;} int live=0;for(int q=0;q<s;q++)live+=last[q]>=0;
    int ex=0;pk=live;ps=0;
    for(int i=0;i<n;i++){int u=ord[i],x=p.a[u],y=p.b[u];live-=last[x]==i;if(y!=x)live-=last[y]==i;int w=live+1;if(w>pk)pk=w;if(w>SOFTW){ps+=(w-SOFTW)*(w-SOFTW);if(w>WALL)ex+=w-WALL;}live+=last[u]>i;}
    return ex; }

  // ---------- analysis of the current program ----------
  void analyze(){ memset(nrd,0,sizeof nrd); int n=cur.n; for(int i=0;i<n;i++){int u=cur.ord[i];nrd[cur.a[u]]++;if(cur.b[u]!=cur.a[u])nrd[cur.b[u]]++;}
    int t=0;for(int i=0;i<NID;i++){rst[i]=t;t+=nrd[i];}rst[NID]=t; int16_t w[NID];memcpy(w,rst,sizeof w);
    for(int i=0;i<n;i++){int u=cur.ord[i];rl[w[cur.a[u]]++]=u;if(cur.b[u]!=cur.a[u])rl[w[cur.b[u]]++]=u;}
    nz[1]=nz[2]=nz[3]=0;nleaf=0; for(int i=0;i<n;i++)pi.pre(cur.v[cur.ord[i]]);
    for(int i=0;i<n;i++){int u=cur.ord[i];int c=1,x=cur.a[u],y=cur.b[u];if(x>=s&&cur.tj[x]<0&&!cur.pin[x]&&nrd[x]==1)c+=pc[x];if(y!=x&&y>=s&&cur.tj[y]<0&&!cur.pin[y]&&nrd[y]==1)c+=pc[y];pc[u]=c;
      for(int k=1;k<=3;k++)if(c>k)zl[k][nz[k]++]=u; if(nrd[u]==0&&cur.tj[u]>=0)leaf[nleaf++]=u; auto e=pi.find(cur.v[u]);dc[u]=e?(uint8_t)min(e->cnt,255u):0;} }

  // ---------- edits on the scratch copy ----------
  void begin(){memcpy(&scr,&cur,sizeof(Prog));na=nr=nc=taken=0;dupEdit=false;}
  int mk(i64 v,char op,int x,int y,int j){ int id=freeId[freeId.size()-1-taken++];scr.alive[id]=1;scr.pin[id]=0;scr.v[id]=v;scr.op[id]=op;scr.a[id]=x;scr.b[id]=y;scr.cnt[id]=0;scr.tj[id]=j;scr.cnt[x]++;scr.cnt[y]++;scr.n++;added[na++]=id;if(j<0&&mode==0&&scr.miss)claim(id);return id;}
  void claim(int id){for(u32 m=scr.miss;m;m&=m-1){int j=__builtin_ctz(m);if(P->tg[j]==scr.v[id]){scr.tj[id]=j;scr.miss&=~(1u<<j);unproxy(j);return;}}}
  // latest current position among the existing ancestors that a node directly rests on (new nodes are looked through)
  int rest(int u)const{if(u<s)return -1;if(cur.alive[u])return cur.pos[u];return max(rest(scr.a[u]),rest(scr.b[u]));}
  void setder(int z,char op,int x,int y){int ox=scr.a[z],oy=scr.b[z];scr.cnt[x]++;scr.cnt[y]++;scr.cnt[ox]--;scr.cnt[oy]--;scr.a[z]=x;scr.b[z]=y;scr.op[z]=op;}
  bool other(int u){ if(!ndup&&!dupEdit)return false; for(int i=0;i<cur.n;i++){int q=cur.ord[i];if(q!=u&&scr.alive[q]&&scr.v[q]==scr.v[u])return true;} for(int i=0;i<na;i++){int q=added[i];if(q!=u&&scr.alive[q]&&scr.v[q]==scr.v[u])return true;} return false; }
  void gc(int u){ if(u<s||!scr.alive[u]||scr.cnt[u]>0||scr.pin[u])return; if(scr.tj[u]>=0&&!other(u))return; scr.alive[u]=0;scr.n--;removed[nr++]=u;int x=scr.a[u],y=scr.b[u];scr.cnt[x]--;scr.cnt[y]--;gc(x);if(y!=x)gc(y);}
  int findv(i64 p)const{ int sl=vh.get(p);if(sl>=0){int id=srep[sl];if(scr.alive[id]&&scr.v[id]==p)return id;} for(int i=0;i<na;i++)if(scr.alive[added[i]]&&scr.v[added[i]]==p)return added[i]; for(int i=0;i<nc;i++)if(scr.alive[changed[i]]&&scr.v[changed[i]]==p)return changed[i]; return -1; }
  struct Der{char op;int x,y;};
  bool altder(int z,int avoid,Der&d){ i64 val=scr.v[z];bool ok=false; int pz=cur.pos[z];
    for(int i=0;i<na&&!ok;i++){int w=added[i];if(!scr.alive[w]||w==avoid||w==z||rest(w)>=pz)continue; relations(val,scr.v[w],L,[&](i64 p,int rel){if(ok)return;int q=findv(p);if(q<0||q==avoid||q==z||rest(q)>=pz)return;mkop(rel,w,q,d.op,d.x,d.y);ok=true;});}
    if(ok)return true; auto e=pi.find(val);if(!e||e->cnt<2)return false;
    int o=rng.pick(ns);for(int k=0;k<ns&&!ok;k++){int sl=slist[(o+k)%ns],a=srep[sl];if(a==avoid||a==z||!scr.alive[a]||scr.v[a]!=sval[sl]||(a>=s&&cur.pos[a]>=pz))continue;
      relations(val,sval[sl],L,[&](i64 p,int rel){if(ok)return;int sq=vh.get(p);if(sq<0)return;int q=srep[sq];if(q==avoid||q==z||!scr.alive[q]||scr.v[q]!=p||(q>=s&&cur.pos[q]>=pz))return;mkop(rel,a,q,d.op,d.x,d.y);ok=true;});}
    return ok; }
  bool tryRemove(int u){ if(u<s||!scr.alive[u]||scr.pin[u]||(scr.tj[u]>=0&&!other(u)))return false; int rd[12],c=0;
    if(scr.cnt[u]==0){gc(u);return true;}
    if(nrd[u]>12)return false;
    for(int i=rst[u];i<rst[u+1];i++){int q=rl[i];if(scr.alive[q]&&(scr.a[q]==u||scr.b[q]==u)){if(c==12)return false;rd[c++]=q;}}
    for(int i=0;i<na;i++){int q=added[i];if(scr.alive[q]&&(scr.a[q]==u||scr.b[q]==u))return false;} // never re-derive a node made in this edit
    { int seen=0; seen+=(scr.cnt[u]); int tot=0; for(int i=0;i<c;i++)tot+=(scr.a[rd[i]]==u)+(scr.b[rd[i]]==u); if(tot!=seen)return false; } // a reader moved onto u inside this edit
    Der al[12];for(int i=0;i<c;i++)if(!altder(rd[i],u,al[i]))return false;
    int ol[24],no=0;for(int i=0;i<c;i++){ol[no++]=scr.a[rd[i]];ol[no++]=scr.b[rd[i]];setder(rd[i],al[i].op,al[i].x,al[i].y);} gc(u);for(int i=0;i<no;i++)gc(ol[i]);return !scr.alive[u]; }
  // let every other node use new value w when that frees something
  void opportunistic(int w){ int rw=rest(w); for(int i=max(0,rw+1);i<cur.n;i++){int z=cur.ord[i];if(!scr.alive[z]||z==w)continue;int x=scr.a[z],y=scr.b[z];if(x==w||y==w)continue; bool px=x>=s&&scr.tj[x]<0&&!scr.pin[x],py=y>=s&&scr.tj[y]<0&&!scr.pin[y];if(!px&&!py)continue;
      relations(scr.v[z],scr.v[w],L,[&](i64 p,int rel){ if(!scr.alive[w]||scr.a[z]!=x||scr.b[z]!=y)return;int q=findv(p);if(q<0||q==z||rest(q)>=i)return;
        int own=(x==y)?2:1; bool fx=px&&x!=q&&scr.cnt[x]==own,fy=py&&y!=q&&y!=x&&scr.cnt[y]==1; if(fx||fy){char o;int a,b;mkop(rel,w,q,o,a,b);setder(z,o,a,b);gc(x);gc(y);} else { if(px&&x!=q&&scr.cnt[x]>own&&scr.alive[x])tryRemove(x); if(scr.alive[z]&&scr.a[z]==x&&scr.b[z]==y&&py&&y!=q&&y!=x&&scr.alive[y]&&scr.cnt[y]>1)tryRemove(y);} }); } }

  // ---------- order ----------
  uint8_t mark[NID];int16_t out[NID];int no=0;
  bool vis(int u){ if(u<s||mark[u]==2)return true;if(mark[u]==1)return false;mark[u]=1;if(!vis(scr.a[u])||!vis(scr.b[u]))return false;mark[u]=2;out[no++]=u;return true; }
  bool forward(){ memset(mark,0,sizeof mark);no=0;for(int i=0;i<cur.n;i++){int u=cur.ord[i];if(scr.alive[u]&&!vis(u))return false;}for(int i=0;i<na;i++)if(scr.alive[added[i]]&&!vis(added[i]))return false;return no==scr.n; }
  int16_t rs2[NID+1],rl2[2*NID];
  bool rvis(int u){ if(mark[u]==2)return true;if(mark[u]==1)return false;mark[u]=1;for(int i=rs2[u];i<rs2[u+1];i++)if(!rvis(rl2[i]))return false;mark[u]=2;if(u>=s)out[no++]=u;return true; }
  bool backward(){ int16_t c[NID+1];memset(c,0,sizeof c);auto each=[&](auto f){for(int i=0;i<cur.n;i++){int u=cur.ord[i];if(scr.alive[u])f(u);}for(int i=0;i<na;i++)if(scr.alive[added[i]])f(added[i]);};
    each([&](int u){c[scr.a[u]]++;if(scr.b[u]!=scr.a[u])c[scr.b[u]]++;});int t=0;for(int i=0;i<NID;i++){rs2[i]=t;t+=c[i];}rs2[NID]=t;int16_t w[NID];memcpy(w,rs2,sizeof w);
    each([&](int u){rl2[w[scr.a[u]]++]=u;if(scr.b[u]!=scr.a[u])rl2[w[scr.b[u]]++]=u;});
    memset(mark,0,sizeof mark);no=0;for(int i=cur.n-1;i>=0;i--){int u=cur.ord[i];if(scr.alive[u]&&!rvis(u))return false;}for(int i=0;i<s;i++)if(!rvis(i))return false;
    if(no!=scr.n)return false;reverse(out,out+no);return true; }
  bool schedule(bool both){ int pk,ps; if(!forward())return false; sX=pressure(scr,out,no,speak,spsi);memcpy(scr.ord,out,no*sizeof(int16_t));
    if(both||sX>(hard?X:0)){ if(backward()){int x2=pressure(scr,out,no,pk,ps);if(x2<sX||(x2==sX&&ps<spsi)){sX=x2;speak=pk;spsi=ps;memcpy(scr.ord,out,no*sizeof(int16_t));}} }
    return true; }
  void setpos(Prog&p){for(int i=0;i<p.n;i++)p.pos[p.ord[i]]=i;}

  // one schedule move on program p (which = its own pressure numbers). Keeps x non-increasing when `nox`.
  bool smove(Prog&p,int&x,int&pk,int&ps,double Ts,bool nox,int capp){ int n=p.n,i=rng.pick(n),u=p.ord[i];int lo=0,hi=n-1;int a=p.a[u],b=p.b[u];
    // walk outwards to the window limits
    int j; if(rng.next()&1){ lo=max(a<s?-1:p.pos[a],b<s?-1:p.pos[b])+1; if(lo>=i)return false; j=(rng.next()&3)?lo+rng.pick(i-lo):lo; }
    else { hi=i;while(hi+1<n){int q=p.ord[hi+1];if(p.a[q]==u||p.b[q]==u)break;hi++;} if(hi<=i)return false; j=(rng.next()&3)?i+1+rng.pick(hi-i):hi; }
    int16_t t[NID];memcpy(t,p.ord,n*sizeof(int16_t));if(j<i){memmove(t+j+1,t+j,(i-j)*sizeof(int16_t));t[j]=u;}else{memmove(t+i,t+i+1,(j-i)*sizeof(int16_t));t[j]=u;}
    int pk2,ps2,x2=pressure(p,t,n,pk2,ps2);st.smv++; if(nox&&x2>x)return false;if(pk2>capp)return false;if(ps2>ps&&ps2-ps>Ts*rng.expo())return false;
    int l=min(i,j),h=max(i,j);memcpy(p.ord+l,t+l,(h-l+1)*sizeof(int16_t));for(int q=l;q<=h;q++)p.pos[p.ord[q]]=q;x=x2;pk=pk2;ps=ps2;st.sacc++;return true; }

  // ---------- commit ----------
  void commit(){ uint8_t gone[NID];if(ndup)memset(gone,0,sizeof gone);
    for(int i=0;i<nr;i++){int id=removed[i];if(!cur.alive[id])continue;int sl=nslot[id];bool shared=false;
      if(ndup){gone[id]=1;int keep=-1;for(int q=0;q<cur.n;q++){int o=cur.ord[q];if(o!=id&&!gone[o]&&nslot[o]==sl){keep=o;if(scr.alive[o])break;}}if(keep>=0){if(srep[sl]==id)srep[sl]=keep;ndup--;shared=true;}}
      if(!shared)dropSlot(sl);}
    for(int i=0;i<nc;i++)if(cur.alive[changed[i]])dropSlot(nslot[changed[i]]);
    freeId.resize(freeId.size()-taken); for(int i=0;i<nr;i++)if(cur.alive[removed[i]])freeId.push_back(removed[i]);
    for(int i=0;i<nc;i++)if(scr.alive[changed[i]])addSlot(scr.v[changed[i]],changed[i]);
    setpos(scr);
    for(int i=0;i<na;i++){int id=added[i];if(!scr.alive[id]){freeId.push_back(id);continue;}int sl=vh.get(scr.v[id]);if(sl>=0){nslot[id]=sl;ndup++;if(srep[sl]>=s&&scr.pos[id]<scr.pos[srep[sl]])srep[sl]=id;}else addSlot(scr.v[id],id);}
    memcpy(&cur,&scr,sizeof(Prog));X=sX;peak=speak;psi=spsi;F=Fs;analyze(); }

  // ---------- objective ----------
  double nearest(const Prog&p,i64 t)const{ u64 best=~0ull;for(int i=0;i<NID;i++)if(p.alive[i]){i64 d=t-p.v[i];u64 ad=d<0?-(u64)d:d;if(ad<best)best=ad;}return (double)best; }
  double err(const Prog&p,int j)const{ return alpha+(1-alpha)*log2(1.0+nearest(p,P->tg[j]))/logL; }
  double energyA(const Prog&p)const{ double e=eps*p.n;for(u32 m=p.miss;m;m&=m-1){int j=__builtin_ctz(m);e+=alpha>=1?1.0:err(p,j);}return e; }

  bool finish(double thr,int type){ st.eval++; int dn=scr.n-cur.n; if(scr.n>NID-60)return false;
    if(mode==1){if(dn>thr)return false;} else {if(scr.n>N)return false;Fs=energyA(scr);if(Fs-F>thr)return false;}
    if(!schedule(mode==0))return false;
    if(mode==0){ if(sX>0){ if(Fs<F-0.2)rescue(0,NID); if(sX>0)return false; } }
    else { double dE=dn+(hard?0:lam*(sX-X)); bool ok=hard?sX<=X:(speak<=cap&&dE<=thr);
      if(!ok&&dn<0){rescue(hard?X:(int)floor(X+(thr-dn)/max(lam,1e-9)),hard?NID:cap);dE=dn+(hard?0:lam*(sX-X));ok=hard?sX<=X:(speak<=cap&&dE<=thr);if(ok)st.rescued++;} if(!ok)return false; dn=(dE<-1e-9)?-1:(dE>1e-9);}
    double dF=mode==1?dn:Fs-F;int c=dF<-1e-9?0:dF>1e-9?2:1; st.acc[type][c]++;
    if(type<=TP3){int best=0;for(int i=0;i<na;i++)if(scr.alive[added[i]]){int r=0;for(int q=0;q<scr.n;q++){int o=scr.ord[q];if(cur.alive[o]&&(scr.a[o]==added[i]||scr.b[o]==added[i]))r++;}best=max(best,r);}(best>=2?st.multi:st.single)[c]++;}
    commit();return true; }
  // order moves on the candidate until its excess is at most `goal` and its peak at most `pk` (bounded, same bound in every arm)
  void rescue(int goal,int pk){ if(goal<0)return;setpos(scr);for(int i=0;i<400&&(sX>goal||speak>pk);i++)smove(scr,sX,speak,spsi,1.0,false,NID); }

  // ---------- candidate from a recipe ----------
  int evictions=0; long pinnedOut=0; // v3: outputs that are also a pinned proxy are never evicted (their value would stay while the output counts as missing)
  bool tryRec(int z,const Rec&r,double thr,bool opp,int type){ begin();int id[3];auto R=[&](int x){return x<0?id[-x-1]:x;};
    for(int i=0;i<r.k;i++)id[i]=mk(r.v[i],r.op[i],R(r.x[i]),R(r.y[i]),-1);
    if(z>=0){int ox=scr.a[z],oy=scr.b[z];setder(z,r.zop,R(r.zx),R(r.zy));gc(ox);if(oy!=ox)gc(oy);if(scr.alive[ox])tryRemove(ox);if(oy!=ox&&scr.alive[oy])tryRemove(oy);}
    else {int j=-z-1;int t=mk(P->tg[j],r.zop,R(r.zx),R(r.zy),j);scr.miss&=~(1u<<j);unproxy(j);(void)t;}
    if(opp)for(int i=0;i<r.k;i++)if(scr.alive[id[i]])opportunistic(id[i]);
    if(mode==0)for(int k=0;k<3&&scr.n>N;k++)if(!evict())break;
    return finish(thr,type); }
  void unproxy(int j){int p=scr.proxy[j];scr.proxy[j]=-1;if(p>=0&&scr.alive[p]){bool used=false;for(int q=0;q<MT;q++)if(scr.proxy[q]==p)used=true;if(!used){scr.pin[p]=0;gc(p);}}}
  bool evict(){ if(!nleaf)return false; int need=scr.n-N,best=-1; for(int k=0;k<6;k++){int u=leaf[rng.pick(nleaf)];if(!scr.alive[u]||scr.cnt[u]||scr.tj[u]<0)continue;if(scr.pin[u]){pinnedOut++;continue;}if(best<0||(pc[u]>=need&&pc[best]<need))best=u;if(pc[best]>=need)break;} if(best<0)return false; uncover(best);return true; }
  void uncover(int u){int j=scr.tj[u];scr.miss|=1u<<j;scr.tj[u]=-1;gc(u);}

  bool pickder(i64 w,const PairIndex::E*e,int zpos,char&op,int&x,int&y){ if(e->cnt==1){decode(e->code,op,x,y);return true;} bool ok=false;int o=rng.pick(ns);char o2=0;int x2=0,y2=0;bool any=false;
    for(int k=0;k<ns&&!ok;k++){int sl=slist[(o+k)%ns];int a=srep[sl];relations(w,sval[sl],L,[&](i64 p,int rel){if(ok)return;int sq=vh.get(p);if(sq<0)return;int q=srep[sq];char oo;int xx,yy;mkop(rel,a,q,oo,xx,yy);if((a<s||cur.pos[a]<zpos)&&(q<s||cur.pos[q]<zpos)){op=oo;x=xx;y=yy;ok=true;}else if(!any){any=true;o2=oo;x2=xx;y2=yy;}});}
    if(!ok&&any){op=o2;x=x2;y=y2;ok=true;}return ok; }
  // upper estimate of how many nodes disappear when z stops reading its operands
  int potential(int z,const Rec&r){ int p=0,x=cur.a[z],y=cur.b[z];p=pot1(x,z,r);if(y!=x)p+=pot1(y,z,r);return p; }
  int pot1(int u,int z,const Rec&r){ if(u<s||cur.tj[u]>=0||cur.pin[u])return 0; if(u==r.zx||u==r.zy)return 0; for(int i=0;i<r.k;i++)if(r.x[i]==u||r.y[i]==u)return 0;
    for(int i=rst[u];i<rst[u+1];i++){int q=rl[i];if(q==z||dc[q]>=2)continue;bool ok=false;for(int k=0;k<r.k&&!ok;k++)relations(cur.v[q],r.v[k],L,[&](i64 p,int){if(ok)return;int sl=vh.get(p);if(sl>=0&&srep[sl]!=u&&srep[sl]!=q)ok=true;});if(!ok)return 0;}
    return pc[u]; }
  bool consider(int z,const Rec&r,double T,int type){ st.cand++; double thr=T*rng.expo(); bool opp=false;
    if(z>=0){ int need=r.k-(int)min(thr,8.0)*(mode==1); if(potential(z,r)<need){ if(r.k==0||rng.next()&7)return false;opp=true; } else opp=r.k>0&&(rng.next()&3)==0;
      if(r.k==0&&potential(z,r)==0&&(rng.next()&63))return false; }
    return tryRec(z,r,thr,opp,type); }

  // ---------- proposals ----------
  inline i64 rinv(i64 z,i64 a,u32 r,int&rel)const{ switch(r&7){case 0:case 1:case 2:if(z>a){rel=0;return z-a;}if(a>z){rel=2;return a-z;}return 0;case 3:case 4:if(z<=L-a){rel=1;return z+a;}return 0;
    case 5:case 6:if(a>1&&z>a){if(z%a==0){rel=3;return z/a;}return 0;}if(a>z&&a%z==0){rel=5;return a/z;}return 0;default:if(a>1&&(i128)z*a<=L){rel=4;return z*a;}return 0;} }
  inline i64 rpair(int i,int j,u32 r,char&op,int&x,int&y)const{ i64 a=sval[i],b=sval[j];x=srep[i];y=srep[j];switch(r&3){case 0:op='+';return a<=L-b?a+b:0;case 1:op='-';if(a>b)return a-b;swap(x,y);return b-a;default:op='*';return a>1&&b>1&&(i128)a*b<=L?a*b:0;} }
  int pickz(int k){ if(mode==0&&cur.miss&&rng.pick(100)<35){int c=__builtin_popcount(cur.miss),q=rng.pick(c);u32 m=cur.miss;while(q--)m&=m-1;return -1-__builtin_ctz(m);}
    if(nz[k]&&rng.pick(100)<(k==1?50:80))return zl[k][rng.pick(nz[k])]; return cur.ord[rng.pick(cur.n)]; }
  inline i64 zval(int z)const{return z>=0?cur.v[z]:P->tg[-z-1];}
  static constexpr int BS=32;
  bool batch(int type,double T){ struct C{Rec r;i64 key;int z;} ; static thread_local C c[BS];int m=0; st.look+=BS;
    for(int t=0;t<BS;t++){ C&q=c[m];int z=pickz(type==TP1?1:type==TP3?3:2);i64 zv=zval(z);u64 r=rng.next();int sa=slist[rng.pick(ns)];int a=srep[sa];if(a==z)continue;int rel;Rec&R=q.r;q.z=z;
      if(type==TP1){ i64 w=rinv(zv,sval[sa],r,rel);if(!w)continue;q.key=w;R.k=1;R.v[0]=w;char o;int x,y;mkop(rel,a,-1,o,x,y);R.zop=o;R.zx=x;R.zy=y; }
      else if(type==TP2A){ i64 w=rinv(zv,sval[sa],r,rel);if(!w)continue;int sb=slist[rng.pick(ns)],b=srep[sb];if(b==z||vh.get(w)>=0)continue;int r2;i64 c2=rinv(w,sval[sb],r>>8,r2);if(!c2)continue;
        q.key=c2;R.k=2;R.v[0]=c2;R.v[1]=w;mkop(r2,b,-1,R.op[1],R.x[1],R.y[1]);mkop(rel,a,-2,R.zop,R.zx,R.zy); }
      else if(type==TP2B){ int sb=slist[rng.pick(ns)];if(srep[sb]==z)continue;char o;int x,y;i64 w=rpair(sa,sb,r,o,x,y);if(!w||w==zv||vh.get(w)>=0)continue;int r2;i64 c2=rinv(zv,w,r>>8,r2);if(!c2)continue;
        q.key=c2;R.k=2;R.v[0]=c2;R.v[1]=w;R.op[1]=o;R.x[1]=x;R.y[1]=y;mkop(r2,-2,-1,R.zop,R.zx,R.zy); }
      else { int sb=slist[rng.pick(ns)],sc=slist[rng.pick(ns)];if(srep[sb]==z||srep[sc]==z)continue;
        if(r>>40&1){ // z=a.w1, w1=(b.c).w3
          i64 w1=rinv(zv,sval[sa],r,rel);if(!w1||vh.get(w1)>=0)continue;char o;int x,y;i64 w2=rpair(sb,sc,r>>8,o,x,y);if(!w2||w2==w1||vh.get(w2)>=0)continue;int r2;i64 w3=rinv(w1,w2,r>>16,r2);if(!w3)continue;
          q.key=w3;R.k=3;R.v[0]=w3;R.v[1]=w2;R.op[1]=o;R.x[1]=x;R.y[1]=y;R.v[2]=w1;mkop(r2,-2,-1,R.op[2],R.x[2],R.y[2]);mkop(rel,a,-3,R.zop,R.zx,R.zy);
        } else { // z=(a.b).w2, w2=c.w3
          char o;int x,y;i64 w1=rpair(sa,sb,r,o,x,y);if(!w1||w1==zv||vh.get(w1)>=0)continue;i64 w2=rinv(zv,w1,r>>8,rel);if(!w2||w2==w1||vh.get(w2)>=0)continue;int r2;i64 w3=rinv(w2,sval[sc],r>>16,r2);if(!w3)continue;
          q.key=w3;R.k=3;R.v[0]=w3;R.v[1]=w1;R.op[1]=o;R.x[1]=x;R.y[1]=y;R.v[2]=w2;mkop(r2,srep[sc],-1,R.op[2],R.x[2],R.y[2]);mkop(rel,-2,-3,R.zop,R.zx,R.zy); } }
      pi.pre(q.key);m++; }
    for(int t=0;t<m;t++){ C&q=c[t];Rec&R=q.r;i64 w=q.key;int z=q.z; if(w==zval(z))continue; int sl=vh.get(w);
      if(sl>=0){ int id=srep[sl];if(id==z)continue; // last new value already present: one node fewer
        Rec Q;Q.k=R.k-1;auto mp=[&](int x){return x==-1?id:x<-1?x+1:x;};for(int i=0;i<Q.k;i++){Q.v[i]=R.v[i+1];Q.op[i]=R.op[i+1];Q.x[i]=mp(R.x[i+1]);Q.y[i]=mp(R.y[i+1]);}Q.zop=R.zop;Q.zx=mp(R.zx);Q.zy=mp(R.zy);
        if(Q.k==0&&z>=0&&((cur.a[z]==Q.zx&&cur.b[z]==Q.zy)||(cur.a[z]==Q.zy&&cur.b[z]==Q.zx))&&cur.op[z]==Q.zop)continue;
        if(consider(z,Q,T,Q.k==0?TREW:type))return true; continue; }
      auto e=pi.find(w);if(!e)continue; bool dupv=false;for(int i=1;i<R.k;i++)if(R.v[i]==w||R.v[i]==zval(z))dupv=true;if(dupv)continue;
      if(!pickder(w,e,z>=0?cur.pos[z]:NID,R.op[0],R.x[0],R.y[0]))continue; if(R.x[0]==z||R.y[0]==z)continue;
      if(consider(z,R,T,type))return true; }
    return false; }

  // recompute a value just before a late reader (+1 instruction, lower pressure), or merge duplicates
  bool split(double T){ for(int k=0;k<8;k++){int u=cur.ord[rng.pick(cur.n)];if(nrd[u]<2)continue;sort(rl+rst[u],rl+rst[u+1],[&](int g,int h){return cur.pos[g]<cur.pos[h];});int c=1+rng.pick(nrd[u]-1);int q=rl[rst[u]+c];
      begin();dupEdit=true;int d=mk(cur.v[u],cur.op[u],cur.a[u],cur.b[u],cur.tj[u]);for(int i=rst[u]+c;i<rst[u+1];i++){int z=rl[i];if(scr.a[z]==u){scr.a[z]=d;scr.cnt[u]--;scr.cnt[d]++;}if(scr.b[z]==u){scr.b[z]=d;scr.cnt[u]--;scr.cnt[d]++;}}
      double thr=T*rng.expo();int p=cur.pos[q];memcpy(scr.ord,cur.ord,p*sizeof(int16_t));scr.ord[p]=d;memcpy(scr.ord+p+1,cur.ord+p,(cur.n-p)*sizeof(int16_t));
      sX=pressure(scr,scr.ord,scr.n,speak,spsi);double dE=1+(hard?0:lam*(sX-X));if(hard?(sX>X):(speak>cap))return false;if(dE>thr)return false;st.acc[TSPLIT][dE<-1e-9?0:dE>1e-9?2:1]++;Fs=F;commit();return true;}return false; }
  bool merge(double T){ if(!ndup)return false;for(int i=0;i<cur.n;i++){int d=cur.ord[i];int e=srep[nslot[d]];if(e==d)continue;begin();dupEdit=true;for(int k=rst[d];k<rst[d+1];k++){int z=rl[k];if(scr.a[z]==d){scr.a[z]=e;scr.cnt[d]--;scr.cnt[e]++;}if(scr.b[z]==d){scr.b[z]=e;scr.cnt[d]--;scr.cnt[e]++;}}gc(d);if(!scr.alive[d]&&finish(T*rng.expo(),TMERGE))return true;}return false; }

  // ---------- mode A only ----------
  bool drop(double T){ if(!nleaf)return false;begin();int u=leaf[rng.pick(nleaf)];if(cur.pin[u]){pinnedOut++;return false;}uncover(u);return finish(T*rng.expo(),TDROP); }
  bool nearMiss(double T){ if(!cur.miss)return false;int z;do z=pickz(1);while(z>=0);int j=-z-1;i64 t=P->tg[j]; u64 bd=~0ull;int bi=-1;for(int q=0;q<ns;q++){i64 d=t-sval[slist[q]];u64 ad=d<0?-(u64)d:d;if(ad<bd){bd=ad;bi=slist[q];}}
    int sa=(rng.next()&1)?bi:slist[rng.pick(ns)];i64 a=sval[sa];int kind=rng.pick(3); double want=kind==2?(double)t/(double)a:kind==0?(double)(t-a):(double)(t+a);
    if(want<1)return false;int bb=-1;double bdist=1e300;for(int q=0;q<ns;q++){double d=fabs((double)sval[slist[q]]-want);if(d<bdist){bdist=d;bb=slist[q];}}
    i64 b=sval[bb],v;char op;int x=srep[sa],y=srep[bb]; if(kind==2){op='*';v=evalop('*',a,b,L);}else if(kind==0){op='+';v=evalop('+',a,b,L);}else{op='-';swap(x,y);v=b>a?b-a:0;} if(v<=0||vh.get(v)>=0)return false;
    i64 d=t-v;u64 ad=d<0?-(u64)d:d;if(ad>=bd)return false; begin();int id=mk(v,op,x,y,v==t?j:-1);if(v==t)scr.miss&=~(1u<<j);unproxy(j);if(v!=t){scr.pin[id]=1;scr.proxy[j]=id;} for(int k=0;k<2&&scr.n>N;k++)if(!evict())break; return finish(T*rng.expo(),TNEAR); }
  // change one (preferably shared) value, let the change flow into every reader that has no way to keep its old value
  bool propagate(double T){ int u=-1;for(int k=0;k<8;k++){u=cur.ord[rng.pick(cur.n)];if(nrd[u]>=2)break;} int keep=(rng.next()&1)?cur.a[u]:cur.b[u];int sl=slist[rng.pick(ns)],o=srep[sl];if(o==u||(o>=s&&cur.pos[o]>=cur.pos[u]))return false;
    char op=OPC[rng.pick(3)];int x=keep,y=o;if(op=='-'&&cur.v[x]<cur.v[y])swap(x,y);i64 nv=evalop(op,cur.v[x],cur.v[y],L);if(nv<=0||vh.get(nv)>=0)return false;
    begin();int ox=scr.a[u],oy=scr.b[u];setder(u,op,x,y);auto lose=[&](int q){int j=scr.tj[q];if(j<0)return;scr.miss|=1u<<j;scr.tj[q]=-1;if(alpha<1&&scr.proxy[j]<0){scr.pin[q]=1;scr.proxy[j]=q;}};
    if(ndup)return false; scr.v[u]=nv;changed[nc++]=u;lose(u);claim(u); int olds[NID],nold=0;
    for(int i=cur.pos[u]+1;i<cur.n;i++){int q=cur.ord[i],qa=scr.a[q],qb=scr.b[q];if(scr.v[qa]==cur.v[qa]&&scr.v[qb]==cur.v[qb])continue; Der d;bool ok=false;
      relations(cur.v[q],nv,L,[&](i64 p,int rel){if(ok)return;int z=findv(p);if(z<0||z==q||z==u||(z>=s&&cur.pos[z]>=cur.pos[q]))return;mkop(rel,u,z,d.op,d.x,d.y);ok=true;});
      if(!ok&&dc[q]>=2)ok=altder(q,u,d); if(ok){olds[nold++]=qa;olds[nold++]=qb;setder(q,d.op,d.x,d.y);continue;}
      i64 r=evalop(scr.op[q],scr.v[qa],scr.v[qb],L);if(r<=0||nc>=24)return false;int f=findv(r);if(f>=0)return false;scr.v[q]=r;changed[nc++]=q;lose(q);claim(q);}
    gc(ox);gc(oy);for(int i=0;i<nold;i++)gc(olds[i]); for(int i=0;i<nc;i++)gc(changed[i]);
    for(int i=0;i<nr;i++)for(int k=0;k<nc;k++)if(changed[k]==removed[i]){changed[k]=changed[--nc];break;}
    return finish(T*rng.expo(),TPROP); }

  // ---------- consistency check against brute force ----------
  void validate(const char*where){ auto bad=[&](const char*m){throw runtime_error(string("validate ")+where+": "+m);}; int cnt[NID]={0};int n=0;
    for(int i=0;i<NID;i++)if(cur.alive[i]&&i>=s){n++;cnt[cur.a[i]]++;cnt[cur.b[i]]++;} if(n!=cur.n)bad("n"); for(int i=0;i<NID;i++)if(cur.alive[i]&&cnt[i]!=cur.cnt[i])bad("cnt");
    for(int i=0;i<cur.n;i++){int u=cur.ord[i];if(!cur.alive[u]||cur.pos[u]!=i)bad("pos");int x=cur.a[u],y=cur.b[u];if(!cur.alive[x]||!cur.alive[y])bad("dead operand");if((x>=s&&cur.pos[x]>=i)||(y>=s&&cur.pos[y]>=i))bad("order");if(evalop(cur.op[u],cur.v[x],cur.v[y],L)!=cur.v[u])bad("value");
      if(cur.cnt[u]==0&&cur.tj[u]<0&&!cur.pin[u])bad("dead node");}
    for(int j=0;j<P->m;j++){bool f=false;for(int i=0;i<NID;i++)if(cur.alive[i]&&cur.v[i]==P->tg[j]){f=true;if(cur.tj[i]!=j&&i>=s)bad("target flag");}if(f==(bool)(cur.miss>>j&1))bad("miss mask");}
    int pk,ps,x=pressure(cur,cur.ord,cur.n,pk,ps);if(x!=X||pk!=peak||ps!=psi)bad("pressure"); set<i64> V;for(int i=0;i<NID;i++)if(cur.alive[i])V.insert(cur.v[i]);if((int)V.size()!=ns)bad("slots");
    if((int)V.size()+ndup!=cur.n+s)bad("dups"); for(int q=0;q<ns;q++){int sl=slist[q];if(!V.count(sval[sl])||!cur.alive[srep[sl]]||cur.v[srep[sl]]!=sval[sl]||vh.get(sval[sl])!=sl)bad("slot rep");}
    map<i64,int> M;vector<i64> w(V.begin(),V.end());for(size_t i=0;i<w.size();i++)for(size_t k=i;k<w.size();k++){i64 a=w[k],b=w[i];if(a<=L-b)M[a+b]++;if(a!=b)M[a-b]++;if(b>1&&(i128)a*b<=L)M[a*b]++;if(b>1&&a%b==0)M[a/b]++;}
    if(M.size()!=pi.used)bad("pair index size");for(auto&z:M){auto e=pi.find(z.first);if(!e||(int)e->cnt!=z.second)bad("pair index count");if(e->cnt==1){char o;int a,b;decode(e->code,o,a,b);if(evalop(o,cur.v[a],cur.v[b],L)!=z.first)bad("pair code");}} }

  string json(const Prog&p,int K,bool&ok)const{ int last[NID];fill(last,last+NID,-1);for(int i=0;i<p.n;i++){last[p.a[p.ord[i]]]=i;last[p.b[p.ord[i]]]=i;} int reg[NID];vector<char> used(K,0);string o="[";ok=true;
    for(int i=0;i<s;i++){reg[i]=i;if(last[i]>=0)used[i]=1;}
    for(int i=0;i<p.n;i++){int u=p.ord[i],x=p.a[u],y=p.b[u],rx=reg[x],ry=reg[y];if(last[x]==i)used[rx]=0;if(last[y]==i)used[ry]=0;int d=0;while(d<K&&used[d])d++;if(d==K){ok=false;return "null";}reg[u]=d;if(last[u]>i)used[d]=1;
      if(i)o+=",";o+="[\"";o+=p.op[u];o+="\","+to_string(rx)+","+to_string(ry)+","+to_string(d)+"]";}return o+"]"; }
};
