#include "pa.h"
// how many productive single-helper swaps does the ordered engine see vs the closure definition?
struct D : Eng {
  // closure size check: is V\{u}+w closed? values list
  bool closed(const vector<u64>& vals, const unordered_map<u64,int>& ix, int skip){ // brute: BFS using all pairs known
    int m=vals.size(); vector<char> h(m,0); vector<int> q; for(int i=0;i<m;i++) if(st.count(vals[i])) h[i]=1,q.push_back(i); int cnt=q.size();
    for(size_t k=0;k<q.size();k++){ int a=q[k]; for(size_t l=0;l<=k;l++){ int b=q[l]; u64 x=max(vals[a],vals[b]),y=min(vals[a],vals[b]); u64 c[4]={x+y,x-y,(u128)x*y<=L?x*y:0,(x%y==0)?x/y:0}; for(u64 z:c) if(z&&z<=L){ auto it=ix.find(z); if(it!=ix.end()&&it->second!=skip&&!h[it->second]){h[it->second]=1;q.push_back(it->second);cnt++;} } } }
    return cnt==m-(skip>=0); }
  set<u64> st;
};
int main(int argc,char**argv){ auto P=loadPuzzles("work/puzzles.csv"); auto J=loadJobs(argv[1]); int lim=atoi(argv[2]);
 for(auto&j:J){ auto&p=P[j.id]; vector<Step> stp; replay(p,j.prog,&stp); if((int)stp.size()>lim) continue; Cfg C; C.ghosts=0; C.wall=0; unique_ptr<D> E(new D); E->init(p,stp,C,1); E->st=set<u64>(p.S.begin(),p.S.end()); E->setT(0.0001);
  // exact: candidates with >=2 relations
  vector<u64> V(p.S.begin(),p.S.end()); { set<u64> s(V.begin(),V.end()); V.assign(s.begin(),s.end()); } for(int q=1;q<=E->n;q++) V.push_back(E->val[E->ord[q]]); int m=V.size(); map<u64,int> rc; for(int a=0;a<m;a++) for(int b=0;b<=a;b++){ u64 x=max(V[a],V[b]),y=min(V[a],V[b]); set<u64> z; if(x+y<=p.L) rc[x+y]++; if(x>y&&x-y!=y) rc[x-y]++; if(y>1&&(u128)x*y<=p.L) rc[x*y]++; if(y>1&&x>y&&x%y==0&&x/y!=y) rc[x/y]++; }
  set<u64> inV(V.begin(),V.end()), tg(p.T.begin(),p.T.end()); map<u64,int> prod; int nc=0; for(auto&[w,c]:rc) if(c>=2&&!inV.count(w)){ nc++; vector<u64> V2=V; V2.push_back(w); unordered_map<u64,int> ix; for(int i=0;i<(int)V2.size();i++) ix[V2[i]]=i; int o=0; for(int u=0;u<m;u++) if(!E->st.count(V2[u])&&!tg.count(V2[u])&&E->closed(V2,ix,u)) o++; if(o) prod[w]=o; }
  // engine: try each w many times under random orders
  map<u64,int> seen; int trials=40; vector<double> frac; double tot=0; for(int t=0;t<trials;t++){ for(int k=0;k<(t?200:0);k++) E->relocate(); if(t==1){ printf("   as-is order: %.0f productive\n", tot); } 
     int cnt=0; for(u32 b=0;b<E->B;b++){ const u32* e=E->tb+16*(size_t)b; for(int l=0;l<16;l++) for(int l2=l+1;l2<16;l2++) if(e[l]&&e[l2]&&((e[l]^e[l2])&0xFFF00000u)==0){ // collect group containing l first occurrence
          bool first=true; for(int q=0;q<l;q++) if(e[q]&&((e[q]^e[l])&0xFFF00000u)==0) first=false; if(!first) break; u32 grp=0; for(int q=0;q<16;q++) if(e[q]&&((e[q]^e[l])&0xFFF00000u)==0) grp|=1u<<q; 
          // evaluate without committing: copy engine state cheaply
          int na0=E->nAcc; static thread_local Eng* sv=nullptr; (void)na0; int self=0; vector<array<int,3>> R; for(int q=0;q<16;q++) if(grp>>q&1){ int i=(e[q]>>9)&511,jj=e[q]&511,o=(e[q]>>18)&3; if(i==jj&&o==1) self=i; else R.push_back({i,jj,o}); } if(self||R.size()<2) break; auto kv=[&](array<int,3>&r){u64 a=E->val[r[0]],b=E->val[r[1]]; return r[2]==0?a+b:r[2]==1?a-b:r[2]==2?a*b:a/b;}; u64 key=kv(R[0]); bool ok=true; for(auto&r:R) ok&=kv(r)==key; if(!ok) break;
          int bc=1<<30,r0=-1; for(int r=0;r<(int)R.size();r++){ int c=max(E->tt[R[r][0]],E->tt[R[r][1]]); if(c<bc) bc=c,r0=r; } int w=E->fre.back(); E->val[w]=key; E->na=E->nw=0; E->flg[w]=0; E->da[w]=E->db[w]=0; for(int r=0;r<(int)R.size();r++) if(r!=r0){ int x=R[r][0],y=R[r][1]; if(x==y) continue; if(E->tt[x]<E->tt[y]) swap(x,y); if(E->tt[x]<=bc||E->tt[y]>=E->tt[x]) continue; bool dup=false; for(int k=0;k<E->nw;k++) dup|=E->W[k].x==x; if(dup) continue; E->W[E->nw++]={x,w,y}; } if(!E->nw) break; E->A[E->na++]={w,R[r0][0],R[r0][1],1}; int dE=E->simulate(); E->undo(); if(dE<=0){ cnt++; seen[key]++; } break; } }
     tot+=cnt; }
  int hit=0; double avg=0; for(auto&[w,o]:prod) if(seen.count(w)){hit++; avg+=seen[w]/(double)trials;} int extra=0; for(auto&[w,c]:seen) if(!prod.count(w)) extra++;
  printf("%s n %d cand %d exact productive %zu | engine sees %.1f per state; union over orders %d (mean visibility %.2f), extra %d\n", j.id.c_str(), E->n, nc, prod.size(), tot/trials, hit, avg/max(1,hit), extra); fflush(stdout);
 } }
