#include "pa.h"
int main(int argc,char**argv){ auto P=loadPuzzles("work/puzzles.csv"); auto J=loadJobs(argv[1]); 
 // clock test
 { double t=wallNow(); u64 c=__rdtsc(); volatile u64 x=1; u64 y=1; for(int i=0;i<200000000;i++){ y=y*6364136223846793005ull+1; } x=y; double d=wallNow()-t; printf("mul loop: %.2f ns/iter (4 cycles => %.2f GHz), tsc %.2f GHz\n", d/0.2, 4*0.2/d, (__rdtsc()-c)/d/1e9); }
 for(auto&j:J){ auto&p=P[j.id]; vector<Step> st; replay(p,j.prog,&st); Cfg C; C.ghosts=atoi(argv[2]); C.wall=0; unique_ptr<Eng> E(new Eng); E->init(p,st,C,1); E->run(1.0); E->setT(1e-3);
  // frozen visits
  int s=E->ord[E->n]; double t=wallNow(); int it=0; for(;it<20000;it++){ E->densePop(s); E->pairs<0>(s); E->pairs<1>(s); E->densePush(s);} double d=wallNow()-t; printf("%s np %d B %u: del+add %.2f us", j.id.c_str(), E->np, E->B, d/it*1e6);
  t=wallNow(); for(it=0;it<200000;it++) E->refresh(); printf(" refresh %.3f us", (wallNow()-t)/it*1e6);
  // bucket scan only
  { t=wallNow(); u64 g=0; for(it=0;it<20000000;it++){ u32 b=E->rng.below(E->B); __m512i x=_mm512_load_si512(E->tb+16*(size_t)b); __mmask16 nz=_mm512_test_epi32_mask(x,x); __m512i c=_mm512_conflict_epi32(_mm512_and_si512(x,_mm512_set1_epi32(0xFFF00000))); g+=__builtin_popcount(_mm512_mask_test_epi32_mask(nz,c,c)); } printf(" scan %.2f ns (dup %.2f)", (wallNow()-t)/it*1e9, (double)g/it); }
  { t=wallNow(); u64 g=0; int acc=0; for(it=0;it<3000000;it++){ u32 b=E->rng.below(E->B); u64 a0=E->nAcc; if(E->visit(b)) acc++; } double d2=wallNow()-t; printf(" visit %.2f ns acc %d sims %.3f/vis grp %.3f/vis\n", d2/it*1e9, acc, (double)E->nSim/E->nVis, (double)E->nGrp/E->nVis); }
 } }
