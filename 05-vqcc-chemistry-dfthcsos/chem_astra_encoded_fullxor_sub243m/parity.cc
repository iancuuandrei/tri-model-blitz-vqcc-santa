// SPDX-License-Identifier: Apache-2.0
// Dispatch a chosen binary relation space to the vendored GF(2^16)
// self-reduction. The planner verifies each extracted cover again over GF(2).
#include "gen/dfthcsos/solve/parity.h"
using namespace sat_parity;
extern "C" int solve_phi(int n,int b,int d,const unsigned long long* coeff,unsigned long long seed,unsigned* out) {
  Instance I; I.b=b; I.n=n;
  for(int j=0;j<d;j++){
    BitVec v(n*b); v.w[0]=coeff[2*j]; if(v.w.size()>1) v.w[1]=coeff[2*j+1];
    I.phi.push_back(v);
  }
  auto p=solve(I,seed);
  if(!p.feasible || p.prods.size()!=(n*b-d+1)/2) return -1;
  int i=0;
  for(auto &t:p.prods){out[i++]=t.s;out[i++]=t.y1;out[i++]=t.y2;}
  return i/3;
}
