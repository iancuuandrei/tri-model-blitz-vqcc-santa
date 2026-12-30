// SPDX-License-Identifier: Apache-2.0
// Secondary exact tests. Never return an exclusion after incomplete work.
#pragma once
#include "pipeline.hpp"
namespace r38 {
struct Proof38 {
    int route=0,mode=-1,projected=0;
    long long tested=0,profiles=0,nodes=0;
};
// Input up to 14 products, out length at least k. An exhausted bound is UNKNOWN.
int rescue38(const Term* in,int k,Term* out,Proof38& trace,long long perAxis=2500000,bool project=true);
int cascade38(const Term* in,int k,Term* out,Proof38& trace,long long perAxis);
int combined38(const Term* in,int k,Term* out,Trace& front,Proof38& trace,long long perAxis=2500000);
}
