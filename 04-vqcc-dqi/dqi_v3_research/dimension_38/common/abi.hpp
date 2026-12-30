// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../meta_flip_37/chair/bounded.hpp"
namespace r38 {
using windows37::Term;
// Solver returns n in 0..k-1, writing n verified candidate terms at out.
// PROVED is allowed only with rigorous exclusion of ALL reductions of this local tensor.
// UNKNOWN covers budget, memory, unsupported, or no witness without proof.
constexpr int PROVED=-2, UNKNOWN=-1;
int bound38(const Term* input,int k); // PROVED or UNKNOWN only
int fast38(const Term* input,int k,Term* out); // true maximal flattening >= k-2
int deep38(const Term* input,int k,Term* out); // other cases
void choose38(const Term* full,int n,int k,int* idx,uint64_t rng_seed); // k distinct zero-based indices
}
