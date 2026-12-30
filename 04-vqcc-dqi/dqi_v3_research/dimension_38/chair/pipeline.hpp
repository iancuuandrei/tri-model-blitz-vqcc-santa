// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../common/profile.hpp"
namespace r38 {
enum Lane {L_NONE=0,L_AXES=1,L_FAST=2,L_BOUND=3,L_PLANE=4,L_DEEP=5,L_LEGACY=6,L_PAIR=7};
struct Trace {int lane=0, peeled=0, z=0,d=0,h=0,branch=0;uint64_t tests=0;};
// Return length of witness built into out, PROVED or UNKNOWN, as in common/abi.hpp.
int solve38(const Term* in,int k,Term* out,Trace& tr,int policy=0);
}
