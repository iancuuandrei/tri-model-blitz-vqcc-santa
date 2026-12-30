// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
namespace geom37 {
void initialize(int s,int n,const uint16_t*u,const uint16_t*v);
int distance(int s,int n,const uint16_t*u,const uint16_t*v);
bool refresh(int s,int n,const uint16_t*u,const uint16_t*v,uint16_t*b);
int test();
}
