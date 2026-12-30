// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
namespace windows37 {
using U=uint64_t;
struct Term {U m[3]{};};
struct Stats {
    U trials=0, eligible=0, blocked=0, skipped=0, nodes=0, solved[3]={}, proved=0;
    U local=0, universal=0, unisolves=0, invalid=0, changes=0, unequal=0;
    U width[5]={};
};
int reduce(const Term* terms,int k,Term* out,Stats& st,int budget);
void select(const Term* terms,int n,int k,int* idx,U r);
int test();
}
