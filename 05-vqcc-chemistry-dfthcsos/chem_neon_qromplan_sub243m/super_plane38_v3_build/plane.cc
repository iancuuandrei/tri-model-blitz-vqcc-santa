// SPDX-License-Identifier: Apache-2.0
#include <iostream>
#include <numeric>
#include <set>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "plan.h"
#include "engine38.h"
using namespace vq;
int main(int argc,char **argv){
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    unsigned char table[1219][5];
    if(fread(table,1,sizeof(table),stdin)!=sizeof(table)) return 3;
    for(int t=0;t<std::atoi(argv[1]);t++){
        e38::Engine38 e;
        e.A=1219; e.sel=11; e.J=5; e.brot=7; e.scratch=81; e.seed=73811+std::atoi(argv[2])+t; e.wired.assign(5,0);
        for(int j=0;j<5;j++)for(int b=0;b<6;b++){
            BitVec v(e.A);
            for(size_t i=0;i<e.A;i++)v.set(i,(table[i][j]>>b)&1);
            e.targets.push_back({11+7*j+b,v});
        }
        e.run();
    }
}
