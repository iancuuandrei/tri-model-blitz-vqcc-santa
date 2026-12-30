# SPDX-License-Identifier: Apache-2.0
"""Retain the #83 optimal row update, pruning only when a sorted lower bound cannot improve it."""
from working_set import limit_rss
limit_rss(1038)
from pathlib import Path
src=Path('chain.cpp').read_text()
a=src.index('        for(int b=0;b<S;b++){')
b=src.index('\n    }\n}',a)
src=src[:a]+'''        // A sorted lower bound is useful on wide codes. This is the exact min-plus XOR convolution.
        const float mn=*std::min_element(a,a+S);
        int order[1024];
        std::iota(order,order+S,0);
        std::sort(order,order+S,[&](int i,int j){return sums[i]<sums[j];});
        for(int b=0;b<S;b++){
            double best=1.e90;
            for(int j=0;j<S;j++){
                int t=order[j];
                if(sums[t]+double(mn)>=best)break;
                best=std::min(best,sums[t]+a[t^b]);
            }
            out[(size_t)i*S+b]=best;
        }'''+src[b:]
Path('tags96.cpp').write_text('// Astra 96. Exact min-plus pruning on tag retuning.\n#include <numeric>\n'+src)
src=Path('speed83.cpp').read_text().replace('k>12','k>14')
Path('trellis96.cpp').write_text('// Astra 96. Support k=14 for 16-dimensional pairs.\n'+src)

