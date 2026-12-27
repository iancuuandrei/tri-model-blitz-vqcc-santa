from pathlib import Path
exact=Path('exacttail.inc').read_text()
s=exact[exact.index('struct Bin'):];s=s[:s.index('static int simulate')].replace('[153]','[157]')
suffix=Path('finish.cc').read_text().split('\n',2)[-1].replace('H[86]','H[90]').replace('live==86','live==90').replace('i<153','i<157')
i=suffix.index('    Vec L[90]')
suffix=suffix[:i]+'''    // Four non-linear low coordinates can ride on the high cache.
    // Test closure only on the intersection with the pure high algebra.
    Vec pure[90]{},lead[4]{};
    int nh=0;
    for(int j=0;j<live;j++){
        Vec x=H[j];
        int i=0;
        while((i=x.lead())>=153){
            if(lead[i-153].lead()<0){lead[i-153]=x;break;}
            x=x^lead[i-153];
        }
        if(i<153)pure[nh++]=x;
    }
    if(nh!=86)return 10000;
    Vec L[90]{};
    std::copy(H,H+9,L);std::copy(A,A+d,L+9);
    *tower=closure(pure,nh,L,9+d)-9;
    return cost;
}
'''
Path('widecache.cc').write_text('// SPDX-License-Identifier: Apache-2.0\n#include "tower.inc"\n'+s+suffix)
