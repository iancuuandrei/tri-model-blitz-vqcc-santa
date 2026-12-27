from pathlib import Path
src=Path('narrow.cc')
s=src.read_text().replace('#include "subalgebra.cc"','#include "subalgebra.cc"\n#include "residue.inc"')
s=s.replace('    for(int step=0;', '    Residue compact(full);\n    for(int step=0;')
i=s.index('            Elt R=full;');j=s.index('            // Adjust',i)
s=s[:i]+'''            u64 ker[64];int nk=0;u64 z=0;
            if(compact.ok){
                if(!compact.solve(a,b,ker,nk,z))continue;
            }else{
                Elt R=full;
                for(int j=0;j<32;j++){
                    Vec h=lo(1ull<<j);
                    u64 v=1ull<<j;
                    if(!R.push(h&b,v))ker[nk++]=v;
                    v=1ull<<(32+j);
                    if(!R.push(h&a,v))ker[nk++]=v;
                }
                if(R.push(a&b,z))continue;
            }
'''+s[j:]
src.write_text(s)
