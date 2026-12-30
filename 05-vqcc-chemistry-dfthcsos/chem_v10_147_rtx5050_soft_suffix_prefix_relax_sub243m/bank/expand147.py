# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
src=Path('terminal147.py').read_text()
a=src.index('            for _ in range(conj_tries):')
b=src.index('        if found_conj is not None:',a)
src=src[:a]+'''            # #147. With the first two controls fixed the available products
            # depend linearly on the choice of the third control. Retain the
            # exact phase-repair coefficients and the pending live wire.
            deficit=max_rank-len(R)
            extra_shift=shift+256
            if deficit<=28:
                for _ in range(120 if deficit<=16 else 14000):
                    a,b=[int(rng.integers(1,1<<nl)) for j in range(2)]
                    if a==b:continue
                    ab=dot(a,l_vals)&dot(b,l_vals)
                    temp=R.copy()
                    for i,val in enumerate(l_vals):
                        z=d._add(temp,ab&val,1<<(extra_shift+i))
                        if z is None:continue
                        code=z&((1<<extra_shift)-1)
                        if not code>>shift:continue
                        third=z>>extra_shift
                        syn=synthesize_linear_to_wires([dot(x,l_bits) for x in (a,b,third)],live_nonconst)
                        if syn is not None:
                            found_conj=(code,syn)
                            break
                    if found_conj:break
''' +src[b:]
Path('phase147.py').write_text('# Modified by #147. Apache-2.0\n'+src)
src=Path('lifted147.py').read_text().replace('from stream38_cczif import','from phase147 import').replace('        if max_ccz > 0:', '        if max_ccz > 0 and br>=3:')
src=src.replace('                if best_term is None or br + 0.5 * n_ccz < best_term[0]:','                print("TERMINAL",br,n_ccz,flush=True)\n                if best_term is None or br + 0.5 * n_ccz < best_term[0]:')
Path('phasecache147.py').write_text(src)
Path('tryphase147.py').write_text(Path('ordertry147.py').read_text().replace('from lifted147','from phasecache147'))
