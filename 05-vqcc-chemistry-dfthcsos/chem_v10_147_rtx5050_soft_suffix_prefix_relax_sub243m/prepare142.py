# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import ast
def subset(file, names):
    src=Path(file).read_text(encoding="utf-8-sig")
    return '\n'.join(ast.get_source_segment(src,n) for n in ast.parse(src).body if getattr(n,'name',None) in names.split())+'\n'
pre='# SPDX-License-Identifier: Apache-2.0\n# Math only, extracted from #124, #136 and A100 job_04d by prepare142.py\nimport sys,numpy as np\nd=sys.modules[__name__]\n'
src=pre+subset('inputs/algebra.py','each ix pack _bits _add _span _solve _gf2_nullspace _gf2_col_basis')+subset('inputs/t_hyperplane.py','unpack_bits_35 contract_general detect_invariant_controls')+subset('inputs/job04d.py','_gf2_rank make_car5_rows canonicalize_with_car5 _dp_xor_group _build_balanced_lut project_balanced_lane_r2l _labels_ghl project_trellis_r2l verify_layout_ranks')
src=src.replace('for trial in range(3):','for trial in range(4):').replace('            s_grid = np.arange(1 << k, dtype=np.uint16)[None, :] ^ curr_syn[:, None]\n            price_delta = np.take_along_axis(price_p, s_grid, axis=1)','''            price_delta = price_p
            for i in range(0,A,32):
                ix = slice(i,i+32)
                price_delta[ix] = np.take_along_axis(price_p[ix], np.arange(1<<k,dtype=np.uint16)[None,:]^curr_syn[ix,None], axis=1)''')
src=src.replace('        if move_mode == "both":\n            P =','        if move_mode == "both":\n            P =').replace('    _, P_best, y_best, curr_syn = best','''        from common import log
        log("race",nb=nb,m=m,seed=t_seed,score=sc,best=best[0],mode=move_mode)
        if move_mode=="both":del price
        else:del price_p,price_delta
    _, P_best, y_best, curr_syn = best''')
src=src.replace('part[:len(rows)] += price[rows][:, z ^ low[l]]','part[:len(rows)] += price[rows[:,None], z ^ low[l]]').replace('part[:len(rows)] += price[rows][:, z ^ y]','part[:len(rows)] += price[rows[:,None], z ^ y]')
Path('math142.py').write_text(src)
guard=Path('guard135.py').read_text().replace('VQCC139','VQCC142').replace('1200000000','1100000000').replace('920000000','1020000000').replace('min(.35,(2800<<20)/size)','min(.32,(2380<<20)/size)').replace('assert free>=2400','assert free>=5100')
Path('guard142.py').write_text(guard)

