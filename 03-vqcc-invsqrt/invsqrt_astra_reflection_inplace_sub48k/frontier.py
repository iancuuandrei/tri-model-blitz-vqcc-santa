# SPDX-License-Identifier: Apache-2.0
"""Verify the best predicted score at each of the practical widths without touching the frozen run."""
from pathlib import Path
import subprocess,json,hashlib
from fuse import make,price,angles
from nativepack import encode
def h(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def main():
    variants=json.loads(Path('final_prices.json').read_text())
    summaries={}
    for Q in (46,47,48):
        best=min((v for v in variants if v['Q']==Q),key=lambda d:d['expected_score'])
        fitpath='n'+'_'.join(map(str,best['spec']))
        fit=json.loads(Path(fitpath+'_33.json').read_text())
        layout={key:best[key] for key in ('Q','rootfree','undo','endfree','spec')}
        c=make(**layout)
        stats=price(c,fit)
        assert abs(stats['expected_score']-best['expected_score'])<1e-5
        stem=f'front{Q}'
        c.dump(stem+'.kmx',fit['angles'])
        Path(stem+'.tsv').write_text(angles(fit['angles']))
        raw=encode(stem+'.kmx')
        Path(stem+'.kmb').write_bytes(raw)
        output=subprocess.check_output(['.\\proof.exe',stem+'.kmx',stem+'.tsv',stem+'.raw'])
        v=json.loads(output)
        assert v['n']==3133452 and v['branch_residuals']==v['bad_outputs']==0
        assert h(stem+'.raw')==h(fitpath+'.raw')
        if Q==47:assert Path('invsqrt.kmb').read_bytes()==raw
        summaries[Q]=dict(layout=layout,fit=fitpath+'_33.json',proof=v,binary_sha256=h(stem+'.kmb'),control_sha256=h(stem+'.raw'),**stats)
        print(Q,stats['toffoli'],stats['expected_score'],v,flush=True)
    Path('frontier.json').write_text(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
