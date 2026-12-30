# SPDX-License-Identifier: Apache-2.0
"""A local margin estimate for choosing constrained runs to audit. No release path."""
from working_set import limit_rss
limit_rss(358)
from book_recover import incumbent
from physics import summary,decode,N,Raw,json,sys,np,HERE
from grouped import y_of
from screen_books import exact
from types import SimpleNamespace
from scoreboard import physical_mixed
from schedule import plant_sign_gauge
import states

class Diagnostic:
    def trial(self,eng,tag,q,w,one,o):
        y=y_of(decode(q,eng.edges),w)
        val=summary(eng.raw,y,w,o,decode(one,eng.edges))[0]
        return dict(e1=val['e1_mHa'],e2=exact(y,eng.raw.M),lam=float(val['lambda_eff']),gap=float(val['E_gap']))

def run(raw,folder,high):
    p=states.read(folder/'grid')
    plans=json.loads((folder/'plans.json').read_text())['plans']
    tree,w,o,one,q=(p[k] for k in ('tree','w','o','one','q'))
    full=np.vstack((one,q))
    advanced=plant_sign_gauge(full,tree,5,high)[0]
    eng=SimpleNamespace(checks=Diagnostic(),raw=raw,edges=tree)
    result=incumbent(eng,q,w,one,o,plans,'probe')
    result.update(source=folder.name,m16=physical_mixed(full,16),planted=physical_mixed(advanced,16))
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    raw=Raw();raw.dual()
    high=json.loads((HERE/'submission_11_127_37.schedule.json').read_text())['gauge']
    for tag in sys.argv[1:]:
        assert tag.isalnum()
        run(raw,HERE/'runs'/'R11B'/tag,high)
    assert 'torch' not in sys.modules
