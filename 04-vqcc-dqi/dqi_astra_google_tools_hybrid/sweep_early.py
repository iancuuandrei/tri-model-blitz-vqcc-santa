# SPDX-License-Identifier: Apache-2.0
"""Generate the second member's independent retention price curve."""
from pathlib import Path
import pickle, sys
from post import ROOT,K,extract_view,dump,sweep
def main():
    folder=ROOT/'early'
    sys.path.insert(0,str(folder/'code'))
    import retain
    out=folder/'post_0_8'
    k=K.read(str(folder/'full.kmb'))
    if not (out/'planning.pkl').exists():
        view=out/'quantum.view'
        extract_view(k,view)
        reg=retain.read_registers(view)
        assert len(reg)==840
        occ,idle,n=retain.scan(view,reg)
        repl,post,st=retain.plan(occ,idle,k.num_bits,n_lines=n,extra=[],max_hops=8)
        print('early retention',st,flush=True)
        dump(out/'retention.json',st)
        compact={j:v for j,v in occ.items() if len(v)>1}
        with (out/'planning.pkl').open('wb') as f:
            pickle.dump((compact,idle,n,k.num_qubits,k.num_bits,int(k.counts['qqq'])),f,protocol=5)
        del compact,occ,idle
    sweep(folder,8)
if __name__=='__main__':main()
