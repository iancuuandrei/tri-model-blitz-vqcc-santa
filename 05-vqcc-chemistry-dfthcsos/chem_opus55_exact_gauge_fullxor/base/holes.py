# SPDX-License-Identifier: Apache-2.0
"""Does giving the run-final coded loader (k=6, k=10) its dead words help?"""
from pipe import *
pack=dict(np.load('guarded.npz'));w=pack['angle_words'].copy();orig=w.copy()
dead=deadmask(orig,pack['tree_edges'])
out=Path('../runs/holes');out.mkdir(parents=True,exist_ok=True)
r=c4run([6],w.copy(),dead,out,616,False);print('k6 dead',[(x['k'],x['ccx'],[g['products'] for g in x['groups']]) for x in r],flush=True)
w2=w.copy()
r=c4run([8,9,10],w2,dead,out,753,True);print('run c all dead',[(x['k'],x['ccx'],[g['products'] for g in x['groups']]) for x in r],flush=True)
pack['angle_words']=w2;np.savez(out/'factor_c.npz',**pack)
