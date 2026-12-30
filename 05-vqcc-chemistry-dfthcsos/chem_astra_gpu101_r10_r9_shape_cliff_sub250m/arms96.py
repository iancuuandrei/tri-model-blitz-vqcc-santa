# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
"""A run is a partition of the 15 batches into free leaders and disjoint islands."""
def specs(regular,m=22,omega=(),local=False,seed=696):
    width=([m]*len(regular) if type(m)==int else m)
    assert len(regular)==len(width)
    batches={**dict(zip(regular,width)),**dict.fromkeys(omega,'omega')}
    if local:batches[14]='local'
    assert len(batches)==len(regular)+len(omega)+int(local)
    assert all(1<=k<=14 for k in batches)
    chains=[]
    for k in sorted(batches):
        typ=batches[k]
        if k-1 in batches:
            assert typ==batches[k-1] and type(typ)==int and typ>=20 and k-2 not in batches
            chains[-1]['stop']+=1
        else:chains.append(dict(start=k-1,stop=k+1,mode=typ))
    return dict(batches=batches,chains=chains,seed=seed,fb=0)
ARMS={}
