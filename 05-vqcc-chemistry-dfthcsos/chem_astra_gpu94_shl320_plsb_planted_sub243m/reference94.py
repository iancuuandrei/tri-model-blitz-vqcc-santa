# SPDX-License-Identifier: Apache-2.0
from receipt92 import *
from leader94 import BASE,source
from orientation import planted_shift
def main():
    checkenv()
    x=Raw();x.dual()
    inp=load()
    src=HERE.parent/'chem_astra_v7apex_rtx5050_allgreen/runs/D'
    out={}
    for tag in ('continuous/gap_corrected','probe/refined'):
        path=src/tag;z=states.read(path);w,u=z['w'],z['u']
        y=tensor(u,w,z['tie'])
        o=z['o'] if 'o' in z else x.offsets(y,w)[0]
        on=np.linalg.eigh(x.base-unpack(o.ravel()@y))[1].T
        v=dm.evaluate_dfthc_vectors(np.vstack([on,u]),w,o,x.S,x.beta,inp[0],energy_upper=ref.UPPER_ENERGY)
        out[tag]=dict(sha256=digest(path/'state.json'),official=v,evaluator='dfthc_math.evaluate_dfthc_vectors',process=cpu_info())
        print(tag,v,flush=True)
    a=source()
    assert digest(BASE)=='6d6a8f7ce09726c8ab0db448e6bd6e1982527512053750f97d82db89ec347422'
    out['reference']=table(BASE,inp);assert out['reference']['passes']
    print('control',out['reference']['official'],flush=True)
    savejson(HERE/'cold.json',out)
if __name__=='__main__':main()

