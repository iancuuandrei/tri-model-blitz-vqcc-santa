# SPDX-License-Identifier: Apache-2.0
from stream import *
def main():
    z=dict(np.load('green.npz'))
    w,G=stages(z,7087)
    out=Path('best');out.mkdir(exist_ok=True)
    stats=[]
    z.update(dict(np.load('green.weights.npz')),angle_words=w)
    np.savez(out/'submission.npz',**z)
    for k,d in enumerate(deltas(w)):
        row,b=solve_one(d,G,k,11)
        print(row,flush=True)
        stats.append(row)
        (out/f'angle_k_{k}.kmb').write_bytes(b)
    print(sum(x['cost']for x in stats),flush=True)
    Path('generation.json').write_text(json.dumps(dict(gauge_seed=7087,loaders=stats),indent=2))
if __name__=='__main__':main()
