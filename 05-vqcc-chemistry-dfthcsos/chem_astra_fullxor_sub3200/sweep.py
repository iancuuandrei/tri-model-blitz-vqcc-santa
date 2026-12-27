# SPDX-License-Identifier: Apache-2.0
"""Search dense quadratic bases for cleanup, then keep the cheapest certified schedule."""
from window import *
def sweep(folder):
    folder=Path(folder);folder.mkdir(exist_ok=True)
    stats=[]
    for k in GENERIC:
        name=f'angle_k_{k}.plan';best=1000;choice=None
        for trial in range(12):
            protect=[5,4,4,5,4,4,4,4,4,4,4,4][trial]
            seed=235+k+9269*trial
            path=Path('initial38_27')/name
            result,details=build(k,path,folder/'try.plan',Random(seed),protect=protect)
            if result and result<best:
                print(k,trial,result,details,flush=True)
                best=result;choice=dict(k=k,ccx=result,seed=seed,**details)
                (folder/name).write_bytes((folder/'try.plan').read_bytes())
            if trial>1 and result and protect==4:break
        assert choice
        stats.append(choice)
        (folder/'report.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(sum(a['ccx'] for a in stats))
if __name__=='__main__':sweep(sys.argv[1])
