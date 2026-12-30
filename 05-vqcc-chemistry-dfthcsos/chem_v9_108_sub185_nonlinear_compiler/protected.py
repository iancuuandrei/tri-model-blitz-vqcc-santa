# SPDX-License-Identifier: Apache-2.0
"""Isolated alternatives that hard-lock the 76 one-body angle transitions."""
from family import *
if __name__=='__main__':
    log='protected.jsonl'
    done={json.loads(x)['name'] for x in Path(log).read_text().splitlines()} if Path(log).exists() else set()
    for A in [1501,1588]:
        for k,K in [(10,65),(1,79)]:
            name=f'protected_{A}_B{k}_K{K}'
            if name in done:continue
            e,m,d=leader(A,k,[1,2,3,7,4,5,6,8,10,12],K)
            p,n=source(A,k);actual=p^d
            assert np.array_equal(n[:76],actual[:76])
            m.update(unchanged_original_rows=int((~(actual[:1473]^n[:1473]).any(axis=1)).sum()),
                unchanged_original_words=int(np.sum(n[:1473]==actual[:1473])))
            np.savez('circuits/'+name+'.npz',prev=p,nxt=actual)
            def locked(_):return e,m
            run(name,locked,p,actual,'N1final with all 76 one-body transitions hard-locked',log)

