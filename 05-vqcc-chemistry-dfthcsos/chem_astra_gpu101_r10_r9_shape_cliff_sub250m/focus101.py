# SPDX-License-Identifier: Apache-2.0
"""Astra 101. Focus #98's two search seeds on fixed verified words. Never replace a cheaper verified trace."""
from batch101 import *
def focus(name,profile,threshold):
    checkenv()
    p=HERE/'arms'/name
    prev=json.loads((p/'proof.json').read_text())
    source=p/'result.npz'
    q=np.load(source)['angle_words'];pure(q)
    assert prev['source_sha256']==digest(source) and prev['word_sha256']==hashlib.sha256(q.tobytes()).hexdigest()
    first=p/(profile+'_before.json')
    if not first.exists():savejson(first,prev)
    details=[]
    for row in sorted(prev['rows'],key=lambda x:x['ccx'],reverse=True):
        if row['method']!='leader38' or row['ccx']<=threshold:continue
        k=row['k'];start=time.monotonic()
        try:
            better=compile_packet(p,q,k,None,profile)
            rec=dict(k=k,before=row['ccx'],attempt=better['ccx'],after=min(row['ccx'],better['ccx']))
        except (ValueError,TypeError,StopIteration,AssertionError,IndexError) as exc:
            rec=dict(k=k,failure=str(exc),after=row['ccx'])
        rec.update(elapsed=time.monotonic()-start)
        print(profile,rec,flush=True)
        details.append(rec)
        savejson(p/(profile+'_attempts.json'),details)
    run(name,'gather')
if __name__=='__main__':focus(sys.argv[1],sys.argv[2],int(sys.argv[3]))
