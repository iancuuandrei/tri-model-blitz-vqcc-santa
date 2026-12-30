# SPDX-License-Identifier: Apache-2.0
"""All-row nearest-word transfer ablation. E2 only. Not a one-body fit or pass."""
from pathlib import Path
import os,json,sys
if __name__=="__main__": __import__("cpu_slot90").acquire()
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
from headroom90 import wait
wait(650,1200)
from readback import np,load,dm,ref,digest,peak_rss,PINS,HERE
from orientation import protected_tree,plant,pure,frame
from sensitivity90 import angles
import states
def run(name,label):
    root=HERE/'runs'/name
    c=root/'continuous'
    parent=json.loads((c/'report.json').read_text())
    folder=c/parent['state']
    assert digest(folder/'state.json')==parent['sha256']
    z=states.read(folder)
    if label=='refined':e=states.read(root/'probeR/refined')['edges']
    elif label=='protected':e=protected_tree()
    elif label.startswith('align'):e=states.read(root/label/'output')['edges']
    elif label.startswith('cure'):
        folder=root/label/'prelock'
        z=states.read(folder)
        e=z['edges']
    else: raise ValueError(label)
    th=z['theta'] if 'theta' in z else angles(z['u'],e)
    q=np.zeros((76+len(th),75),np.uint8)
    q[76:]=(np.rint(th*64/np.pi).astype(np.int64)%128).astype('u1')
    q=frame(q,e,0)[0]
    post,_=plant(q,e)
    w=z['w']
    raw,fixed=load()
    s=dm.symmetric_from_lower(fixed['Hsym_lower'],76).astype('f8')
    beta=float(fixed['H1_I'].item())-np.trace(s)/2
    # The one-body frame and offsets have no contribution to error_2.
    val=dm.evaluate_dfthc_angle_words(post,w,np.zeros((w.shape[0],w.shape[2])),s,beta,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    assert 'torch' not in sys.modules and np.isfinite(val['error_2'])
    rec=dict(kind='nearest_word_diagnostic_only',shape=list(w.shape),label=label,e2_mHa=1000*val['error_2'],input_sha256=PINS,
        source=folder.relative_to(HERE).as_posix(),sha256=digest(folder/'state.json'),mixed_at_M16=pure(post),brot=7,
        checker='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words',process=dict(pid=os.getpid(),CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],torch_imported=False,peak_host_bytes=peak_rss(),script_sha256=digest(__file__)))
    (HERE/'results'/f'nearest_{name}_{label}.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(name,label,rec['e2_mHa'])
if __name__=='__main__':run(*sys.argv[1:])

