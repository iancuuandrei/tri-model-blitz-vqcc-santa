# SPDX-License-Identifier: Apache-2.0
"""Emit directly from source while exploring stage budgets. No compiled circuits read."""
import os, sys, json, shutil, subprocess
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parent
DEFAULT_SRC=ROOT/'upstream/isr_source'
if not DEFAULT_SRC.exists():DEFAULT_SRC=ROOT/'reproduction/unpack/isr_source'
ITER = Path(os.environ.get('V155_SOURCE',DEFAULT_SRC))/'repo/experiments/isr/iterations'
UP = ITER/'758_isr_leader_public/public_generator/invsqrt'
OUT = ROOT/'analysis'
OUT.mkdir(exist_ok=True)
SRC = OUT/'src'
def prepare():
    if not (SRC/'READY').exists():
        shutil.copytree(UP/'src_s18_srcM',SRC,dirs_exist_ok=True)
        subprocess.run([sys.executable,'-IB',str(UP/'tools/s5_inv_h1end_genpatch.py'),str(SRC)],check=True)
        p = json.loads((UP/'prog/dq18c.staged.json').read_text())
        p.setdefault('internal',0)
        p['target_name']='q18'
        (SRC/'fcsup/sc8_q18.prog.json').write_text(json.dumps(p))
        (SRC/'READY').write_text('ok')
def generate(cap,caps=None,modify=None):
    prepare()
    for k,v in dict(R41_XT='MAIN', C1ADD=1,C1PRED='ctop',C1UNDO=1,C1MIX=1,C1CCZ=1,C1MIXBEST=1,
                    FCGEN='7,3,0;9,3,1', R41_XC='DIV1',FXACCCAP=30,S5LEND=1,R55_NET=UP/'data/r59b0/router.json').items():
        os.environ[k]=str(v)
    sys.path.insert(0,str(SRC))
    sys.path.append(str(UP/'tools'))
    import invsqrt_fw_fcpolrun as R
    F8,K,w=R.load(str(SRC))
    cfg=R.cfg_for(F8,str(SRC),json.loads((UP/'cfg/cfg_dq18c.json').read_text()))
    cfg['cap']=cap
    cfg['h1c']['cubprog']=str(SRC/'cub_rot2e6e_acc.json')
    cfg['_fc18m9']=str(ITER/'769_isr_764_m9form/package/build/m9form.json')
    import invsqrt_fx_xc as XC
    XC.apply(sys.modules['invsqrt_fc_arith'],cfg)
    orig=K.Circ.tag
    def tag(self,name):
        key="MAIN2" if name=='MAIN' and any(t[1]=='MAIN' for t in self.tags) else name
        if name!='UNDO':
            self.cap = (caps or {}).get(key,cap)
        print('tag',key,'allocated',self.live,'peak',self.peak,'budget',self.cap,'op',len(self.ops),flush=True)
        return orig(self,name)
    K.Circ.tag=tag
    if modify: modify(cfg,K,F8)
    a=json.loads((UP/'data/r59b0/angles.json').read_text())
    K.KMX_CBLOCKS=bool(cfg.get('kmx_cblocks'))
    c,regs=F8.build_full(cfg,list(map(int,a['ang'])),list(map(int,a['feat'])))
    print('stages',c.tags,'peak',c.stage_peaks,'toff',c.toffolis_exp(),'width',c.next,flush=True)
    return c,regs,K

if __name__=='__main__':
    cap=int(sys.argv[1])
    c,regs,K=generate(cap,dict((k,int(v)) for k,v in (s.split('=') for s in sys.argv[2:])))
    p=OUT/('cap'+'_'.join(sys.argv[1:]))
    whole=K.kmx_text(c,regs['X'])
    p.with_suffix('.kmx').write_text(whole,encoding='ascii',newline='\n')
    if cap==39:
        import copy
        parts=[]
        body=copy.copy(c)
        forward=[]
        cursor=0
        for (lo,nm,_),(hi,_,_) in zip(c.tags,c.tags[1:]):
            if hi==lo:continue
            body.ops=c.ops[lo:hi]
            cnt=len(K.kmx_text(body,regs['X']).splitlines())-23
            parts.append([nm,cursor,cursor+cnt])
            cursor+=cnt
            if nm!='END':forward.append((nm,body.ops))
        undo=[]
        for nm,seq in reversed(forward):
            body.ops=K.Circ.mirror_blocks(seq,c.blocks)
            undo+=body.ops
            cnt=len(K.kmx_text(body,regs['X']).splitlines())-23
            parts.append([nm+'_UNDO',cursor,cursor+cnt])
            cursor+=cnt
        assert undo==c.ops[c.tags[-1][0]:]
        assert cursor==len(whole.splitlines())-23
        (OUT/'stages.json').write_text(json.dumps(parts,indent=2))
    p.with_suffix('.json').write_text(json.dumps(dict(tags=c.tags,stage_peaks=c.stage_peaks,counts=c.stage_counts(),operations=Counter(o[0] for o in c.ops)),indent=2))
