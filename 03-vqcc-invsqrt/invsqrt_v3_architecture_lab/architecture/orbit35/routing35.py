# SPDX-License-Identifier: Apache-2.0
"""Re-synthesize the scale logic for the new curve's changed quotient and residue."""
from env35 import *
import compose,tailored,guards35,limb,chain,sum35,assemble
sys.path.insert(0,str(ROOT.parent/'o35_end'))
import o35_end as End
def model():
    cfg=read(ROOT/'calibration.json')
    End.short_end.data=compose.sample
    path=ROOT/'scale_masks.json'
    if not path.exists():
        import synth_q2_isd,exact_filter
        synth_q2_isd.find_low_error_affine=exact_filter.select
        masks=End._get_masks(cfg)
        save(path,[[int(i)for i in g]for g in masks])
    masks=read(path)
    assert End._verify_masks(cfg,*masks)
    End.M6_J0_Q1,End.M6_J0_Q2_STUMP,End.M6_J0_P8=masks
    return cfg
def build(name='routing'):
    cfg=model()
    limb.extract_bit=guards35.extract
    sum35.run_rows=chain.run_rows
    f=assemble.alt_front(tailored.front_both)
    b=assemble.alt_back(lambda:End.make(cfg,high_t=False)[0])
    mid=sum35.run()
    return assemble.build(name,mid,f,b,phase=cfg['phase_fit']['phase'])
if __name__=='__main__':build()
