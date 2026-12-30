# SPDX-License-Identifier: Apache-2.0
from replay import *
from lambda_floor_polish import tangent_table
out=Path('tangent')
out.mkdir(exist_ok=True)
results={}
for name in ['100','60']:
    data,u,w,o,one=read(Path('polish')/(name+'.npz'))
    z,a=tangent_table(u,w,o,one,steps=60)
    data['H2_I']=w.sum(1)+z
    print(name,a,np.linalg.norm(z-o),flush=True)
    path=out/(name+'.npz')
    np.savez(path,**data)
    data,u,w,o,one=original(path)
    ref=reference()
    info=dm.evaluate_dfthc_angle_words(data['angle_words'],w,o,S,beta,ref,
                        tree_edges=data['tree_edges'],brot=7,energy_upper=upper)
    assert info['E_gap']>3.914898 and info['gap_in_domain']
    assert abs(info['lambda_eff']-a['lambda_eff'])<1e-8 and abs(info['error_1']*1000-a['e1_mHa'])<1e-8
    results[name]=dict(**info,sha256=sha(path),peak=peak())
    print(results[name],flush=True)
    Path('tangent.json').write_text(json.dumps(results,indent=2))
