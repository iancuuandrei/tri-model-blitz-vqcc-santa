# SPDX-License-Identifier: Apache-2.0
"""Record the two measured workflows and independent numerical experiments."""
from pathlib import Path
import json
from audit12 import inspect
root=Path(__file__).resolve().parents[1]
work=root/'work'
# Each entry is (Python module, full argument string, log stem).
baseline=[
    ['grid12','baseline','baseline'],
    ['coset12','d13c32joint:cx13b:1112222:4:16','cx13b'],
    ['refine12','cx13b:rx13b','rx13b'],
    ['polish12','fit rx13b polishB13','polishB13']]
extra=[['joint12','polishB13:blend13:16','blend13']]
controls=[
    ['grid12','gate c12','gate'],
    ['copyfit','g12_127_36c36joint 37 38 39','copies12'],
    ['polish12','match g12_127_36c36jointc38 pack12','polish12'],
    ['sensitivity12','g12_127_36c36joint','sensitivity12'],
    ['coset12','g12_127_36c36jointc38:cx12a:1122222 g12_127_36c36jointc38:cx12b:1111222 g12_127_36c36jointc38:cx12c:1111122','cx12'],
    *baseline,*extra,
    ['coset12','d13c32joint:cx13a:1122222:4:16 d13c32joint:cx13c:1111222:4:16 d13c32joint:cx13d:1222222:3:16','cx13'],
    ['refine12','cx13a:rx13a cx13c:rx13c cx12b:rx12b','refine13'],
    ['polish12','fit cx13c pack13','polish13'],
    ['sensitivity12','d13c32joint','sensitivity13'],
    ['grid12','wf13 long12 wf15 wf12','additional'],
    ['copyfit','t12c36joint 36 37 35','t12copies'],
    ['packing12','t12c36joint:let12a:2,4,6,8,10,12,14:5:14 t12c36joint:let12b:4,6,8,10,12,14:5:14 t12c36joint:let12c:6,8,10,12,14:5:14','let12'],
    ['copyfit','let12a 36','let12copy'],
    ['polish12','tight let12b tight12','tight12']]
def build(primary,training,experiments):
    models={'best':primary,'strict':'polishB13'}
    runs={}
    for name in ('best','strict'):
        r=inspect(work,name,False)
        runs[name]=dict(model=models[name],**{k:r[k] for k in ('mode','params','members','zip','compile','proof')})
    recipe={'training':training,'experiments':experiments,'runs':runs}
    (root/'release12.json').write_text(json.dumps(recipe,indent=2))
if __name__=='__main__':build('blend13',baseline+extra,controls)
