from diagnose63 import *
import diagnose63 as d
import sys,types
from chart63 import places,schedule
sys.modules['kickmix']=types.SimpleNamespace(GF2Field=lambda w:types.SimpleNamespace(mul=M.mul,invert=M.inv,pow=lambda x,n:M.EXP[(M.LOG[x]*n)%4095],primitive_element=2))
from extract_factor_order import _options
sets=schedule(_options())
import inspect
for k in range(4):
    d.order=sets if k&1 else order
    exec(inspect.getsource(loc).replace('d=2048+i','d='+str(places())+'[i]' if k&2 else 'd=2048+i'),vars(d))
    print(d.order,places() if k&2 else 'old')
    for r in json.loads((src/'../src/tmp/controls.json').read_text()):
        z=d.trace(r)
        print(r['batch'],z['rt'],z['place'][0],z['bad'],z['zero_head'],len(z.get('Df',[])))
