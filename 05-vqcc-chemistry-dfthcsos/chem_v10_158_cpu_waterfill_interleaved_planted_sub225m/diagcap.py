import guard143 as g
import ctypes as ct
def read():
    low,high,flags=ct.c_size_t(),ct.c_size_t(),ct.c_ulong()
    assert g._K32.GetProcessWorkingSetSizeEx(g._HPROC,ct.byref(low),ct.byref(high),ct.byref(flags))
    print('caps',low.value,high.value,flags.value,g.peak_rss_bytes())
read()
from schedule import *
read()
from chem150 import basis
read()
from raw156 import F
read()
sys.path.insert(1,str(next(w.parent.glob("chem_v10_146_*"))))
import coupled as co
read()
from joint_tree_1body import solve_one
read()
from t_hyperplane import detect_invariant_controls
read()
from engine47_v10 import contract_general
read()
print([(n,v.__file__) for n,v in sys.modules.items() if hasattr(v,'__file__') and n.startswith(('guard','engine47','t_hyper','coupled','common','native','raw_check'))])
