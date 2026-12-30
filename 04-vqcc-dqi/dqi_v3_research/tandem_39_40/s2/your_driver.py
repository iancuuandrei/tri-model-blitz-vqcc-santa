# SPDX-License-Identifier: Apache-2.0
"""From tandem_39_40 use python -I -B guard.py s2/your_driver.py <mode>."""
import json,sys
from field import HERE,read_anchor,load
rows,anchor=read_anchor()
mode=sys.argv[1]
def write(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
if mode in ("sample","weighted","historical"):
    from replay import replay
    lo,hi={"sample":(0,128),"weighted":(0,102400),"historical":(102400,102414)}[mode]
    result=replay(rows,lo,hi)
    print(mode,result["counts"],result["negative_control"])
    if mode!="sample":
        write(mode+".json",{"VERIFIED":result})
elif mode=="certificate":
    from obstruction import certificate
    from bits import kernels
    result=dict(anchor=anchor,proof=certificate(rows),bit=kernels(rows))
    print(result["proof"]["aggregate"],result["bit"]["summary"])
    write("certificate.json",{"VERIFIED":result})
elif mode=="summary":
    from results import combine
    write("receipt.json",combine(rows,anchor))
else:
    raise ValueError(mode)
