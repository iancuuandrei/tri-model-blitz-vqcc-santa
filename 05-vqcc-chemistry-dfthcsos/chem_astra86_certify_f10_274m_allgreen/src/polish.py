# SPDX-License-Identifier: Apache-2.0
"""Optional bounded schedule probe. Synthesis of the release uses frozen settings."""
from pathlib import Path
import sys,os,time,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import runtime86

def probe(words,report):
    import schedule as s,table,kmb77
    from time import monotonic as now
    start=now()
    records=[]
    orig=s.leader._steer_call
    def bounded(*args,**kw):
        if now()-start>112:raise TimeoutError("probe cutoff")
        return orig(*args,**kw)
    s.leader._steer_call=bounded
    solutions={}
    try:
        # A new high-cache schedule in each family, then a smaller number of
        # retained anchors for the leaders, with no change to the input words.
        for k in (4,9,5,1,6,2,7,3,8,10,11,12,13,14,0,9,1,2,3):
            if now()-start>101:break
            old=s.LEADERS.get(k,s.FOLLOWERS.get(k))
            repeat=k in solutions
            alt=((886 if repeat else 186),13,7 if k==0 else (2 if repeat else 1),19) if k in s.LEADERS else (*old[:2],186)
            baseline=284 if k==0 else 273 if k in s.LEADERS else 262
            row=dict(k=k,settings=alt,baseline=baseline)
            records.append(row)
            try:
                if not repeat:solutions[k]=s.solve(words,k)
                if now()-start>112:raise TimeoutError("probe cutoff")
                raw,st=s.emit(words,k,solutions[k],alt)
                row.update(ccx=st["ccx"],hi=st["hi"],sha256=table.sha256(raw))
                if st["ccx"]<baseline:
                    kmb77.verify_kmb_bidirectional(raw,1473,11,7,5,*table.ends(words,k),False)
                    row["improved"]=True
            except TimeoutError as e:
                row["cutoff"]=str(e)
                break
            except (AssertionError,ValueError) as e:
                row["failed_schedule"]=repr(e)
            print(row,round(now()-start,2),flush=True)
    finally:
        s.leader._steer_call=orig
        data=dict(seconds=now()-start,trials=records,peak=runtime86.peak())
        report.write_text(json.dumps(data,indent=2)+"\n","utf8",newline="\n")
        print("probe",data["seconds"],data["peak"],flush=True)

if __name__=="__main__":
    runtime86.restrict(os.environ["ASTRA_NATIVE"])
    import table
    probe(table.load_table(sys.argv[1])[0]["angle_words"],Path(sys.argv[2]))
