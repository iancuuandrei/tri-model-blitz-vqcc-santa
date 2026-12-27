"""final.py : write both submission files from the pools and check each one with the official verifier and with the Python referee"""
import json,subprocess,sys,os
sys.path.insert(0,'tools'); from elf import *
P=load_puzzles(PUZ); F=load_progs(FRONT,P); C=load_progs(CLEAN,P); out={}
rd=lambda t: json.load(open(f'data/best{t}.json')) if os.path.exists(f'data/best{t}.json') else {}
A,B,Cc=rd('A'),rd('B'),rd('C')
best={k:(A[k]['prog'] if k in A and A[k]['n']<=len(F[k]) else F[k]) for k in P}
scr={k:min((x for x in (B.get(k,{}).get('prog'),Cc.get(k,{}).get('prog'),C[k]) if x),key=len) for k in P}
for name,pr,base in (('submission_best_frontier.csv',best,F),('submission_from_scratch.csv',scr,C)):
    write_sub(name,pr,P); back=read_sub(name); tot=err=0
    for k,p in P.items():
        try: tot+=replay(p,json.loads(back[k]))[0]
        except (ValueError,KeyError) as e: err+=1; print('ERROR',name,k,e)
    r=subprocess.run([VERIFIER,'verify','--input',PUZ,'--submission',os.path.abspath(name)],capture_output=True,text=True)
    out[name]={'python_total':tot,'python_errors':err,'rows':len(back),'official_exit':r.returncode,'official_output':(r.stdout+r.stderr).strip()[-600:],'puzzles_shorter_than_base':sum(len(pr[k])<len(base[k]) for k in P),'base_total':sum(len(v) for v in base.values()),'sha256':sha(name)}
    print(name,json.dumps(out[name],indent=1))
out['session_own_pool_B']={'puzzles':len(B),'total':sum(b['n'] for b in B.values())}
print('session-own pool',out['session_own_pool_B']); json.dump(out,open('data/final_check.json','w'),indent=1)
