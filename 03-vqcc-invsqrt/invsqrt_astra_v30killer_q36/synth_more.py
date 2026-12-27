from synthesis import *
from digit_search import synth,CP
def generate():
    o={}
    s=patterns()
    for name,ns,y,budget in [
        ('y4from5','v6 v5 v4 v3 y5',s['y4'],0),
        ('v5','y3 y4 y5 y6 v4',s['v5'],0),
        ('v5b','y3 y4 y5 y6 v4 v3',s['v5'],0),
        ('y4','v6 v5 v4 v3 v2 y6',s['y4'],1),
        ('y4a','v6 v5 v4 v3 y6',s['y4'],1),
        ('y5','v6 v5 v4 v3 v2 y6',s['y5'],2),
        ('v4','y3 y4 y5 y6 y7 v3',s['v4'],1),
        ('y6','v6 v5 v4 v3 v2 v1 y7',s['y6'],2)]:
        ws=ns.split()
        x=[s[o] for o in ws];a=compact(x,y)
        if a is None:
            print(name,'conflict',flush=True);continue
        print(name,'domain',a[2].bit_count(),flush=True)
        for k,r in ([(2,1),(3,1),(3,2)] if len(x)==5 else [(3,2),(4,2)]):
            p=synth(x,y,k,limit=17000,internal=r)
            if p is None:continue
            sch=CP.schedule_acc(p,len(ws),budget)
            print(name,k,r,sch,p,flush=True)
            o[name]=dict(inputs=ws,**p)
            if sch:break
        else:
            print(name,'need tree or borrow',flush=True)
        (ROOT/'tmp'/'more.json').write_text(json.dumps(o))
    return o
if __name__=='__main__':generate()

