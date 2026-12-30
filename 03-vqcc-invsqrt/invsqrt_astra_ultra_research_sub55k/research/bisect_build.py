# SPDX-License-Identifier: Apache-2.0
from common import *
def main(tag):
    sys.path.insert(0,str(BASE/'work'/tag));import core
    from build import make
    from angles import fit
    c,r=make(fit());print(r['endpoint'],r['estimate'],c.tags,flush=True)
    s=core.K.Sim(355,36);x=np.arange(1,356);s.set_word(range(22),x);start=s.q.copy()
    for i,op in enumerate(c.ops):
        try:s.run([op])
        except Exception as e:
            print(e,'at',i,'witnesses',x[s.q[op[3]]][:20].tolist())
            print('previous',[(j,t)for j,t in enumerate(c.ops[:i])if op[3]in t[1:]][-9:])
            print('section',c.ops[i-6:i+4])
            return
    print('wrong',x[np.any(s.q!=start,axis=0)][:50].tolist(),x[s.sign][:32].tolist())
if __name__=='__main__':main(sys.argv[1])
