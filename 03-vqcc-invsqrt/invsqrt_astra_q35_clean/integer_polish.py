# SPDX-License-Identifier: Apache-2.0
"""Close the last integer unit against the rational free-bias dual upper bound."""
from angle_certificate import *
from rotation_lp import charge
from scipy.optimize import milp,LinearConstraint,Bounds
def main():
    a,e,t,u,_=matrix()
    data=json.loads((ROOT/'analysis/orientation_best.json').read_text())
    check(data['base']==sha(SOURCE) and all(data['flip']) and data['direct_T_sign_flip'],'unexpected orientation')
    w=np.array(data['units'],np.int64)
    target=json.loads((ROOT/'analysis/bias_certificate.json').read_text())['full']['upper_floor']
    A=1-a
    residual=e+((1<<61)-sum(u))+np.einsum('ij,i->j',A,w+np.array(u,np.int64),dtype=np.int64)
    slack=t-np.abs(residual)
    check(int(slack.min())==data['margin'],'unexpected rounded fit')
    for radius in (1,2,4,8,16,64,256):
        active=np.flatnonzero(slack<target+len(a)*radius)
        m=A[:,active].T.astype(np.float64)
        low=-t[active]+target-residual[active]
        high=t[active]-target-residual[active]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            r=milp(c=np.zeros(len(a)),integrality=np.ones(len(a)),bounds=Bounds(-radius,radius),
                constraints=LinearConstraint(m,low,high),options=dict(threads=1,parallel=False,time_limit=4.0))
        print(radius,len(active),r.message,flush=True)
        if r.x is None:continue
        dw=np.rint(r.x).astype(np.int64)
        newres=residual+np.einsum('ij,i->j',A,dw,dtype=np.int64)
        margin=int((t-np.abs(newres)).min())
        check(margin==target and np.all(np.abs(newres)<=t),'failed integer validation')
        data.update(units=(w+dw).tolist(),margin=target,synthesis=charge(len(a),target),
                    integer_adjustment=dw.tolist(),radius=radius,active=len(active),verified_rows=len(e),
                    global_offset=int((1<<61)+sum((w+dw).tolist())))
        (ROOT/'analysis/polished.json').write_text(json.dumps(data,indent=2)+'\n')
        print('closed gap',margin,'charge',data['synthesis'],flush=True)
        return
if __name__=='__main__':main()
