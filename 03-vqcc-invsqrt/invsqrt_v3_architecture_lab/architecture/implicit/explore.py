from screen_new import *
def try_case(kw):
    w,stats,out=generate(**kw)
    target,tol=refs()
    z=((w.astype(np.uint64)<<28)-target).view(np.int64)
    # This subset can establish a failing LP. It never certifies a pass.
    ix=np.flatnonzero(np.abs(z)>tol*0.78)
    ix=np.unique(np.r_[ix,np.arange(3000)])
    sol=ft.fit(w[ix],z[ix],tol[ix])
    passed=sol['min_slack']>0
    if passed:sol=fit(w)
    data=dict(kw=kw,overflow=int(stats[0]),invalid=int(stats[1]),full_fit=bool(passed),sol=sol)
    print(kw,int(stats[0]),sol['plain_failed'],sol['min_slack'],sol['charge'],flush=True)
    return data

if __name__=='__main__':
    tests=[(4,2,4),(5,2,4),(5,3,4),(5,3,3),(6,2,4),(6,3,4),(6,4,4),(6,3,0),(6,4,0),(7,3,1)]
    results=[]
    for b,q,fn in tests:
        results.append(try_case(dict(l=12,bits=b,qbits=q,fn=fn)))
        (ROOT/'explore.json').write_text(json.dumps(results,indent=2)+'\n')
