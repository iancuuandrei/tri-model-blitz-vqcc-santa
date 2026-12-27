# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
p=Path('vendor/invsqrt_fc_kit.py');t=p.read_text()
a=t.index('    for o in circ.ops:',t.index('def kmx_text'))
t=t[:a]+t[a:].replace('    for o in circ.ops:',"""    for pos,o in enumerate(circ.ops):
        if pos in getattr(circ,'boundary',{}):
            circ.lines_by_stage[len(lines)] = circ.boundary[pos]""",1)
p.write_text(t,newline='\n')
p=Path('build.py');t=p.read_text()
t=t.replace('    c.ops.extend(undo)','    c.ops.append(("CUT",))\n    c.ops.extend(undo)\n    import polish\n    polish.label(c)')
a=t.index('def simplify');b=t.index('def sha',a);t=t[:a]+t[b:]
a=t.index('    lines = kmx.splitlines()');b=t.index('    p = out / "invsqrt.kmx"',a)
t=t[:a]+'''    from polish import optimize
    lines=optimize(c,kmx,data)
'''+t[b:]
p.write_text(t,newline='\n')
p=Path('proof.py');t=p.read_text()
a=t.index('    for a in range(1,N+1,262144):');t=t[:a]+'''    fit=json.loads((ROOT/'analysis/fit.json').read_text())
    from numeric import reference
    from oracle import words
    from router import observable
    mval=(1<<63)-1
    ratio=0
    badx=None
    for a in range(1,N+1,131072):
'''+t[t.index('        x=np.arange(a,min(a+262144',a):].replace('a+262144','a+131072')
a=t.index('    result=dict(')
t=t[:a]+'''        def unpack(word):
            return np.unpackbits(np.frombuffer(word.to_bytes((len(x)+7)//8,'little'),np.uint8),bitorder='little',count=len(x))
        phase=unpack(sign).astype(np.uint64)<<63
        k,q,p,u,y,r=words(x,'root')
        assert np.all((u^p)>=0) and np.all(((u^(p>>7))&1)==0)
        obs=observable(y,k)
        seen=[]
        for angle,mask in rot:
            active=unpack(mask)
            phase+=np.uint64(angle)*active.astype(np.uint64)
            if angle%(1<<61):
                signed=angle if angle<1<<63 else angle-(1<<64)
                j=fit['angles'].index(abs(signed))
                assert (signed<0)==fit['mask'][j]
                assert np.all(active==(((obs>>j)&1)^int(fit['mask'][j])))
                seen.append(j)
        assert sorted(seen)==list(range(33))
        expected=(obs.astype(np.uint64)<<28)+np.uint64(fit['bias']%(1<<64))
        for j,d in enumerate(fit['delta']):expected+=(((obs>>j)&1)*d).astype(np.uint64)
        assert np.array_equal(expected,phase)
        tar,tol=reference(x)
        err=np.abs((phase-tar).view(np.int64))
        slack=tol-err
        assert np.all(slack>0)
        if int(slack.min())<mval:
            mval=int(slack.min()); badx=a+int(slack.argmin())
        ratio=max(ratio,float(np.max(err/tol)))
    assert mval==fit['margin']
    record=json.loads((path.parent/'build.json').read_text())
    assert record['estimate']==float(charge)
    assert record['kmx_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert record['kmb_sha256']==hashlib.sha256((path.parent/'invsqrt.kmb').read_bytes()).hexdigest()
    from binary import encode
    assert encode(path.read_text())==(path.parent/'invsqrt.kmb').read_bytes()
'''+t[a:]
t=t.replace('independent_repair_groups=len(groups)','rotation_masks=len(seen),min_slack=mval,worst_slack_x=badx,max_error_fraction=ratio,rotation_mismatches=0,independent_repair_groups=len(groups)')
p.write_text(t,newline='\n')

