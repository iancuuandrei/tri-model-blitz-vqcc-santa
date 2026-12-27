from pathlib import Path
src=Path('vendor/invsqrt_fc_narrow.py')
s=src.read_text()
old='''    if moves is None:
        raise ValueError("narrow undo: no schedule for L=%d at C=%d" % (L, C))'''
new='''    if moves is None and C>=2:
        # Short-divisor extension for dependent affine inputs. A sweep with
        # two storage locations settles every preceding sweep one bit higher.
        # Its last two locations can be cleared or measured, so termination
        # follows from the decreasing last-repayment position.
        last=L
        pending={}
        while last:
            old=pending
            pending={}
            for i in range(1,last+1):
                place(F+i,last==L)
                if i+1 in old:repay(F+i+1,old.pop(i+1))
                if i==last:
                    if last==L:top()
                    remove(F+i)
                if i>1:
                    if i==2:remove(F+1)
                    else:pending[i-1]=ghost(F+i-1)
            assert not old
            last=max(pending,default=1)-1
        assert not fresh
        return 0
    if moves is None:
        raise ValueError("narrow undo: no schedule for L=%d at C=%d" % (L, C))'''
assert old in s
src.write_text(s.replace(old,new),newline='\n')
