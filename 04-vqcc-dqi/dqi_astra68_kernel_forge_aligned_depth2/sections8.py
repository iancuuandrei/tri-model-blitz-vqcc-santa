"""Verify the reduction to H x GF16 on every possible first control."""
import safety,json
from pathlib import Path
from lift7 import mul,span
def check():
    # Every binary functional is the top bit of a unique scaled product.
    cm={sum((mul(a,1<<i)>>3)<<i for i in range(4)):a for a in range(16)}
    assert len(cm)==16
    for lm in range(1,256):
        a,b=cm[lm&15],cm[lm>>4]
        c,d=(0,1) if a else (1,0)
        det=mul(a,d)^mul(b,c);assert det
        images=set()
        for word in range(256):
            x,y=word&15,word>>4
            u,v=mul(a,x)^mul(b,y),mul(c,x)^mul(d,y)
            assert u>>3==((word&lm).bit_count()&1)
            assert mul(u,v)==mul(det,mul(x,y))^mul(mul(a,c),mul(x,x))^mul(mul(b,d),mul(y,y))
            if u<8:images.add((u,v))
        assert len(images)==128
    doc=dict(nonzero_controls=255,points_per_control=256,identity_checks=65280,errors=0)
    print(doc)
    Path('sections8.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':check()
