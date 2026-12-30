"""Check the assembler outside the inverse NORM suffix up to classical bit renumbering."""
from env_local import *
root=use_src(sys.argv[1])
from core import Tape,K,norm_root
from ledger import expanded
import re
def compare():
    c=Tape(36)
    c.tag('NORM')
    F=norm_root.st_norm(c,list(range(22)))
    reverse=c.rev(c.ops)
    cut=expanded(c,reverse)
    rows=(root/'output/parent.kmx').read_text().splitlines()
    head=rows[:-cut]
    offset=c.nbits-9
    def rename(m):
        n=int(m[1])
        if n==0:return 'b0'
        assert n>=c.nbits, n
        return 'b'+str(n-offset)
    canonical='\n'.join(re.sub(r'\bb(\d+)\b',rename,s)for s in head)+'\n'
    doc=dict(non_inverse_prefix_lines=len(head),inverse_norm_lines=cut,
            prefix_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
            extra_norm_bit_ids=offset,wire_pool=c.free,F=F,fold_bit=c.fold_e_phase,
            physical_input_operations=len(c.ops),
            forward_abstract_sha256=hashlib.sha256(repr(c.ops).encode()).hexdigest(),
            inverse_products=c.toffolis_exp(reverse))
    print(doc)
    if sys.argv[1]!='clean':
        parent=json.load(open('clean.tape.json'))
        for k in ('non_inverse_prefix_lines','prefix_sha256','wire_pool','F','fold_bit','physical_input_operations','forward_abstract_sha256'):
            assert doc[k]==parent[k],k
        doc['same_prefix_as_cube3']=True
    save(sys.argv[1]+'.tape.json',doc)
if __name__=='__main__':compare()
