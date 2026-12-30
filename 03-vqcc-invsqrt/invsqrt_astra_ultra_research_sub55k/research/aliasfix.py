# SPDX-License-Identifier: Apache-2.0
"""Exchange the two incoming majority terms to make the earlier sum fit.
Both are column-zero terms. The final wider sum is exactly invariant."""
from muxemit import *
def fix(tag='key13'):
    a=read('aliascols2');assert [255,0,3,1,-1,[]]in a['shuffles']
    z=BASE/'work'/tag
    f=z/'folded.py';s=f.read_text()
    assert 'ma_w=fold_maj_a()'in s and 'mabz_w=fold_maj_abz()'in s
    assert not (z/'output/stages.json').exists()
    if (z/'build.log').exists():shutil.copyfile(z/'build.log',BASE/'receipts/retired_key13_preoverflow.log')
    start=s.index('    ma_w=fold_maj_a()')
    s=s[:start]+'''    # The low column in row three must receive the combined
    # majority. The other order reaches 256 at P=261119 or 260735
    # before the ninth output column is present.
'''+s[start:].replace('fold_maj_a(','saved_a(').replace('fold_maj_abz(','fold_maj_a(').replace('saved_a(','fold_maj_abz(')
    f.write_text(s,newline='\n')
    meta=read(tag+'_basis');meta.update(safe_early_sum='FIVE rows 3 and 1 exchange the carry-ins')
    write(tag+'_basis',meta)
if __name__=='__main__':fix(*sys.argv[1:])
