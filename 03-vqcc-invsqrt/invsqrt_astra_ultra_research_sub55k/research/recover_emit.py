# SPDX-License-Identifier: Apache-2.0
from foldkey import *
def patchcarry(path):
    alg=BASE/'research/carry7.py'
    shutil.copyfile(alg,path/'residue.py')
def make(tag='key2',base='key1'):
    z=project(tag,base)
    patchcarry(z)
    basis=json.loads((BASE/f'receipts/{base}_basis.json').read_text())
    basis.update(carry_restore=7,carry_program_sha256=sha(z/'residue.py'))
    write(tag+'_basis',basis)
if __name__=='__main__':make(*sys.argv[1:])
