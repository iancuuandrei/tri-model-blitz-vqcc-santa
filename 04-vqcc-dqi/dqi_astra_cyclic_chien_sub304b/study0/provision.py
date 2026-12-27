# SPDX-License-Identifier: Apache-2.0
"""Materialize the pinned source tree and stage the two external dependencies for its integrity checks."""
import sys,os,zipfile,hashlib,shutil
from pathlib import Path
here=Path(__file__).resolve().parent
def sha(f):
 with f.open('rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
def main(official):
 src=here/'vendor/dqi_source.zip'
 assert sha(src)=='49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'
 target=here/'stack/conf_build'
 with zipfile.ZipFile(src) as z:
  for f in z.namelist():
   p=Path(f)
   assert not p.is_absolute() and '..' not in p.parts and p.suffix.lower() not in ('.kmx','.kmb','.so','.exe','.dll','.npz')
  z.extractall(target)
 bundle=target/'dqi_source/src/pro1_controller_bundle/1_task'
 for a,t,digest in [
 ('kickmix/kickmix.so','official/kickmix.so','c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'),
 ('verifiers/dqi/verify_submission_dqi.py','verifiers/dqi/verify_submission_dqi.py','f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65')]:
  assert sha(official/a)==digest,(official/a)
  (bundle/t).parent.mkdir(exist_ok=True,parents=True)
  shutil.copyfile(official/a,bundle/t)
 for d in ['tmp','receipts','jet','stack/local']:(here/d).mkdir(exist_ok=True)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
