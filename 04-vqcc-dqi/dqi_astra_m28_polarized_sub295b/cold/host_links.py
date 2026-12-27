# SPDX-License-Identifier: Apache-2.0
"""Reference the official runtime in place. The upstream source guard verifies both paths and hashes."""
from pathlib import Path
import os,hashlib
def bind(root,host):
    for k,sub,digest in [
        ('kickmix/kickmix.so','official/kickmix.so','c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'),
        ('verifiers/dqi/verify_submission_dqi.py','verifiers/dqi/verify_submission_dqi.py','f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65')]:
        src=host/k
        with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
        dst=root/sub
        dst.parent.mkdir(exist_ok=True,parents=True)
        if dst.is_symlink() and dst.resolve()==src.resolve():dst.unlink()
        if not dst.exists():os.link(src,dst)
        assert not dst.is_symlink() and dst.samefile(src)
if __name__=='__main__':bind(Path('stack/conf_build/dqi_source/src/pro1_controller_bundle/1_task'),Path(os.environ['VQCC_OFFICIAL']))
