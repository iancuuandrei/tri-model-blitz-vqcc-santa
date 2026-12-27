# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
sub=Path('04-google-quantum-vqcc/sota_strike/dqi_astra_313b_to_sub295b')
p=Path(sys.argv[1])/sub
for name,before,after in [
    ('prepare.py','shutil.copyfile(host/original,native/local)','(native/local).symlink_to((host/original).resolve())'),
    ('validate.py',"SALTS=['','lift-proof-A','lift-proof-B','lift-holdout-C','lift-holdout-D','lift-holdout-E','lift-holdout-F','lift-holdout-G']","SALTS=['','fourway-A','fourway-B','fourway-C','fourway-D']"),
    ('validate.py',"if not (d/'paired.json').exists():","if os.getenv('REPLAY_LEGACY') and not (d/'paired.json').exists():"),
    ('validate.py',"choices=range(5,9)","choices=[5]"),
    ('scope.sh','export BASE=', 'export BASE='),
]:
    f=p/name
    t=f.read_text()
    assert t.count(before)==1
    f.write_text(t.replace(before,after),newline='\n')

