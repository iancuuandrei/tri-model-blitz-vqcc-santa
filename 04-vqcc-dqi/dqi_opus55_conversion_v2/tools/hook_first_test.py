# SPDX-License-Identifier: Apache-2.0
"""PATCH_HOOK: change the build's designed '--first-tail' option (extractor zero test + swap, plus the matching head
ripple slots; build_seed_repair.py supports 1, 3, .., 19). The grand-fusion member uses 17. FIRST_TAIL env (default 1).
usage: hook_first_test.py MEMBER_DIR"""
import os, sys
from pathlib import Path
member = Path(sys.argv[1])
p = member / 'run.py'
s = p.read_text()
old = '--first-tail 17 '
assert s.count(old) == 1, s
ft = int(os.environ.get('FIRST_TAIL', '1'))
assert ft in (1, 3, 5, 7, 9, 11, 13, 15, 17, 19)
s = s.replace(old, f'--first-tail {ft} ')
p.write_text(s)
print('first-tail set to', ft, 'in', p)
