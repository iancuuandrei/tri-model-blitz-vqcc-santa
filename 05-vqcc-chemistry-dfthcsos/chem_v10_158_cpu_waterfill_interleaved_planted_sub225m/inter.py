# SPDX-License-Identifier: Apache-2.0
from strike import *
for name in sys.argv[1:]:
    for title in ['B14m20','B14m16','B14m14','B14m12','S2','S3','S5','P7','P9','P11']:
        for sh in ([False] if title.startswith('B14') else [False,True]):
            trial(name,title,sh,inter=True);gc.collect()
