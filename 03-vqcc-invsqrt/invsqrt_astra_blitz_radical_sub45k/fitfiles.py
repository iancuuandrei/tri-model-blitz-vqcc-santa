# SPDX-License-Identifier: Apache-2.0
import exact, sys, json, numpy as np
from pathlib import Path
if __name__=='__main__':
    ref=exact.reference()
    for name in sys.argv[1:]:
        w=np.fromfile(name+'.raw','u8')
        v=exact.fit(*exact.word36(w),ref=ref)
        print(name,v['margin'],v['failed'],v['charge'],v['worst_ratio'],flush=True)
        Path(name+'_fit.json').write_text(json.dumps(v,indent=2))
