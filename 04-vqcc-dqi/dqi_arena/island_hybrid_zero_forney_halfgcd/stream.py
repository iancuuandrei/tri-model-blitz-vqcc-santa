# SPDX-License-Identifier: Apache-2.0
"""Optional DrvFS acceleration. Stream the same bytes to the Windows writer."""
from contextlib import redirect_stdout

from pathlib import Path
import sys
import build



if __name__ == '__main__':
    with redirect_stdout(sys.stderr):
        c = build.generate(sink=sys.__stdout__.buffer)
    from dqi.verify_submission_dqi import ProblemSpecDQI, verify
    import json
    result = verify(c,ProblemSpecDQI.benchmark_instance(num_shots=2048),max_workers=4)
    Path(build.STEM+'.smoke.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,file=sys.stderr,flush=True)

