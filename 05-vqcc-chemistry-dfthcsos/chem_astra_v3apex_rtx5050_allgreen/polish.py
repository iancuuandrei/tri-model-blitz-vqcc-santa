# SPDX-License-Identifier: Apache-2.0
"""Combine the two fixed-gap objective functions before release and pruning."""
import sys
import endgame as eg
from sharp import sharpen
standard=eg.constrained

def combined(eng,parent):
    candidates=standard(eng,parent)
    best=min([parent]+candidates,key=eg.rank)
    m=best["official"]
    if m["lambda_eff"]<46.94489 and m["error_2"]<.0203:
        candidates.extend(sharpen(eng,eg.read_candidate(eng,best)))
    return candidates

if __name__=="__main__":
    name,source=sys.argv[1:]
    assert name in eg.STEMS and source in ("focus","rescue","prefix","lock","basin")
    eg.constrained=combined
    eg.run(name,source,"_"+source)
