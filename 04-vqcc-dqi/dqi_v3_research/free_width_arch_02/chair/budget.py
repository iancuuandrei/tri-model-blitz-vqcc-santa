# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys,json,hashlib,collections
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared import *
def archive():
    path=OLD/'RESEARCH.sha256'
    h='5973e2c117321eb5d4ae937989d2dda7b011bc1b98dfeee2d590e807d167e609'
    assert digest(path)==h
    rows=path.read_text().splitlines();assert len(rows)==91
    for row in rows:
        key,rel=row.split(maxsplit=1);f=(OLD/rel).resolve(strict=True)
        assert f.is_relative_to(OLD) and f.suffix not in ('.kmx','.kmb') and digest(f)==key
    return h
def main():
    v=archive();s=source()
    print('VERIFIED archive',v,sha(s))
    print('PROJECTED',entry_budget(),entry_budget(goal=290))
if __name__=='__main__':main()
