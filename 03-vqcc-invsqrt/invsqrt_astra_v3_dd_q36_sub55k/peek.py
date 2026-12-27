from pathlib import Path
import sys
for p in sys.argv[1:]:
    name,_,lines=p.partition(':')
    data=Path(name).read_text(encoding="utf-8").splitlines()
    if lines:
        lo,_,hi=lines.partition('-')
        data=data[int(lo):int(hi) if hi else None]
    print('\n'.join(data))
