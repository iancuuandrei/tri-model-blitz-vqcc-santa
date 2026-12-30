# SPDX-License-Identifier: Apache-2.0
"""A replay compares all deterministic fields and never changes the frozen receipts."""
import json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def write(name,obj):
    assert name.isidentifier()
    expected=ROOT/'receipts'/(name+'.json')
    text=json.dumps(obj,indent=2,ensure_ascii=False)+'\n'
    if os.environ.get('DQI_R7_REPLAY')=='1':
        dest=ROOT/'tmp'/'replayed'
        dest.mkdir(exist_ok=True)
        (dest/expected.name).write_text(text,encoding='utf-8')
        before=json.loads(expected.read_text(encoding='utf-8-sig'))
        after=json.loads(text)
        for row in (before,after):
            assert row["VERIFIED"].pop("peak_RSS_bytes")<400_000_000
        assert before==after,("Reproduction differs from archive",expected)
        print("VERIFIED reproducible",name,flush=True)
    else:
        expected.write_text(text,encoding='utf-8')
