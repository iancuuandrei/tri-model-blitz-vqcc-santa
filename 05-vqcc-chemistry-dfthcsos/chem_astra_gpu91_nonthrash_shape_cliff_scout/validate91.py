# SPDX-License-Identifier: Apache-2.0
"""Run with the system installation containing jsonschema."""
import json,sys,os
from pathlib import Path
from working_set import limit_rss
limit_rss(320)
from jsonschema import Draft202012Validator
here=Path(__file__).resolve().parent
contract=json.loads((here.parent/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json').read_text())
d=json.loads((here/'discovery.json').read_text(encoding='utf-8'))
assert set(d)==set(contract['required'])
assert d['discovery_id']=='D-CHEM-0023'
Draft202012Validator.check_schema(contract)
Draft202012Validator(contract).validate(d)
assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
print('D-CHEM-0023 valid, required keys only, draft 2020-12')
