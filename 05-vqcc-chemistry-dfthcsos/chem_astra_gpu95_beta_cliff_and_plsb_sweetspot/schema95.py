# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss
limit_rss(1040)
from pathlib import Path
import json,jsonschema
D=Path(__file__).parent
schema=json.loads((D.parent/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json').read_text())
jsonschema.Draft202012Validator.check_schema(schema)
obj=json.loads((D/'discovery.json').read_text())
jsonschema.Draft202012Validator(schema).validate(obj)
assert obj['discovery_id']=='D-CHEM-0031'
print('D-CHEM-0031 passes the Draft 2020-12 discovery schema')
