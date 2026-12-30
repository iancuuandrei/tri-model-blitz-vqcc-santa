# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss
limit_rss(1038)
import json,jsonschema
from pathlib import Path
D=Path(__file__).parent
schema=json.loads((D.parent/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json').read_text())
jsonschema.Draft202012Validator.check_schema(schema)
obj=json.loads((D/'discovery.json').read_text())
jsonschema.Draft202012Validator(schema).validate(obj)
assert obj['discovery_id']=='D-CHEM-0034'
print('D-CHEM-0034 validated against the Draft 2020-12 archive schema')

