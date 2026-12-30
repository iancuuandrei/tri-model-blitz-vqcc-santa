# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss
limit_rss(884)
from pathlib import Path
import hashlib,json,jsonschema
folder=Path(__file__).resolve().parent
schema=folder.parent/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json'
sha=hashlib.sha256(schema.read_bytes()).hexdigest()
assert sha=='d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6'
obj=json.loads((folder/'discovery.json').read_text(encoding='utf-8'))
spec=json.loads(schema.read_text(encoding='utf-8'))
jsonschema.Draft202012Validator.check_schema(spec)
jsonschema.Draft202012Validator(spec).validate(obj)
assert obj['discovery_id']=='D-CHEM-0041'
print('D-CHEM-0041 passed Draft 2020-12 validation',sha)
