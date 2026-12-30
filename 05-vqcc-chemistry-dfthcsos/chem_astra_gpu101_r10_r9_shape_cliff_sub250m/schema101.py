# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss
limit_rss(1038)
import hashlib,json,jsonschema
from pathlib import Path
D=Path(__file__).parent
src=D.parent/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json'
h=hashlib.sha256(src.read_bytes()).hexdigest()
assert h=='d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6'
schema=json.loads(src.read_text())
jsonschema.Draft202012Validator.check_schema(schema)
obj=json.loads((D/'discovery.json').read_text(encoding='utf-8'))
jsonschema.Draft202012Validator(schema).validate(obj)
assert obj['discovery_id']=='D-CHEM-0036'
print('D-CHEM-0036 passed Draft 2020-12 validation',h)
