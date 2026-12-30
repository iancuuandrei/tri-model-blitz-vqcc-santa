# SPDX-License-Identifier: Apache-2.0
"""Modified for #94. Validate the read-only Council 2 contract with the native system Python."""
from pathlib import Path
import hashlib,json,sys
from working_set import limit_rss,peak_rss
limit_rss(1040)
import jsonschema
W=Path(__file__).parent.resolve()
contract=W.parent/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json'
f=W/'discovery.json'
schema=json.loads(contract.read_text(encoding='utf-8-sig'))
d=json.loads(f.read_text(encoding='utf-8-sig'))
jsonschema.Draft202012Validator.check_schema(schema)
jsonschema.Draft202012Validator(schema).validate(d)
assert d['discovery_id']=='D-CHEM-0030'
out=dict(schema=str(contract),sha256_schema=hashlib.sha256(contract.read_bytes()).hexdigest(),
         sha256_discovery=hashlib.sha256(f.read_bytes()).hexdigest(),validated=True,draft='2020-12',
         required_fields=len(schema['required']),peak_host_bytes=peak_rss())
(W/'schema_check.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
print(out)


