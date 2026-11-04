#!/usr/bin/env python3
"""Fast checksum verification of the delivered replication archive."""
from hashlib import sha256
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'ARTIFACT_MANIFEST.json').read_text())
errors=[]
for name,expected in manifest['files'].items():
    path=root/name
    if not path.exists():errors.append((name,'missing'))
    elif sha256(path.read_bytes()).hexdigest()!=expected:errors.append((name,'sha256 mismatch'))
if errors:
    raise SystemExit(json.dumps(errors,indent=2))
print(json.dumps(dict(status='passed',checked_files=len(manifest['files']),
                      scope='file integrity; does not independently reproduce economic results')))
