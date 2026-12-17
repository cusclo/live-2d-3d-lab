"""Extract the geometry only. Keep vertex order aligned with the original rig."""
from pathlib import Path
import json, struct
p = Path(__file__).resolve().parents[1] / 'assets/3d'
raw = (p/'starry_3d_clean.glb').read_bytes()
n, = struct.unpack_from('<I',raw,12)
doc = json.loads(raw[20:20+n])
out = bytearray()
for i, size in [(1,12),(2,8),(0,4)]:
    a = doc['accessors'][i]
    v = doc['bufferViews'][a['bufferView']]
    offset = n+28+v.get('byteOffset',0)+a.get('byteOffset',0)
    assert v['byteLength'] == a['count']*size
    out.extend(raw[offset:offset+v['byteLength']])
(p/'figure.bin').write_bytes(out)
