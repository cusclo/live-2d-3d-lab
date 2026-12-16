"""Extract the original costume and armature for the procedural WebGL character.
Run with Python 3 after exporting starry_blender_rigged.glb. No Blender runtime needed.
"""
import json
import struct
from pathlib import Path

folder = Path(__file__).resolve().parents[1] / 'assets' / '3d'
src = (folder / 'starry_blender_rigged.glb').read_bytes()
length, = struct.unpack_from('<I', src, 12)
doc = json.loads(src[20:20+length])
binary = memoryview(src)[28+length:]
out = bytearray()
views, accessors, meshes, nodes = [], [], [], []
kept_nodes = {}
materials = {}
images, textures = [], []


def view(index):
    old = doc['bufferViews'][index]
    start = old.get('byteOffset', 0)
    views.append({**old, 'byteOffset': len(out)})
    out.extend(binary[start:start+old['byteLength']])
    out.extend(bytes(-len(out) % 4))
    return len(views)-1


def accessor(index):
    old = doc['accessors'][index]
    accessors.append({**old, 'bufferView': view(old['bufferView'])})
    return len(accessors)-1


def material(index):
    if index not in materials:
        old = doc['materials'][index]
        pbr = old['pbrMetallicRoughness'].copy()
        texture = pbr.pop('baseColorTexture', None)
        if 'Lace' in old['name'] and texture:
            tex = doc['textures'][texture['index']]
            img = doc['images'][tex['source']]
            pbr['baseColorTexture'] = {'index': len(textures)}
            textures.append({**tex, 'source': len(images)})
            images.append({**img, 'bufferView': view(img['bufferView'])})
        materials[index] = {**old, 'pbrMetallicRoughness': pbr}
    return list(materials).index(index)


for i, node in enumerate(doc['nodes']):
    if 'mesh' in node:
        if node['name'].startswith(('Eye', 'Mouth', 'Head', 'Hair', 'Bang', 'Side_', 'TwinTail',
                                    'Skirt', 'WristMitt', 'SleeveCuffRuffle', 'WaistRibbon', 'Outfit_WaistBow', 'Choker_Star')):
            continue
        mesh = doc['meshes'][node['mesh']]
        for prim in mesh['primitives']:
            assert 'targets' not in prim
            prim['attributes'] = {k: accessor(v) for k, v in prim['attributes'].items()}
            prim['indices'] = accessor(prim['indices'])
            prim['material'] = material(prim['material'])
        node['mesh'] = len(meshes)
        meshes.append(mesh)
    kept_nodes[i] = len(nodes)
    nodes.append(node)

for root in nodes + doc['scenes']:
    key = 'children' if 'children' in root else 'nodes'
    if key in root:
        root[key] = [kept_nodes[c] for c in root[key] if c in kept_nodes]
for skin in doc['skins']:
    skin['inverseBindMatrices'] = accessor(skin['inverseBindMatrices'])
    skin['joints'] = [kept_nodes[j] for j in skin['joints']]

doc.update(nodes=nodes, meshes=meshes, bufferViews=views, accessors=accessors,
           textures=textures, images=images, materials=list(materials.values()),
           buffers=[{'byteLength': len(out)}])
js = json.dumps(doc, separators=(',', ':')).encode()
js += b' ' * (-len(js) % 4)
header = struct.pack('<4sIII4s', b'glTF', 2, 28+len(js)+len(out), len(js), b'JSON')
(folder / 'nocturne.glb').write_bytes(header + js + struct.pack('<I4s', len(out), b'BIN\0') + out)
