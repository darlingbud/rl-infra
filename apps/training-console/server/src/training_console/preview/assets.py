"""Small, dependency-free GLB: schematic geometry, not a dynamics model."""
import hashlib
import json
import struct

ASSET_ID = 'go2-schematic-v1'
LINKS = ['base'] + [f'{leg}_{part}' for leg in ('FL', 'FR', 'RL', 'RR') for part in ('hip', 'thigh', 'calf', 'foot')]


def model_bytes():
    # One indexed unit cube, reused by link visuals. Positions are link-frame local.
    vertices = [[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    indices = [v for a, b, c, d in faces for v in (a, b, c, a, c, d)]
    positions = struct.pack('<24f', *(v for point in vertices for v in point))
    elements = struct.pack('<36H', *indices)
    binary = positions + elements
    materials = [
        {'name': 'shell', 'pbrMetallicRoughness': {'baseColorFactor': [.72, .77, .80, 1], 'metallicFactor': .15, 'roughnessFactor': .6}},
        {'name': 'joints', 'pbrMetallicRoughness': {'baseColorFactor': [.14, .19, .23, 1], 'metallicFactor': .1, 'roughnessFactor': .7}},
        {'name': 'accent', 'pbrMetallicRoughness': {'baseColorFactor': [.24, .84, .69, 1], 'metallicFactor': .1, 'roughnessFactor': .5}},
    ]
    nodes, roots = [], []
    for name in LINKS:
        root = len(nodes)
        roots.append(root)
        nodes.append({'name': name, 'children': [root + 1]})
        if name == 'base':
            scale, offset, material = [.40, .18, .12], [0, 0, 0], 0
        elif name.endswith('_hip'):
            scale, offset, material = [.075, .065, .075], [0, 0, 0], 1
        elif name.endswith('_thigh'):
            scale, offset, material = [.055, .045, .21], [0, 0, -.105], 0
        elif name.endswith('_calf'):
            scale, offset, material = [.032, .034, .21], [0, 0, -.105], 1
        else:
            scale, offset, material = [.045, .042, .035], [0, 0, 0], 1
        nodes.append({'name': name + '_visual', 'mesh': material, 'translation': offset, 'scale': scale})
        if name == 'base':
            nodes[root]['children'].extend([len(nodes), len(nodes) + 1])
            nodes.append({'name': 'top_accent', 'mesh': 2, 'translation': [-.04, 0, .064], 'scale': [.19, .11, .01]})
            nodes.append({'name': 'front_sensor', 'mesh': 1, 'translation': [.208, 0, .01], 'scale': [.02, .12, .055]})
    document = {'asset': {'version': '2.0', 'generator': 'training-console schematic model'},
                'scene': 0, 'scenes': [{'nodes': roots}], 'nodes': nodes, 'materials': materials,
                'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1, 'material': i}]} for i in range(3)],
                'buffers': [{'byteLength': len(binary)}],
                'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': len(positions)},
                                {'buffer': 0, 'byteOffset': len(positions), 'byteLength': len(elements)}],
                'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 8, 'type': 'VEC3', 'min': [-.5]*3, 'max': [.5]*3},
                              {'bufferView': 1, 'componentType': 5123, 'count': 36, 'type': 'SCALAR'}]}
    metadata = json.dumps(document, separators=(',', ':')).encode()
    metadata += b' ' * (-len(metadata) % 4)
    binary += b'\0' * (-len(binary) % 4)
    return (struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(metadata) + 8 + len(binary))
            + struct.pack('<II', len(metadata), 0x4E4F534A) + metadata
            + struct.pack('<II', len(binary), 0x004E4942) + binary)


MODEL = model_bytes()
ASSET = {'robot_asset_id': ASSET_ID, 'sha256': hashlib.sha256(MODEL).hexdigest(),
         'format': 'glb', 'model_url': f'/api/integrations/v1/preview-assets/{ASSET_ID}/model.glb',
         'coordinate_system': 'right_handed_z_up', 'units': 'm', 'quaternion_order': 'xyzw',
         'link_names': LINKS, 'link_nodes': {name: name for name in LINKS},
         'label': 'Go2 简化模型 · 用于协议与播放测试', 'schematic': True}
