"""FBX export for Unity, written directly as binary FBX 7.4. No Blender and no FBX SDK.

The package is a zip with one folder: the model, its textures in Unity's conventions, and
.meta files that tell Unity which textures are not colours. It is made from result.glb, so
it works for every model in the library.
"""
import hashlib
import io
import json
import os
import re
import struct
import zipfile
import zlib

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------- container

# FBX readers check the footer against the creation time, so both are fixed values.
CREATED = b'1970-01-01 10:00:00:000'
FILE_ID = bytes.fromhex('28b32aebb624ccc2bfc8b02aa92bfcf1')
FOOT_ID = bytes.fromhex('fabcab09d0c8d466b176fb831cf7267e')
FOOT_END = bytes.fromhex('f85a8c6adef5d97eece90ce3758f290b')
VERSION = 7400


class I32(int):
    """An int stored as 32 bits; plain ints are stored as 64 bits."""


def _property(x):
    if isinstance(x, bool):
        return b'C' + struct.pack('<?', x)
    if isinstance(x, I32):
        return b'I' + struct.pack('<i', x)
    if isinstance(x, int):
        return b'L' + struct.pack('<q', x)
    if isinstance(x, float):
        return b'D' + struct.pack('<d', x)
    if isinstance(x, str):
        x = x.encode()
        return b'S' + struct.pack('<I', len(x)) + x
    if isinstance(x, bytes):
        return b'R' + struct.pack('<I', len(x)) + x
    kind, data = (b'd', x.astype('<f8')) if x.dtype.kind == 'f' else (b'i', x.astype('<i4'))
    packed = zlib.compress(data.tobytes(), 6)
    return kind + struct.pack('<III', data.size, 1, len(packed)) + packed


def _node(at, name, *content):
    """Bytes of one node that starts at file offset `at`. Tuples in content are child nodes, the rest are properties."""
    name = name.encode()
    children = [c for c in content if isinstance(c, tuple)]
    values = [_property(c) for c in content if not isinstance(c, tuple)]
    body = b''.join(values)
    head = 13 + len(name)
    parts, end = [], at + head + len(body)
    for child in children:
        parts.append(_node(end, *child))
        end += len(parts[-1])
    if children or not values:
        parts.append(b'\0' * 13)
        end += 13
    return struct.pack('<IIIB', end, len(values), len(body), len(name)) + name + body + b''.join(parts)


def _document(*nodes):
    out = b'Kaydara FBX Binary  \0\x1a\0' + struct.pack('<I', VERSION)
    for node in nodes:
        out += _node(len(out), *node)
    out += b'\0' * 13 + FOOT_ID + b'\0' * 4
    out += b'\0' * (16 - len(out) % 16)
    return out + struct.pack('<I', VERSION) + b'\0' * 120 + FOOT_END


# ---------------------------------------------------------------- scene

def _number(name, value):
    return 'P', name, 'double', 'Number', '', float(value)


def _colour(name, *rgb):
    return 'P', name, 'Color', '', 'A', *map(float, rgb)


def _whole(name, value):
    return 'P', name, 'int', 'Integer', '', I32(value)


def _skeleton(mesh, first, geometry, model, label):
    """FBX objects and links of the bones and the skin. first: for each vertex of the file, one of the mesh it came from."""
    bones, objects, links = mesh['bones'], [], []
    top, skin, pose = 2000001, 2000002, 2000003
    node, look, cluster = (lambda i: 2100000 + i), (lambda i: 2200000 + i), (lambda i: 2300000 + i)

    def matrix(place):
        m = np.eye(4)
        m[3, :3] = place
        return m.reshape(-1)

    objects += [('NodeAttribute', top + 10, label('Armature', 'NodeAttribute'), 'Null', ('TypeFlags', 'Null')),
                ('Model', top, label('Armature', 'Model'), 'Null', ('Version', I32(232)), ('Properties70', ('P', 'InheritType', 'enum', '', '', I32(1))))]
    links += [('C', 'OO', top, 0), ('C', 'OO', top + 10, top)]
    objects.append(('Deformer', skin, label('Skin', 'Deformer'), 'Skin', ('Version', I32(101)), ('Link_DeformAcuracy', 50.)))
    links.append(('C', 'OO', skin, geometry))
    index, weight = mesh['joint'][first], mesh['weight'][first].astype('f8')
    for i, (name, parent, place) in enumerate(bones):
        local = place - (bones[parent][2] if parent >= 0 else 0)
        objects += [('NodeAttribute', look(i), label(name, 'NodeAttribute'), 'LimbNode', ('TypeFlags', 'Skeleton'), ('Properties70', _number('Size', .05))),
                    ('Model', node(i), label(name, 'Model'), 'LimbNode', ('Version', I32(232)),
                     ('Properties70', ('P', 'InheritType', 'enum', '', '', I32(1)), _whole('DefaultAttributeIndex', 0),
                      ('P', 'Lcl Translation', 'Lcl Translation', '', 'A', *map(float, local))), ('Shading', True), ('Culling', 'CullingOff'))]
        links += [('C', 'OO', node(i), node(parent) if parent >= 0 else top), ('C', 'OO', look(i), node(i))]
        row, slot = np.nonzero((index == i) & (weight > 0))
        if len(row):
            objects.append(('Deformer', cluster(i), label(name, 'SubDeformer'), 'Cluster', ('Version', I32(100)), ('UserData', '', ''),
                            ('Indexes', row.astype('i4')), ('Weights', weight[row, slot]), ('Transform', matrix(-place)), ('TransformLink', matrix(place))))
            links += [('C', 'OO', cluster(i), skin), ('C', 'OO', node(i), cluster(i))]
    stand = [(model, np.zeros(3)), (top, np.zeros(3))] + [(node(i), b[2]) for i, b in enumerate(bones)]
    objects.append(('Pose', pose, label('BindPose', 'Pose'), 'BindPose', ('Type', 'BindPose'), ('Version', I32(100)), ('NbPoseNodes', I32(len(stand))),
                    *(('PoseNode', ('Node', n), ('Matrix', matrix(p))) for n, p in stand)))
    return objects, links


def _shader(material, textures, roughness, metallic, class_name):
    """Phong knows no metal and only one roughness for the whole model. This says the same material again the way Maya writes its
    Stingray PBS shader, which Unity turns into a material with a map for each, in every render pipeline."""
    inputs = {'color': 'DiffuseColor', 'normal': 'NormalMap', 'metallic': 'Metallic', 'roughness': 'Roughness', 'emissive': None, 'ao': None}
    vector = lambda n, *x: ('P', 'Maya|' + n, 'Vector3D', 'Vector', '', *map(float, x))
    number = lambda n, x: ('P', 'Maya|' + n, 'float', '', '', float(x))
    properties = [('P', 'Maya', 'Compound', '', ''), ('P', 'Maya|TypeId', 'int', 'Integer', '', I32(1166017)),
                  *(vector(f'TEX_{n}_map', 0, 0, 0) for n in inputs), *(number(f'use_{n}_map', use in textures) for n, use in inputs.items()),
                  vector('base_color', 1, 1, 1), vector('emissive', 0, 0, 0), number('metallic', metallic), number('roughness', roughness),
                  number('emissive_intensity', 0), ('P', 'Maya|uv_offset', 'Vector2D', 'Vector2', '', 0., 0.), ('P', 'Maya|uv_scale', 'Vector2D', 'Vector2', '', 1., 1.)]
    names = [p[1][5:] for p in properties[2:]]
    way, table, text = 1000004, 1000005, lambda n, x: ('P', n, 'KString', '', '', x)
    objects = [
        ('Implementation', way, class_name('SFX_PBS_SHADER_Implementation', 'Implementation'), '', ('Version', I32(100)),
         ('Properties70', text('ShaderLanguage', 'SFX'), text('ShaderLanguageVersion', '28'), text('RenderAPI', 'SFX_PBS_SHADER'),
          text('RenderAPIVersion', '28'), text('RootBindingName', 'root'))),
        ('BindingTable', table, class_name('root', 'BindingTable'), '', ('Version', I32(100)),
         ('Properties70', text('TargetName', 'root'), text('TargetType', 'shader')),
         *(('Entry', 'Maya|' + n, 'FbxPropertyEntry', n, 'FbxSemanticEntry') for n in names))]
    return properties, objects, [('C', 'OO', table, way), ('C', 'OO', material, way)], {use: f'Maya|TEX_{n}_map' for n, use in inputs.items() if use in textures}


def write(name, mesh, textures, roughness=.7, metallic=0.):
    """Bytes of an FBX file. mesh: arrays from read_glb, in metres. textures: use -> file name; the uses are properties of the
    material, and Metallic and Roughness."""
    class_name = lambda n, kind: f'{n}\0\x01{kind}'
    # close the UV seams again; the two sides of a seam share position and normal, other vertices may share only a position
    joined, first, corner = np.unique(np.hstack([mesh['pos'], mesh['nrm']]), axis=0, return_index=True, return_inverse=True)
    pos = joined[:, :3]
    corner = corner.reshape(-1)[mesh['tri']]
    index = corner.copy()
    index[:, 2] = ~index[:, 2]  # the last corner of a polygon is stored negated
    flat = mesh['tri'].reshape(-1)
    normal, tangent = mesh['nrm'], mesh['tan'][:, :3]
    binormal = np.cross(normal, tangent) * mesh['tan'][:, 3:]
    uv = np.stack([mesh['uv'][:, 0], 1 - mesh['uv'][:, 1]], 1)

    def layer(kind, key, data):
        return (f'LayerElement{kind}', I32(0), ('Version', I32(101)), ('Name', ''), ('MappingInformationType', 'ByPolygonVertex'),
                ('ReferenceInformationType', 'Direct'), (key, data[flat].reshape(-1).astype('f8')))

    geometry, model, material = 1000001, 1000002, 1000003
    kinds = ('Normal', 'Tangent', 'Binormal', 'UV', 'Material')
    shine, extra, wires, slots = _shader(material, textures, roughness, metallic, class_name) if 'Metallic' in textures else ([], [], [], {})
    objects = [
        ('Geometry', geometry, class_name(name, 'Geometry'), 'Mesh',
         ('Properties70',), ('GeometryVersion', I32(124)), ('Vertices', pos.reshape(-1).astype('f8')), ('PolygonVertexIndex', index.reshape(-1)),
         layer('Normal', 'Normals', normal), layer('Tangent', 'Tangents', tangent), layer('Binormal', 'Binormals', binormal),
         ('LayerElementUV', I32(0), ('Version', I32(101)), ('Name', 'UVMap'), ('MappingInformationType', 'ByPolygonVertex'),
          ('ReferenceInformationType', 'IndexToDirect'), ('UV', uv.reshape(-1).astype('f8')), ('UVIndex', flat)),
         ('LayerElementMaterial', I32(0), ('Version', I32(101)), ('Name', ''), ('MappingInformationType', 'AllSame'),
          ('ReferenceInformationType', 'IndexToDirect'), ('Materials', np.zeros(1, 'i4'))),
         ('Layer', I32(0), ('Version', I32(100)), *(('LayerElement', ('Type', 'LayerElement' + k), ('TypedIndex', I32(0))) for k in kinds))),
        ('Model', model, class_name(name, 'Model'), 'Mesh', ('Version', I32(232)),
         ('Properties70', _whole('DefaultAttributeIndex', 0), ('P', 'InheritType', 'enum', '', '', I32(1)),
          ('P', 'Lcl Scaling', 'Lcl Scaling', '', 'A', 1., 1., 1.)),
         ('Shading', True), ('Culling', 'CullingOff')),
        # Phong has no roughness or metalness; Unity turns these two values back into smoothness and metallic
        ('Material', material, class_name(name, 'Material'), '', ('Version', I32(102)), ('ShadingModel', 'unknown' if shine else 'phong'), ('MultiLayer', I32(0)),
         ('Properties70', _colour('DiffuseColor', *(1, 1, 1) if 'DiffuseColor' in textures else (.6, .6, .6)), _number('DiffuseFactor', 1),
          _colour('AmbientColor', 0, 0, 0), _colour('SpecularColor', .2, .2, .2), _number('SpecularFactor', .25),
          _number('Shininess', 100 * (1 - roughness) ** 2), _number('ShininessExponent', 100 * (1 - roughness) ** 2),
          _colour('ReflectionColor', 1, 1, 1), _number('ReflectionFactor', metallic), *shine)),
        *extra,
    ]
    links = [('C', 'OO', model, 0), ('C', 'OO', geometry, model), ('C', 'OO', material, model), *wires]
    if 'bones' in mesh:
        more, joins = _skeleton(mesh, first, geometry, model, class_name)
        objects += more
        links += joins
    for i, (use, file) in enumerate(textures.items()):
        texture, video = 1000010 + 2 * i, 1000011 + 2 * i
        label = os.path.splitext(file)[0]
        objects += [
            ('Video', video, class_name(label, 'Video'), 'Clip', ('Type', 'Clip'), ('Properties70', ('P', 'Path', 'KString', 'XRefUrl', '', file)),
             ('UseMipMap', I32(0)), ('Filename', file), ('RelativeFilename', file)),
            ('Texture', texture, class_name(label, 'Texture'), '', ('Type', 'TextureVideoClip'), ('Version', I32(202)),
             ('TextureName', class_name(label, 'Texture')), ('Properties70', ('P', 'UVSet', 'KString', '', '', 'UVMap'), ('P', 'UseMaterial', 'bool', '', '', I32(1))),
             ('Media', class_name(label, 'Video')), ('FileName', file), ('RelativeFilename', file), ('ModelUVTranslation', 0., 0.),
             ('ModelUVScaling', 1., 1.), ('Texture_Alpha_Source', 'None'), ('Cropping', I32(0), I32(0), I32(0), I32(0)))]
        links += [('C', 'OP', texture, material, u) for u in ({use} - {'Metallic', 'Roughness'} | {slots[use]} if use in slots else {use})] + [('C', 'OO', video, texture)]
    counts = {}
    for o in objects:
        counts[o[0]] = counts.get(o[0], 0) + 1
    stamp = dict(Year=1970, Month=1, Day=1, Hour=10, Minute=0, Second=0, Millisecond=0)
    return _document(
        ('FBXHeaderExtension', ('FBXHeaderVersion', I32(1003)), ('FBXVersion', I32(VERSION)), ('EncryptionType', I32(0)),
         ('CreationTimeStamp', ('Version', I32(1000)), *((k, I32(v)) for k, v in stamp.items())), ('Creator', 'ImageTo3D')),
        ('FileId', FILE_ID), ('CreationTime', CREATED.decode()), ('Creator', 'ImageTo3D'),
        ('GlobalSettings', ('Version', I32(1000)), ('Properties70',
         _whole('UpAxis', 1), _whole('UpAxisSign', 1), _whole('FrontAxis', 2), _whole('FrontAxisSign', 1), _whole('CoordAxis', 0), _whole('CoordAxisSign', 1),
         _whole('OriginalUpAxis', 1), _whole('OriginalUpAxisSign', 1), _number('UnitScaleFactor', 100), _number('OriginalUnitScaleFactor', 100))),  # one unit is 100 cm
        ('Documents', ('Count', I32(1)), ('Document', 999999, 'Scene', 'Scene', ('RootNode', 0))),
        ('References',),
        ('Definitions', ('Version', I32(100)), ('Count', I32(len(objects) + 1)), ('ObjectType', 'GlobalSettings', ('Count', I32(1))),
         *(('ObjectType', k, ('Count', I32(n))) for k, n in counts.items())),
        ('Objects', *objects), ('Connections', *links), ('Takes', ('Current', '')))


# ---------------------------------------------------------------- package

def read_glb(path):
    """The arrays of a file written by meshing.write_glb, with the skeleton if rig.py added one."""
    with open(path, 'rb') as f:
        data = f.read()
    size = struct.unpack_from('<I', data, 12)[0]
    doc, start = json.loads(data[20:20 + size]), 28 + size
    out = {}
    for name, accessor in zip(('pos', 'nrm', 'tan', 'uv', 'tri', 'joint', 'weight'), doc['accessors']):
        width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[accessor['type']]
        kind = {5123: '<u2', 5125: '<u4', 5126: '<f4'}[accessor['componentType']]
        at = start + doc['bufferViews'][accessor['bufferView']]['byteOffset']
        out[name] = np.frombuffer(data, kind, accessor['count'] * width, at).reshape(-1, 3 if name == 'tri' else width)
    out['tri'] = out['tri'].astype('i4')
    if doc.get('skins'):  # (name, number of the parent, position) of each bone, parents first
        ids, bones = doc['skins'][0]['joints'], []
        for i in ids:
            parent = next((k for k, p in enumerate(ids) if i in doc['nodes'][p].get('children', ())), -1)
            bones.append((doc['nodes'][i]['name'], parent, np.array(doc['nodes'][i]['translation']) + (bones[parent][2] if parent >= 0 else 0)))
        out['bones'] = bones
    return out


KNEE = np.radians(4)  # how far the knees are bent in the T-pose; Unity's own characters move the same with this


def _humanoid(key, name, bones):
    """Import settings that make Unity build a Humanoid avatar: which bone is which, and the T-pose, whatever pose the model has."""
    at = {b: p for b, _, p in bones}
    turned = {}
    for side, sign in (('Left', 1), ('Right', -1)):
        upper, lower, hand = (side + n for n in ('UpperArm', 'LowerArm', 'Hand'))
        for start, end, group in ((upper, lower, (upper,)), (lower, hand, [lower] + [b for b in at if re.match(side + '(Hand|Thumb|Index|Middle|Ring|Little)', b)])):
            x, y, z = (at[end] - at[start]) / max(np.linalg.norm(at[end] - at[start]), 1e-9) * sign
            k = 1 / (1 + max(x, -.999))  # the smallest turn that lays this part of the arm level
            turned.update(dict.fromkeys(group, np.array([[x, y, z], [-y, 1 - y * y * k, -y * z * k], [-z, -y * z * k, 1 - z * z * k]])))
        # The legs hang straight down with the knees a little in front: a knee behind the hip and ankle makes foot IK bend the leg backwards.
        hip, knee, ankle = (side + n for n in ('UpperLeg', 'LowerLeg', 'Foot'))
        long, short = (np.linalg.norm(at[b] - at[a]) for a, b in ((hip, knee), (knee, ankle)))
        for start, end, lean in ((hip, knee, KNEE * short / (long + short)), (knee, ankle, -KNEE * long / (long + short))):
            turned[start] = Rotation.align_vectors([[0, -np.cos(lean), np.sin(lean)]], [at[end] - at[start]])[0].as_matrix()
    line = lambda v, names='xyzw': '{' + ', '.join(f'{n}: {float(a):.7g}' for n, a in zip(names, v)) + '}'
    human, frame = [], []

    def add(bone, parent, place=(0, 0, 0), turn=(0, 0, 0, 1)):
        frame.append(f'    - name: {bone}\n      parentName: {parent}\n      position: {line(place)}\n      rotation: {line(turn)}\n      scale: {line((1, 1, 1))}\n')

    root = json.dumps(name + '(Clone)', ensure_ascii=False)
    add(root, '')
    add('Armature', root)
    for bone, parent, place in bones:
        words = re.sub(r'^(Left|Right)(Thumb|Index|Middle|Ring|Little)(.*)', r'\1 \2 \3', bone)
        human.append(f'    - boneName: {bone}\n      humanName: {words}\n      limit:\n        min: {line((0, 0, 0))}\n        max: {line((0, 0, 0))}\n'
                     f'        value: {line((0, 0, 0))}\n        length: 0\n        modified: 0\n')
        above = bones[parent] if parent >= 0 else None
        turn = Rotation.from_matrix(turned.get(above[0] if above else None, np.eye(3)).T @ turned.get(bone, np.eye(3))).as_quat()
        x, y, z = place - (above[2] if above else 0)
        add(bone, above[0] if above else 'Armature', (-x, y, z), turn * (1, -1, -1, 1))  # Unity's x axis points the other way
    guid = hashlib.md5(f'ImageTo3D/{key}/model'.encode()).hexdigest()
    return (f'fileFormatVersion: 2\nguid: {guid}\nModelImporter:\n  serializedVersion: 22200\n  humanDescription:\n    serializedVersion: 3\n    human:\n{"".join(human)}'
            f'    skeleton:\n{"".join(frame)}    armTwist: 0.5\n    foreArmTwist: 0.5\n    upperLegTwist: 0.5\n    legTwist: 0.5\n    armStretch: 0.05\n    legStretch: 0.05\n'
            '    feetSpacing: 0\n    globalScale: 1\n    rootMotionBoneName: \n    hasTranslationDoF: 0\n    hasExtraRoot: 1\n    skeletonHasParents: 1\n'
            '  autoGenerateAvatarMappingIfUnspecified: 1\n  animationType: 3\n  avatarSetup: 1\n')


def _meta(key, normal_map):
    """Import settings for a texture that is data, not colour. A fixed guid keeps links when the package is replaced."""
    guid = hashlib.md5(('ImageTo3D/' + key).encode()).hexdigest()
    return (f'fileFormatVersion: 2\nguid: {guid}\nTextureImporter:\n  serializedVersion: 11\n  mipmaps:\n    enableMipMap: 1\n    sRGBTexture: 0\n'
            f'  textureType: {int(normal_map)}\n  textureShape: 1\n  maxTextureSize: 2048\n')


def material(png, look):
    """The material picture with the look that the user chose worked in. look: shares of the roughness and of the metal, or None."""
    with Image.open(io.BytesIO(png)) as image:
        a = np.asarray(image.convert('RGB')).copy()
    for channel, share in zip((1, 2), look or ()):
        a[..., channel] = (a[..., channel] * share + .5).astype('u1')
    out = io.BytesIO()
    Image.fromarray(a).save(out, 'PNG')
    return out.getvalue()


def unity_package(folder, asset_id, name, look=None):
    """Bytes of the zip for Unity. look: as for material."""
    at = lambda n: os.path.join(folder, n)
    files, textures, average = {}, {}, {}

    def add(suffix, data, use=None, normal_map=None):
        file = f'{name}_{suffix}.png'
        files[file] = data
        if use:
            textures[use] = file
        if normal_map is not None:
            files[file + '.meta'] = _meta(f'{asset_id}/{suffix}', normal_map).encode()

    if os.path.exists(at('albedo.png')):
        with open(at('albedo.png'), 'rb') as f:
            add('color', f.read(), 'DiffuseColor')
        with open(at('material.png'), 'rb') as f:
            data = f.read()
        with Image.open(io.BytesIO(material(data, look) if look else data)) as image:
            _, rough, metal = np.moveaxis(np.asarray(image.convert('RGB')), 2, 0)
        average = dict(roughness=float(rough.mean()) / 255, metallic=float(metal.mean()) / 255)
        out = io.BytesIO()
        Image.fromarray(np.dstack([metal, metal, metal, 255 - rough])).save(out, 'PNG')
        add('metallicsmoothness', out.getvalue(), normal_map=False)  # for a Lit or Standard material made by hand
        for kind, use, picture in (('metallic', 'Metallic', metal), ('roughness', 'Roughness', rough)):
            out = io.BytesIO()
            Image.fromarray(np.ascontiguousarray(picture)).save(out, 'PNG')
            add(kind, out.getvalue(), use, normal_map=False)
    with open(at('normal.png'), 'rb') as f:
        add('normal', f.read(), 'NormalMap', normal_map=True)
    rigged = os.path.exists(at('rigged.glb'))
    rigged = os.path.exists(at('rigged.glb'))
    mesh = read_glb(at('rigged.glb' if rigged else 'result.glb'))
    files[name + '.fbx'] = write(name, mesh, textures, **average)
    if rigged:
        files[name + '.fbx.meta'] = _humanoid(asset_id, name, mesh['bones']).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w') as z:
        for file, data in files.items():
            z.writestr(f'{name}/{file}', data, zipfile.ZIP_STORED if file.endswith(('.png', '.fbx')) else zipfile.ZIP_DEFLATED)
    return out.getvalue()
