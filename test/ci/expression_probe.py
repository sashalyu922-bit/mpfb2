"""Regression check: do MPFB eyelid controls survive a downstream img2img pass?

Only a generated, clothed head and three static control states are tested.
No input portrait, video or identifying material is supplied to this job.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import zipfile

import bpy
from mathutils import Quaternion
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import portrait_materials as p

p.check(p.detail, 'Run with -- shaped')
scene, cam, person, rig, out = p.scene, p.cam, p.person, p.rig, p.out
target_names = ['eyeBlinkLeft', 'eyeBlinkRight', 'cheekSquintLeft', 'cheekSquintRight']
pack = Path(os.environ['MPFB_FACE_PACK'])
keys = {}
meta = {'commit': os.environ['GITHUB_SHA'], 'mpfb': p.stats['mpfb'],
        'blender': p.stats['blender'], 'bones':len(rig.data.bones), 'poses':{}}
if pack.is_file() and zipfile.is_zipfile(pack):
    meta['asset_sha256'] = hashlib.sha256(pack.read_bytes()).hexdigest()
    folder = pack.parent / 'face-data'
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(pack) as archive:
        for item in archive.infolist():
            if item.file_size > 2_000_000 or item.is_dir():
                continue
            name = Path(item.filename).name.lower()
            ext = '.target.gz' if name.endswith('.target.gz') else '.target'
            if not name.endswith(ext): continue
            stem = re.sub('[^a-z0-9]','',name[:-len(ext)])
            for goal in target_names:
                if not stem.endswith(goal.lower()) or goal in keys: continue
                path = folder / (goal + ext)
                path.write_bytes(archive.read(item))
                keys[goal] = p.TargetService.load_target(person,str(path),weight=0.,name=goal)
use_units = all(name in keys for name in target_names[:2])
meta['controls'] = 'faceunits01' if use_units else 'default-rig'
meta['keys'] = sorted(keys)
print('FACE_TARGETS',meta,flush=True)
p.skin()
p.textured_eyes()
p.cloth()
p.diadem()
scene.render.resolution_x = scene.render.resolution_y = 512
cam.data.ortho_scale = p.D * 3.70
scene.cycles.adaptive_threshold = .038
scene.cycles.use_denoising = True
scene.render.use_persistent_data = True
p.check(cam.matrix_world == p.locked, 'Camera moved')
meta['width_m'] = cam.data.ortho_scale
meta['camera'] = p.stats['camera']

def apply_pose(close):
    if use_units:
        for name, key in keys.items():
            key.value = close if 'Blink' in name else .075 * close
    else:
        for side in ('L','R'):
            top,bot = [rig.pose.bones['orbicularis0'+n+'.'+side] for n in ('3','4')]
            a,b = [bone.bone.vector.normalized() for bone in (top,bot)]
            meet = a.lerp(b,.8).normalized()
            for pb, v in [(top,a),(bot,b)]:
                q = pb.bone.matrix_local.to_quaternion()
                pb.rotation_mode = 'QUATERNION'
                pb.rotation_quaternion = q.inverted() @ Quaternion().slerp(v.rotation_difference(meet),close) @ q
    p.mask.show_viewport = p.sub.show_viewport = False
    raw=p.points()
    p.check(len(raw)==len(p.base),'Unstable index map')
    p.mask.show_viewport = p.sub.show_viewport = True
    bpy.context.view_layer.update()
    return raw

def gaps(raw):
    return [(raw[u].z-raw[l].z)*1000 for u,l in [(1,44),(6785,6828)]]

rest=apply_pose(0.)
rest_gap=gaps(rest)
full=apply_pose(1.)
full_gap=gaps(full)
# Calibrate against the actual gap, including the character rest shape key.
p.check(min(rest_gap)>1.0 and max(full_gap)<min(rest_gap)*.6,'Lid control is not effective')
gain=min(1.,(sum(rest_gap)-.03)/(sum(rest_gap)-sum(full_gap)))
meta['blink_gain']=round(gain,5)
meta['raw_gap_mm']=[rest_gap,full_gap]
print('LID_CALIBRATION',meta['raw_gap_mm'],gain,flush=True)
hair=[]
state=p.rng.getstate()
for label, fraction in [('open',0.),('half',.53),('closed',1.)]:
    for obj in hair:
        bpy.data.objects.remove(obj,do_unlink=True)
    p.raw = apply_pose(fraction*gain)
    p.surface = BVHTree.FromObject(person,bpy.context.evaluated_depsgraph_get())
    # Resample eyelash roots at each pose, with invariant strand randomness.
    previous=set(bpy.data.objects)
    p.rng.setstate(state)
    p.grooming()
    hair=[obj for obj in bpy.data.objects if obj not in previous]
    p.check(len(hair)>0,'Missing lashes')
    p.check(cam.matrix_world==p.locked and cam.data.ortho_scale==meta['width_m'],'Projection drift')
    region=max((x-y).length for x,y in zip(p.raw[:13380],rest[:13380]) if x.z<p.M.z-.135)
    p.check(region<1e-5,'Movement below face')
    meta['poses'][label]={'gap_mm':[round(x,4) for x in gaps(p.raw)],'control':fraction,
                           'lower_body_error_mm':round(region*1000,5)}
    p.render('mesh-'+label,26)
    meta['poses'][label]['digest']=p.stats['mesh-'+label]
for eye in (0,1):
    a,b,c=[meta['poses'][n]['gap_mm'][eye] for n in ('open','half','closed')]
    p.check(a>b>c,'Non-monotonic lid position')
meta['reset_mm']=round(max((a-b).length for a,b in zip(rest,apply_pose(0.)))*1000,6)
p.check(meta['reset_mm']<.01,'Facial reset error')
print('MESH_OK',json.dumps(meta),flush=True)
(out/'geometry.json').write_text(json.dumps(meta,indent=2))
