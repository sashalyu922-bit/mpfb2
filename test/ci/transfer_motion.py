"""Validate face-unit and skeletal motion transfer using temporary numerical tracks."""
import math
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
target_names = ['eyeBlinkLeft', 'eyeBlinkRight', 'cheekSquintLeft', 'cheekSquintRight','jawOpen','mouthFunnel','mouthPucker','mouthSmileLeft','mouthSmileRight','mouthStretchLeft','mouthStretchRight','mouthClose','mouthUpperUpLeft','mouthUpperUpRight','mouthLowerDownLeft','mouthLowerDownRight']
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


import numpy as np
from mathutils import Vector
data=json.loads((Path(os.environ['RUNNER_TEMP'])/'ref/motion.json').read_text())
p.check(all(name in keys for name in target_names[:5]),'Missing face units')
p.mask.show_viewport=p.sub.show_viewport=False
def sample(ch):
    for k,key in keys.items():
        key.value=max(0.,min(1.,ch.get(k,0.)))
    z=p.points()
    p.check(len(z)==len(p.base) and cam.matrix_world==p.locked,'Topology or camera error')
    return z
def gap(vs):
    return np.array([1000*(vs[u].z-vs[d].z) for u,d in ((1,44),(6785,6828))])
def log(kind,row):
    print('TRACK_'+kind,json.dumps([round(float(q),5) for q in row],separators=(',',':')),flush=True)

neutral=sample({})
g=gap(neutral)
response=np.array([g-gap(sample({k:1.})) for k in target_names[:4]]).T
ref=np.asarray(data['eye'])
blink=ref[:,1:3]
opens=ref[:,6:8]
def normalize(a):
    low,high=np.percentile(a,[4,94],axis=0)
    return np.clip((a-low)/np.maximum(.001,high-low),0.,1.)
fraction=.67*(1.-normalize(blink))+.33*normalize(opens)
# Keep the measured subframe skew while constraining the two lids near closure.
fraction=np.clip(.63*fraction+.37*fraction.mean(axis=1,keepdims=True),0.,1.)
squint=sample({'cheekSquintLeft':1.,'cheekSquintRight':1.})
j=max((i for i in range(13380) if -.65<p.rel(neutral[i]).z<-.17 and p.rel(neutral[i]).y<.1),key=lambda i:(squint[i]-neutral[i]).length)
eye=[]
for idx,row in enumerate(ref):
    t,l,r,vertical,sq,brow,el,er,iris,tilt=row
    cheek=min(.38,.02+.75*sq+.085*(l+r))
    desired=.04+fraction[idx]*(g-.04)
    weights=np.linalg.solve(response[:,:2],g-desired-response[:,2:]@np.array([cheek,cheek]))
    q=sample(dict(zip(target_names,[*weights,cheek,cheek])))
    aperture=gap(q)
    p.check(min(aperture)>-.04,'Lid inversion')
    it=[t,*list(aperture/g),vertical,brow,iris,tilt,(q[j]-neutral[j]).length*1000,*list(aperture)]
    eye.append(it)
    log('EYE',it)
p.check(np.ptp(np.asarray(eye)[:,1])>.35,'No blink range')
jaw=sample({'jawOpen':1.})
chin=max((j for j in range(13380) if -2.<p.rel(neutral[j]).z<-.6),key=lambda j:(jaw[j]-neutral[j]).length)
speech=[]
for row in data['speech']:
    t,op,fun,pur,smile,stretch,cl,up,dn,aspect,width=row
    w=dict(zip(target_names[4:],[op,fun,pur,smile,smile,stretch,stretch,cl,up,up,dn,dn]))
    vs=sample(w)
    it=row+[(vs[chin]-neutral[chin]).length*1000]
    speech.append(it)
    log('TALK',it)
p.check(np.ptp(np.array(speech)[:,-1])>.15,'No jaw motion')
p.check(max((u-v).length for u,v in zip(neutral,sample({})))<.00001,'Rest reset error')

# Pack a measured bilateral leg chain in a Blender armature. Use the median
# segment lengths over the clip to suppress depth noise without changing direction.
xyz=np.array(data['pose'])
points=xyz[:,1:].reshape(-1,12,3)
points=.25*np.concatenate([points[:1],points[:-1]])+.50*points+.25*np.concatenate([points[1:],points[-1:]])
segments=[(2,4),(3,5),(4,6),(5,7),(6,8),(7,9),(8,10),(9,11)]
lengths=[float(np.median(np.linalg.norm(points[:,j]-points[:,i],axis=1))) for i,j in segments]
p.check(min(lengths)>.012,'Collapsed leg marker')
skeleton=bpy.data.armatures.new('Tracking calibration')
actor=bpy.data.objects.new('Tracking calibration',skeleton)
scene.collection.objects.link(actor)
bpy.context.view_layer.objects.active=actor
actor.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
for k,length in enumerate(lengths):
    b=skeleton.edit_bones.new('link%d'%k)
    b.head=(0.,0.,0.)
    b.tail=(0.,length,0.)
bpy.ops.object.mode_set(mode='OBJECT')
pose=[]
err=0.
def move(p):return Vector((p[0],p[2],-p[1]))
for n,xyz0 in enumerate(points):
    pos=[move(k) for k in xyz0]
    for k,(i,j) in enumerate(segments):
        bone=actor.pose.bones['link%d'%k]
        bone.rotation_mode='QUATERNION'
        bone.rotation_quaternion=Vector((0.,1.,0.)).rotation_difference((move(xyz0[j])-move(xyz0[i])).normalized())
        bone.location=pos[i]
        bpy.context.view_layer.update()
        pos[j]=bone.tail.copy()
        err=max(err,abs((pos[j]-pos[i]).length-lengths[k]))
    it=[xyz[n,0]]+[s for v in pos for s in (v.x,-v.z,v.y)]
    log('POSE',it)
    pose.append(it)
p.check(err<.0001,'Leg scale drift')
summary={'face_count':len(eye),'speech_count':len(speech),'pose_count':len(pose),'case':data['source'],'max_link_error_m':err,
         'blender':p.stats['blender'],'mpfb':p.stats['mpfb'],'keys':sorted(keys),'commit':os.environ['GITHUB_SHA']}
print('TRANSFER_OK',json.dumps(summary),flush=True)
(out/'transfer.json').write_text(json.dumps(dict(summary=summary,eye=eye,speech=speech,pose=pose),default=float))
