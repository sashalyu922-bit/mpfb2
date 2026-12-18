"""Exercise calibrated bilateral eyelid and cheek targets across a short motion sweep.
No external portraits. Log a normalized, renderer-independent motion trace.
"""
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

p.check(len(keys)==4,'Expected paired blink and cheek targets')
p.mask.show_viewport = p.sub.show_viewport = False
def sample(v):
    for k,val in zip(target_names,v):
        keys[k].value=val
    pts=p.points()
    p.check(len(pts)==len(p.base), 'Vertex order changed')
    p.check(cam.matrix_world==p.locked, 'Camera drift')
    return pts

pairs=[(1,44),(6785,6828)]
def gaps(pts):
    return [(pts[a].z-pts[b].z)*1000 for a,b in pairs]

zero=[0.]*4
base=sample(zero)
rest=gaps(base)
columns=[]
for j in range(4):
    u=zero.copy()
    u[j]=1.
    test=sample(u)
    columns.append([r-q for r,q in zip(rest,gaps(test))])
(a,c),(b,d),(e,g),(h,i)=columns
det=a*d-b*c
p.check(abs(det)>1e-4,'Lid channels are not independent')
# Choose an active point on each cheek, below the infraorbital edge.
squint=sample([0.,0.,1.,1.])
markers=[]
for side in (-1,1):
    region=[j for j,q in enumerate(base[:13380])
            if .22<side*p.rel(q).x<.86 and -.61<p.rel(q).z<-.17 and p.rel(q).y<.08]
    markers.append(max(region,key=lambda j:(squint[j]-base[j]).length))
span=[(squint[j]-base[j]).length for j in markers]
p.check(min(span)>1e-6,'Inactive cheek')
print('CALIBRATION',rest,columns,markers,span,flush=True)
def smooth(x,y,t):
    w=max(0.,min(1.,(t-x)/(y-x)))
    return w*w*w*(10.+w*(6.*w-15.))
def cycle(t):
    # Anticipation, short bilateral saccade, slower release. Times in seconds.
    ramp=lambda x,y:smooth(x,y,t)
    look=ramp(1.875,2.024)
    delay=ramp(1.95,2.41)
    cheek=.045+.075*ramp(.22,1.18)-.097*ramp(1.28,1.84)+.255*delay-.167*ramp(2.54,3.56)
    pitch=.358-.034*ramp(.26,1.08)+.039*ramp(1.20,1.72)-.332*look-.016*ramp(2.06,2.28)+.009*ramp(2.69,2.775)-.008*ramp(3.1,3.21)
    def lid(dt):
        s=t+dt
        return (.07+.194*smooth(.15,1.02,s)-.109*smooth(1.24,1.735,s)
                +.139*smooth(1.756,1.975,s)+.454*smooth(1.876,2.111,s)
                +.155*smooth(1.976,2.331,s)-.111*smooth(2.25,2.64,s)
                +.036*smooth(2.67,3.19,s)-.018*smooth(3.33,3.74,s))
    return [lid(-.012)*.988,lid(.007)],[cheek,.95*cheek],pitch

rows=[]
for frame in range(96):
    want,cheeks,pitch=cycle(frame/24.)
    L,R=cheeks
    u=rest[0]*(1.-want[0])-e*L-h*R
    v=rest[1]*(1.-want[1])-g*L-i*R
    w=[(d*u-b*v)/det,(a*v-c*u)/det,L,R]
    p.check(all(0<=z<=1 for z in w),'Target clipping')
    mesh=sample(w)
    mm=gaps(mesh)
    measured=[x/r for x,r in zip(mm,rest)]
    p.check(min(mm)>.1 and max(abs(x-y) for x,y in zip(measured,want))<.002,'Unexpected lid response')
    p.check(max((mesh[j]-base[j]).length for j in range(0,13380,17) if base[j].z<p.M.z-.14)<1e-5,'Body movement')
    delta=[(mesh[j]-base[j]).length*1000 for j in markers]
    row=[frame]+[round(x,6) for x in measured+[pitch]+delta+mm]
    rows.append(row)
    print('TRACE_LIDS',json.dumps(row,separators=(',',':')),flush=True)
reset=max((x-y).length for x,y in zip(base,sample(zero)))*1000
step=max(abs(y[j]-x[j]) for x,y in zip(rows,rows[1:]) for j in (1,2))
p.check(reset<.01 and step<.24,'Discontinuity or residual pose')
p.check(max(abs(x[1]-x[2]) for x in rows)<.11 and min(x[3] for x in rows)>=0., 'Gaze mismatch')
meta.update(rest_mm=rest, cheek_markers=markers,peak_step=step,reset_mm=reset)
print('TEMPORAL_OK',json.dumps(meta),flush=True)
meta['columns']=['frame','open_a','open_b','target_pitch_rad','cheek_a_mm','cheek_b_mm','gap_a_mm','gap_b_mm']
meta['trace']=rows
(out/'temporal.json').write_text(json.dumps(meta,indent=2))
