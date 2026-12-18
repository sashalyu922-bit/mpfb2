"""Isolate retargeting across short pose detection gaps in a numbered side-elevation fixture."""
import bpy, sys, os, json
from pathlib import Path
from mathutils import Vector
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import portrait_materials as p
scene=p.scene
out=p.out
data=json.loads((Path(os.environ['RUNNER_TEMP'])/'ref/steps.json').read_text())
if not data['pose']:
    (out/'steps.json').write_text(json.dumps({'skip':'no continuous ascent'}))
    print('VALIDATION_SKIP')
    sys.exit(0)
def log(kind,row):
    print('STAIRS_'+kind,json.dumps([round(float(q),5) for q in row],separators=(',',':')),flush=True)
# Pack a measured bilateral leg chain in a Blender armature. Use the median
# segment lengths over the clip to suppress depth noise without changing direction.
measured=np.array(data['pose'])
new=np.arange(measured[0,0],measured[-1,0]+.001,1/20.)
xyz=np.column_stack([new]+[np.interp(new,measured[:,0],s) for s in measured[:,1:].T])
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

summary={'source':data['source'],'input':len(measured),'count':len(pose),'max_error_m':err,'blender':p.stats['blender'],'commit':os.environ['GITHUB_SHA']}
print('STEPS_OK',json.dumps(summary),flush=True)
(out/'steps.json').write_text(json.dumps(dict(summary=summary,pose=pose),default=float))
