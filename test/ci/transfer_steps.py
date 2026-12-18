"""Unit test for a sparse marker sequence with unknown original frame rate.
Use the sample numbers as indices. No lower-body reconstruction is implied.
"""
import bpy
from mathutils import Vector
import json,os
import numpy as np
from pathlib import Path
temp=Path(os.environ['RUNNER_TEMP'])
out=Path(os.environ['MPFB_TEST_OUT'])
out.mkdir(exist_ok=True)
data=json.loads((temp/'ref/steps.json').read_text())
r=np.array(data['profile'])
assert len(r)>=8 and np.all(np.diff(r[:,0])>0)
assert np.all(r[:,2]>r[:,1])
assert np.all(r[0,1:]-r[-1,1:]>10.)
# Anatomical ordering and time interpolation must survive Blender import.
scene=bpy.context.scene
points=[]
for k,label in enumerate(('shoulders','hips')):
    p=bpy.data.objects.new('Mean '+label,None)
    scene.collection.objects.link(p)
    for j,value in r[:,[0,k+1]]:
        p.location.z=-value/100.
        p.keyframe_insert(data_path='location',index=2,frame=int(j))
    for f in p.animation_data.action.fcurves:
        for q in f.keyframe_points:q.interpolation='LINEAR'
    points.append(p)
frames=[]
for idx in range(int(r[0,0]),int(r[-1,0])+1):
    scene.frame_set(idx)
    got=[-100.*p.matrix_world.translation.z for p in points]
    expect=[np.interp(float(idx),r[:,0],r[:,i]) for i in [1,2]]
    assert np.max(np.abs(np.array(expect)-got))<0.0001
    assert got[1]-got[0]>12
    frames.append([idx,*got])
summary={'blender':bpy.app.version_string,'count':len(r),'interpolated':len(frames)-len(r),'validated':len(frames),'commit':os.environ['GITHUB_SHA']}
print('STEPS_OK',json.dumps(summary),flush=True)
(out/'steps.json').write_text(json.dumps(dict(summary=summary,observations=r.tolist(),samples=frames)))
