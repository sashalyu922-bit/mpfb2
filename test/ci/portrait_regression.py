"""Exercise reversible shape keys, fitted facial accessories, and skin shading.

Tests operate on MPFB's default mesh. No reference photos or textures are read.
All values for the fit are in interocular units. No compositor or screen warps.
"""
import sys
from pathlib import Path
from math import exp, sin, cos, pi, sqrt, radians
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import bpy, json, os, hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import portrait_materials as p
from portrait_materials import (check, at, rel, g, unit, mix, scale, material, shader,
    addnode, link, finish, grid, colordata, colorattr, ball, scene, person, cam, out, D, M)

case=os.environ['MPFB_CASE']
check(case in ['control','fit','surface','oblique','profile'],'Unknown case')
refit=case!='control'
detail=case not in ('control','fit')
width=int(os.environ.get('MPFB_WIDTH','1920'))
spp=int(os.environ.get('MPFB_SAMPLES','64'))
scene.render.resolution_x=width
scene.render.resolution_y=width*9//16
scene.cycles.adaptive_threshold=.013 if width>=1920 else .037
scene.use_nodes=False
scene.render.use_compositing=False
scene.render.use_sequencer=False
scene.render.use_persistent_data=True
p.stats.update(case=case, pixels=[width,width*9//16],spp=spp,fit=refit,material_test=detail)
check(p.detail,'Start from shaped mesh')
before=p.raw[:]
def refresh():
    p.mask.show_viewport=p.sub.show_viewport=False
    pts=p.points()
    p.mask.show_viewport=p.sub.show_viewport=True
    bpy.context.view_layer.update()
    p.surface=BVHTree.FromObject(person,bpy.context.evaluated_depsgraph_get())
    return pts

def fit_face():
    shape=person.shape_key_add(name='Balanced neutral',from_mix=False)
    basis=person.data.shape_keys.key_blocks[0]
    inv=person.matrix_world.to_3x3().inverted()
    # A smooth, shallow jaw plane with continuity through the cheeks.
    for i,pos in enumerate(before[:13380]):
        x,y,z=rel(pos)
        if z< -2.04 or z>.92 or y>.9:continue
        a=abs(x)
        sign=1 if x>0 else -1
        head=unit((.85-y)/.66)*unit((2.04+z)/.23)
        anterior=unit((.22-y)/.33)
        dx=x*(.030*g(z+1.27,.21)-.025*g(z+.601,.218))*unit((a-.24)/.39)
        dy=-.033*g(a-.685,.26)*g(z+.86,.42)+.018*g(a-.38,.23)*g(z+.37,.22)
        dz=(.016*g(z+1.69,.17)-.01*g(z+1.39,.21))*g(a,.34)
        # Separate alae and tip from upper lip. Reduce flare, soften tip profile.
        nasal=g(a,.355)*g(z+.64,.205)*anterior
        dx-=x*.213*nasal
        dy+=.043*g(a-.19,.11)*g(z+.62,.12)*anterior
        dy-=.014*g(a,.115)*g(z+.33,.36)*anterior
        dz-=(.033*g(a,.236)*g(z+.648,.193)+.014*nasal)*anterior
        # Widen the seam, reduce vermilion height and relax the cupid's bow.
        mouth=unit((.64-a)/.235)*g(z+1.087,.273)*anterior
        line=-1.082+.027*g(a-.321,.13)+.006*sign*g(a-.31,.19)
        dz+=(-.017-.240*(z-line)+.0027*sin(x*24))*mouth
        dx+=.063*x*mouth
        dy+=(.022*g(a,.33)*g(z+1.08,.194)-.014*g(a-.38,.15))*mouth
        # Keep the centre of the orbit and all eye joint helpers stationary.
        lid=g(a-.51,.269)*g(z,.152)*anterior
        dx+=.045*(a-.5)*sign*lid
        dz+=(.010*g(z-.056,.057)-.003*g(z+.07,.06)+.007*sign+.009*g(a-.675,.12))*lid
        dz-=.019*g(a-.248,.17)*g(z-.15,.10)*anterior
        dy-=.011*g(a-.581,.22)*g(z-.183,.121)*anterior
        shape.data[i].co=basis.data[i].co+inv @ (D*head*Vector((dx,dy,dz)))
    shape.value=1.
    p.raw=refresh()
    check(len(p.raw)==len(before),'Index map changed')
    mesh_delta=[(a-b).length*1000 for a,b in zip(before,p.raw)]
    check(.3<max(mesh_delta)<8,'Implausible displacement')
    check(max(mesh_delta[13380:])<.003,'Joint positions modified')
    check(max(v for v,b in zip(mesh_delta,before) if b.z<M.z-2.1*D)<.002,'Body moved')
    shape.value=0.
    reset=max((a-b).length for a,b in zip(before,refresh()))*1000
    check(reset<.01,'Rest pose cannot be restored')
    shape.value=1.
    p.raw=refresh()
    p.stats.update(change_mm=round(max(mesh_delta),4),reset_mm=round(reset,5))
if refit:fit_face()
p.stats['key_count']=len(person.data.shape_keys.key_blocks)
p.stats['geometry']=hashlib.sha256(b''.join(('%.7f %.7f %.7f;' % tuple(v)).encode() for v in p.raw)).hexdigest()
p.stats['eyes']=[[round(a,5) for a in rel(v)] for v in p.eyes]
p.stats['lights']={o.name:[*list(o.location),o.data.energy,o.data.size,*list(o.data.color)] for o in scene.objects if o.type=='LIGHT'}
p.stats['lighting']=hashlib.sha256(json.dumps(p.stats['lights'],sort_keys=True).encode()).hexdigest()
print('FIT_RESULT',case,p.stats.get('change_mm'),p.stats['geometry'],p.stats['lighting'],flush=True)
def advanced():pass

p.skin()
p.textured_eyes()
p.grooming(fit=refit)
p.cloth(fit=refit)
p.diadem()
if detail:
    advanced()
bpy.context.view_layer.update()
p.stats['mesh_count']=sum(1 for obj in scene.objects if obj.type=='MESH' and not obj.hide_render)
p.stats['render_angle']=0
if case in ('oblique','profile'):
    angle=40 if case=='oblique' else 90
    # Orbit the camera, maintaining the same head, unmodified materials and world lights.
    t=radians(angle)
    target=p.target+Vector((0,(.32 if angle==40 else .69)*D,0))
    cam.location=target+Vector((sin(t),-cos(t),0))
    p.aim(cam,target)
    cam.data.ortho_scale=D*(6.65 if angle==40 else 7.24)
    p.flat.hide_render=True
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value=.30
    bpy.context.view_layer.update()
    p.locked=cam.matrix_world.copy()
    p.stats['render_angle']=angle
p.stats['projection']=[round(v,7) for row in cam.matrix_world for v in row]+[round(cam.data.ortho_scale,7)]
p.render(case,spp)
(out/(case+'.json')).write_text(json.dumps(p.stats,sort_keys=True,indent=2))
print('PORTRAIT_OK',case,p.stats[case],flush=True)
