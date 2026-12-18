"""Headless regression test for MPFB generation, skinning and helper masking.
Run in Blender 4.5 with src/mpfb installed in the user_default extensions repo.
Only the face and a test collar are visible. No external character assets.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import addon_utils
import bpy
from mathutils import Vector

out = Path(os.environ.get("MPFB_TEST_OUT", "test-output")).resolve()
out.mkdir(exist_ok=True, parents=True)
def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)

mod = addon_utils.enable("bl_ext.user_default.mpfb", default_set=True, persistent=True)
check(mod is not None and mod.MPFB_CONTEXTUAL_INFORMATION.get("SERVICES"),
      "MPFB extension registration failed")
from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
settings = TargetService.get_default_macro_info_dict()
settings.update(gender=0.0, age=0.55, weight=0.46, muscle=0.44, proportions=0.54)
person = HumanService.create_human(mask_helpers=True, feet_on_ground=True,
                                   scale=0.1, macro_detail_dict=settings)
check(person.type == 'MESH' and len(person.data.vertices) > 14000, "Missing base topology")
check(person.data.shape_keys and len(person.data.shape_keys.key_blocks) > 1, "Missing macro targets")
mask = next(m for m in person.modifiers if m.type == "MASK")
def points():
    bpy.context.view_layer.update()
    ob = person.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mat = ob.matrix_world.copy()
    return [mat @ v.co for v in ob.data.vertices]

# Compare the actual surface before and after applying the head bone.
mask.show_viewport = False
raw = points()
check(len(raw) == len(person.data.vertices), "Unexpected helper mesh topology")
def anchor(start):
    return sum(raw[start:start+8], Vector((0.0, 0.0, 0.0))) / 8
eyes = [anchor(13606), anchor(13614)]
mid = (eyes[0] + eyes[1]) * 0.5
ipd = (eyes[0] - eyes[1]).length
check(0.040 < ipd < 0.090, "Eye spacing inconsistent with metre scale")
mask.show_viewport = True
rig = HumanService.add_builtin_rig(person, "default", import_weights=True)
check(rig is not None and rig.type == "ARMATURE", "No default armature")
check(any(m.type == "ARMATURE" and m.object == rig for m in person.modifiers),
      "Armature modifier not bound")
head = rig.pose.bones["head"]
rest = points()
check(5000 < len(rest) < len(raw), "Helper geometry leaked into visible mesh")
def max_delta(a,b):
    check(len(a)==len(b), "Topology changed when posing")
    return max((v-w).length for v,w in zip(a,b))
initial = head.matrix_basis.copy()
head.rotation_mode = 'XYZ'
head.rotation_euler[1] = math.radians(12)
posed = points()
head.matrix_basis = initial
restored = points()
motion = max_delta(rest,posed)
reset = max_delta(rest,restored)
check(motion > 0.002 and reset < 0.0001, "Rig did not deform or return to rest")
check(max((a-b).length for a,b in zip(rest,posed) if a.z < 0.25) < 0.0001,
      "Head rotation displaced foot vertices")
stats = dict(commit=os.getenv("GITHUB_SHA"), blender=bpy.app.version_string,
             mpfb=".".join(str(v) for v in mod.VERSION), raw_vertices=len(raw),
             surface_vertices=len(rest), macro_keys=len(person.data.shape_keys.key_blocks),
             rig="default", bones=len(rig.data.bones), eye_spacing_mm=round(ipd*1000,2),
             rotation_deg=12, displacement_mm=round(motion*1000,3),
             return_error_mm=round(reset*1000,6))
print("MPFB_RIG_CHECK", json.dumps(stats,sort_keys=True),flush=True)

# Two deterministic head studies for visual comparison of eyelids and profile.
def matte(name,rgb,rough=0.55):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    shader=m.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value=(*rgb,1)
    shader.inputs["Roughness"].default_value=rough
    return m
def finish(obj,mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.material_index=0
        p.use_smooth=True
finish(person,matte("Warm clay",(0.53,0.365,0.255)))
sub=person.modifiers.new("Surface","SUBSURF")
sub.levels=1
sub.render_levels=2
mask.show_render=True
def sphere(origin,scale,mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64,ring_count=40,location=origin)
    obj=bpy.context.object
    obj.scale=scale
    finish(obj,mat)
    bpy.context.view_layer.update()
    return obj
fixtures=[]
globe=matte("Test globe",(0.655,0.555,0.45),0.3)
iris=matte("Test iris",(0.112,0.075,0.05),0.25)
pupil=matte("Test pupil",(0.017,0.011,0.009),0.22)
for e in eyes:
    bone=min((rig.pose.bones[k] for k in ("eye.L","eye.R")),key=lambda b: (rig.matrix_world @ b.head-e).length)
    parts=[]
    fixtures.append((bone,parts))
    def eye_part(origin,scale,mat):
        obj=sphere(origin,scale,mat)
        parts.append((obj,obj.matrix_world.copy()))
    r=ipd*0.236
    eye_part(e,(r,r,r),globe)
    eye_part(e+Vector((0,-r*0.91,0)),(r*0.402,r*0.105,r*0.402),iris)
    eye_part(e+Vector((0,-r*1.004,0)),(r*0.184,r*0.026,r*0.184),pupil)
# A high opaque collar closes the bottom of the portrait at the neck.
neck=anchor(14534)
sphere(neck+Vector((0,0,-0.09)),(0.25,0.168,0.103),
       matte("Collar",(0.037,0.048,0.057),0.87))
scene=bpy.context.scene
scene.render.engine='CYCLES'
scene.cycles.device='CPU'
scene.cycles.samples=12
scene.cycles.use_denoising=True
scene.cycles.seed=13
scene.render.resolution_x=640
scene.render.resolution_y=720
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGB'
scene.render.film_transparent=False
scene.world=bpy.data.worlds.new("Studio")
scene.world.use_nodes=True
bg=scene.world.node_tree.nodes.get("Background")
bg.inputs['Color'].default_value=(0.043,0.055,0.078,1.0)
bg.inputs['Strength'].default_value=0.42
target=mid+Vector((0,0.039,-0.013))
def aim(obj):
    obj.rotation_euler=(target-obj.location).to_track_quat('-Z','Y').to_euler()
for delta,power,size,rgb in [
        ((-0.42,-0.45,0.43),9.0,0.43,(1,0.86,0.70)),
        ((0.33,-0.35,0.15),2.2,0.46,(0.68,0.81,1)),
        ((0.24,0.35,0.29),10.0,0.24,(1,0.73,0.47))]:
    bpy.ops.object.light_add(type='AREA',location=target+Vector(delta))
    light=bpy.context.object
    light.data.energy=power
    light.data.shape='DISK'
    light.data.size=size
    light.data.color=rgb
    aim(light)
bpy.ops.object.camera_add()
cam=scene.camera=bpy.context.object
cam.data.type='ORTHO'
cam.data.ortho_scale=0.323
cam.data.clip_start=0.02
check(target.z-0.17 > max(p.z for p in rest)-0.35, "Portrait crop is unsafe")
renders={}
for name,angle in [('front',0),('three-quarter',42)]:
    theta=math.radians(angle)
    cam.location=target+Vector((math.sin(theta),-math.cos(theta),0))
    aim(cam)
    path=out/(name+'.png')
    scene.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)
    image=bpy.data.images.load(str(path),check_existing=False)
    check(tuple(image.size)==(640,720), "Wrong resolution")
    pixels=image.pixels[:]
    sample=pixels[0::3976]
    check(max(sample)-min(sample)>0.16,"Render appears blank")
    renders[name]=hashlib.sha256(path.read_bytes()).hexdigest()
check(len(set(renders.values()))==2, "Viewpoints were identical")
# Exercise the actual eyelid weights and head pivot under a fixed camera.
# This is a short regression clip, not a character or a human motion capture.
from mathutils import Quaternion
import subprocess

def world_pose(pb, q):
    orient = (rig.matrix_world @ pb.bone.matrix_local).to_quaternion()
    pb.rotation_mode = 'QUATERNION'
    pb.rotation_quaternion = orient.inverted() @ q @ orient

def axis_rotation(pb, axis, degrees):
    world_pose(pb, Quaternion(Vector(axis), math.radians(degrees)))

def bend(amount):
    axis_rotation(head, (1,0,0), amount * 4.3)
    for n, degrees in [('neck03',1.4), ('neck02',0.82), ('neck01',0.48)]:
        axis_rotation(rig.pose.bones[n],(1,0,0),amount * degrees)

def blink(amount):
    for side in ('L','R'):
        top=rig.pose.bones['orbicularis03.'+side]
        bot=rig.pose.bones['orbicularis04.'+side]
        a=(rig.matrix_world.to_3x3() @ top.bone.vector).normalized()
        b=(rig.matrix_world.to_3x3() @ bot.bone.vector).normalized()
        # Use each eye's own lid landmarks, not the camera or an image warp.
        meet=a.lerp(b,0.80).normalized()
        for bone,vec in [(top,a),(bot,b)]:
            q=vec.rotation_difference(meet)
            world_pose(bone,Quaternion().slerp(q,amount))

def update_eyes():
    bpy.context.view_layer.update()
    for bone,parts in fixtures:
        transform=(rig.matrix_world @ bone.matrix @ bone.bone.matrix_local.inverted()
                   @ rig.matrix_world.inverted())
        for obj,base in parts:
            obj.matrix_world=transform @ base
    bpy.context.view_layer.update()

# Check the left and right sides independently, without the head motion.
sub.show_viewport=False
blink(0.0)
bend(0.0)
zero=points()
blink(1.0)
closed=points()
lid_delta=[]
for e in eyes:
    region=[(a-b).length for a,b in zip(zero,closed) if (a-e).length < 0.029]
    check(region and max(region)>0.0005, 'Eyelid did not move')
    lid_delta.append(round(max(region)*1000,3))
blink(0.0)
bend(1.0)
bow=points()
foot_error=max((a-b).length for a,b in zip(zero,bow) if a.z < 0.25)
check(foot_error<0.0001,'Foot drift under neck flexion')
check(max_delta(zero,bow)>0.002, 'No movement under neck flexion')
bend(0.0)
check(max_delta(zero,points())<0.0001,'Pose did not reset')
stats.update(lid_region_displacement_mm=lid_delta,neck_test_foot_drift_mm=round(foot_error*1000,6))

cam.location=target+Vector((0,-1,0))
aim(cam)
update_eyes()
fixed=cam.matrix_world.copy()
frame_dir=out.parent/'motion-frames'
frame_dir.mkdir(exist_ok=True)
scene.render.resolution_x=480
scene.render.resolution_y=540
scene.cycles.samples=8
scene.render.use_persistent_data=True
def ease(x):
    x=max(0.0,min(1.0,x))
    return x*x*x*(10.0-15.0*x+6.0*x*x)
for f in range(48):
    # Two seconds at 24 fps. Lids close before the low point and release first.
    dip=ease((f-4)/17) * (1-ease((f-25)/19))
    lid=ease((f-10)/3) * (1-ease((f-15)/5))
    blink(lid)
    bend(dip)
    update_eyes()
    check(cam.matrix_world==fixed, 'Camera changed during rig test')
    path=frame_dir/('%03d.png' % f)
    scene.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)
    if f in (0,14,22,47):
        name={0:'still',14:'blink',22:'nod',47:'reset'}[f]
        (out/(name+'.png')).write_bytes(path.read_bytes())
        renders[name]=hashlib.sha256(path.read_bytes()).hexdigest()
check(renders['still']!=renders['blink'] and renders['nod']!=renders['still'],
      'Pose images did not change')
clip=out/'mpfb-rig-check.mp4'
subprocess.run(['ffmpeg','-v','error','-y','-framerate','24','-i',str(frame_dir/'%03d.png'),
                '-frames:v','48','-an','-c:v','libx264','-crf','15','-pix_fmt','yuv420p',
                '-movflags','+faststart',str(clip)], check=True)
count=subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
                                '-show_entries','stream=nb_read_frames','-of','csv=p=0',str(clip)])
check(int(count)==48, 'Unexpected frame count')
renders['mpfb-rig-check']=hashlib.sha256(clip.read_bytes()).hexdigest()
stats.update(fixed_camera=True,frames=48,fps=24,neck_and_head_pitch_deg=7)

stats['sha256']=renders
(out/'report.json').write_text(json.dumps(stats,indent=2,sort_keys=True)+'\n')
print('MPFB_CHECK_OK',json.dumps(stats,sort_keys=True),flush=True)
