"""Check expression targets, visible geometry and surface attachments on a generated head.
Runs entirely from the checked out extension and generated meshes. No downloaded face assets.
"""
import random, sys
from math import sin,cos,atan2,exp,pi,sqrt,radians
from mathutils.bvhtree import BVHTree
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


variant=sys.argv[-1]
assert variant in ('neutral','shaped')
detail=variant=='shaped'
rng=random.Random(11007)
def unit(s):
    return max(0., min(1.,s))
def g(x,w):
    return exp(-((x/w)**2))
def lerp(u,v,s):
    return u+(v-u)*s
def mix(a,b,t):
    return tuple(lerp(i,j,unit(t)) for i,j in zip(a,b))
def scale(c,s):
    return tuple(x*s for x in c)
def curveval(p,t):
    if t<=p[0][0]: return p[0][1]
    for (x0,y0),(x1,y1) in zip(p,p[1:]):
        if t<=x1: return lerp(y0,y1,(t-x0)/max(.0001,x1-x0))
    return p[-1][1]

mask.show_viewport=False
base=points()
def anchor(idx,vs):
    return sum(vs[idx:idx+8],Vector())/8
left,right=[anchor(i,base) for i in (13606,13614)]
M=(left+right)*.5
D=(left-right).length
check(.04<D<.09, 'Unexpected mesh scale')
def at(x,y,z): return M+D*Vector((x,y,z))
def rel(pos): return (pos-M)/D

targets={'head-oval':.32,'chin-width-decr':.265,'chin-height-decr':.165,
         'chin-triangle':.13,'nose-scale-horiz-decr':.14,'nose-point-width-decr':.17,
         'nose-hump-decr':.14,'nose-scale-depth-incr':.09,'mouth-cupidsbow-incr':.21,
         'mouth-upperlip-volume-incr':.19,'mouth-lowerlip-volume-incr':.105,
         'mouth-scale-horiz-decr':.065,'eyebrows-trans-down':.20}
for side in ('l-','r-'):
    for n,w in [('cheek-bones-incr',.255),('cheek-trans-up',.185),('cheek-volume-incr',.12),
                ('eye-scale-incr',.17),('eye-height2-incr',.105),('eye-corner2-up',.108)]:
        targets[side+n]=w
applied={}
skipped=[]
if detail:
    for name,weight in targets.items():
        file=TargetService.target_full_path(name)
        if not file or Path(file).name not in (name+'.target.gz',name+'.target'):
            skipped.append(name)
            continue
        shape=TargetService.load_target(person,file,weight=weight)
        applied[name]=round(shape.value,4)
    check(len(applied)>=16,'Missing extension targets: '+str(skipped))

    # Add a reversible shape key from the neutral basis. Local adjustments
    # use interocular units and are applied to the mesh before skinning.
    curr=points()
    relax=person.shape_key_add(name="Portrait rest pose",from_mix=False)
    basis=person.data.shape_keys.key_blocks[0]
    inv=person.matrix_world.to_3x3().inverted()
    rings=[[455,454,450,456,409,5354,410,411,408,407,3737,402,403,3702,404,405,406,480,486,492,7241,7235,7166,7165,7164,10370,7163,7162,10405,7167,7168,7171,7170,11956,7169,7215,7210,7214],[466,463,460,457,451,5351,447,413,412,424,3736,422,423,3703,441,440,478,484,490,496,7245,7239,7233,7200,7201,10371,7183,7182,10404,7184,7172,7173,7207,11953,7211,7216,7219,7222],[467,464,461,458,452,5352,448,415,414,427,3735,425,426,3704,442,439,477,483,489,495,7244,7238,7232,7199,7202,10372,7186,7185,10403,7187,7174,7175,7208,11954,7212,7217,7220,7223],[509,508,507,506,505,5361,504,497,498,499,3734,500,501,3705,503,502,510,511,512,513,7260,7259,7258,7251,7252,10373,7250,7249,10402,7248,7247,7246,7253,11963,7254,7255,7256,7257],[468,465,462,459,453,5353,449,417,416,430,3733,428,429,3706,443,438,476,482,488,494,7243,7237,7231,7198,7203,10374,7189,7188,10401,7190,7176,7177,7209,11955,7213,7218,7221,7224],[474,473,472,471,470,5362,469,419,418,433,3732,431,432,3707,444,437,475,481,487,493,7242,7236,7230,7197,7204,10375,7192,7191,10400,7193,7178,7179,7225,11964,7226,7227,7228,7229]]
    loopmap={i:(r,k) for r,ring in enumerate(rings) for k,i in enumerate(ring)}
    for i,p in enumerate(curr[:13380]):
        x,y,z=rel(p)
        if z < -2.1 or z>1.6:continue
        a=abs(x)
        side=1 if x>0 else -1
        front=unit((.46-y)/.58)
        # Slender tapered jaw, broader cheek plane, defined chin.
        dx=x*(.017*g(z+.33,.29)-.084*g(z+1.31,.45)-.026*g(z+1.68,.26))
        dy=-.063*g(a-.63,.27)*g(z+.34,.26)+.036*g(a-.67,.23)*g(z+.88,.28)
        dz=.032*g(z+1.73,.24)
        # A lower, less pointed nasal tip and a stronger bridge.
        nose=g(a,.28)*g(z+.47,.33)*unit((-y-.29)*5)
        dx-=.093*x*nose
        dy-=.034*g(z+.25,.31)*g(a,.135)
        dz-=.054*nose
        # Relax the eye opening. Preserve the joint helper volumes.
        lid=g(a-.5,.202)*g(z-.073,.104)
        dx-=.056*(a-.5)*g(a-.5,.3)*g(z,.19)
        dz-=.03*lid+.0035*side*lid
        dz+=.010*g(a-.5,.19)*g(z+.080,.067)+.0065*g(a-.685,.15)*g(z,.14)
        dy-=.007*lid
        # A very small asymmetry across the brow and cheek.
        dz+=side*.006*g(z-.27,.12)*g(a-.52,.32)
        dz+=.040*g(a-.36,.134)*g(z+1.08,.144)
        dz+=side*.0065*g(a-.29,.14)*g(z+1.08,.17)
        if i in loopmap:
            r,k=loopmap[i]
            lower=12<k<26
            delta=(.00,.004,.010,.014,.018,.012)[r]
            dz+=delta*(1 if lower else -.34)*unit((.424-a)*10)
            dx-=.024*x
            dy-=.011*g(x,.31)
        relax.data[i].co=basis.data[i].co+inv @ (Vector((dx,dy,dz))*D*front)
    relax.value=1.0

raw=points()
check(len(raw)==len(base), 'Target broke mesh topology')
face_delta=max((a-b).length for a,b in zip(raw[:13380],base[:13380]) if a.z>M.z-2*D)
if detail: check(face_delta>.00045, 'No shape deformation')
def mark(i):return rel(raw[i])
eyes=[anchor(13606,raw),anchor(13614,raw)]
ipd=(eyes[0]-eyes[1]).length
mask.show_viewport=True
mask.show_render=True
rig=HumanService.add_builtin_rig(person,'default',import_weights=True)
check(rig and rig.type=='ARMATURE','Default rig was not generated')
visible=points()
check(5000<len(visible)<len(raw),'Helper geometry not masked')
stats=dict(commit=os.getenv('GITHUB_SHA'),variant=variant,mpfb='.'.join(str(i) for i in mod.VERSION),
           blender=bpy.app.version_string,targets=applied,skipped=skipped,surface=len(visible),
           max_head_delta_mm=round(face_delta*1000,3),ipd_mm=round(ipd*1000,3),bones=len(rig.data.bones))
print('TARGET_REPORT',json.dumps(stats),flush=True)

def material(name,rgb,rough=.53,metal=0):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    bs=m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*rgb,1.)
    bs.inputs['Roughness'].default_value=rough
    bs.inputs['Metallic'].default_value=metal
    return m
def shader(m):return m.node_tree.nodes.get('Principled BSDF')
def addnode(m,name):
    return m.node_tree.nodes.new('ShaderNode'+name)
def link(m,out,inp):m.node_tree.links.new(out,inp)
def colorattr(m,name='Pigment'):
    n=addnode(m,'VertexColor')
    n.layer_name=name
    return n.outputs['Color']
def colordata(obj,colors):
    c=obj.data.color_attributes.new(name='Pigment',type='FLOAT_COLOR',domain='POINT')
    c.data.foreach_set('color',[v for rgb in colors for v in (*rgb,1.)])
def finish(obj,mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.material_index=0
        p.use_smooth=True
    return obj
def grid(label,n,m,fn,mat,wrap=False,rev=False):
    verts=[fn(i/n,j/m) for i in range(n if wrap else n+1) for j in range(m+1)]
    faces=[]
    for i in range(n):
        for j in range(m):
            a=i*(m+1)+j
            b=(i+1)*(m+1)+j
            if wrap: b%=n*(m+1)
            face=[a,b,b+1,a+1]
            faces.append(face[::-1] if rev else face)
    mesh=bpy.data.meshes.new(label)
    mesh.from_pydata(verts,[],faces)
    mesh.update()
    ob=bpy.data.objects.new(label,mesh)
    bpy.context.collection.objects.link(ob)
    return finish(ob,mat)
def ball(name,pos,sz,mat,seg=32):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg,ring_count=seg//2,location=pos)
    ob=bpy.context.object
    ob.name=name
    ob.scale=Vector(sz)*D
    return finish(ob,mat)
def strands(name,m,arr,rad,res=1):
    data=bpy.data.curves.new(name,'CURVE')
    data.dimensions='3D'
    data.bevel_depth=rad*D
    data.bevel_resolution=res
    data.resolution_u=3
    data.materials.append(m)
    for line in arr:
        s=data.splines.new('NURBS')
        s.points.add(len(line)-1)
        for p,(co,r) in zip(s.points,line):
            p.co=(*co,1)
            p.radius=r
        s.order_u=min(4,len(line))
        s.use_endpoint_u=True
    ob=bpy.data.objects.new(name,data)
    bpy.context.collection.objects.link(ob)
    return ob

# All three tests lock the projection, world transform, lens and lights.
scene=bpy.context.scene
scene.render.engine='CYCLES'
scene.cycles.device='CPU'
scene.view_settings.exposure=-2.015
scene.cycles.samples=36
scene.cycles.use_denoising=True
scene.cycles.seed=114
scene.cycles.max_bounces=5
scene.cycles.diffuse_bounces=2
scene.cycles.use_adaptive_sampling=True
scene.cycles.adaptive_threshold=.019
scene.render.resolution_x=1920
scene.render.resolution_y=1080
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGB'
scene.render.film_transparent=False
scene.world=bpy.data.worlds.new('Room')
scene.world.use_nodes=True
back=scene.world.node_tree.nodes.get('Background')
back.inputs['Color'].default_value=(.105,.086,.080,1)
back.inputs['Strength'].default_value=.30
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
target=at(.010,0,-.453)
def aim(ob,t):ob.rotation_euler=(t-ob.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add(location=target+Vector((0,-1,0)))
cam=scene.camera=bpy.context.object
cam.data.type='ORTHO'
cam.data.ortho_scale=D*6.40
cam.data.clip_start=.01
aim(cam,target)
bpy.context.view_layer.update()
locked=cam.matrix_world.copy()
stats.update(ortho_width=round(cam.data.ortho_scale,8),camera=[round(i,7) for row in locked for i in row])
def area(name,pos,r,power,rgb,focus=(0,0,-.35)):
    bpy.ops.object.light_add(type='AREA',location=at(*pos))
    l=bpy.context.object
    l.name=name
    l.data.shape='DISK'
    l.data.size=D*r
    l.data.energy=power
    l.data.color=rgb
    l.data.specular_factor=.82 if name=="Eye glint" else .22
    aim(l,at(*focus))
area('Clerestory',(3.1,-5,4.1),5.6,2.33,(.88,.91,1))
area('West bounce',(-3.9,-4.05,1.8),3.8,.73,(1,.684,.543))
area('Low amber',(-2.7,-2.46,-2.92),1.82,1.54,(1,.453,.132),(-.6,0,-.85))
area('Veil rim',(4.5,1.6,2.25),2.25,2.86,(.73,.79,1))
area('Eye glint',(-1.15,-5,1.5),.31,.28,(1,.91,.82))
area('Diffused return',(1.36,-5.85,.27),4.7,1.38,(1,.829,.744),(0,-.3,-.3))
# Soft-focus wall painted analytically at infinity in scene coordinates.
wall=bpy.data.materials.new('Apse')
wall.use_nodes=True
nt=wall.node_tree
nt.nodes.clear()
em=addnode(wall,'Emission')
em.inputs['Strength'].default_value=2.48
link(wall,colorattr(wall),em.inputs[0])
link(wall,em.outputs[0],addnode(wall,'OutputMaterial').inputs[0])
wallcol=[]
def wallpoint(u,v):
    x,z=8*u-4,5*v-3
    c=mix((.034,.018,.012),(.087,.078,.102),unit((x-1)*.5))
    for a,b,r in [(-2.67,.73,.098),(-2.53,1.064,.082),(-4.8,.28,.069)]:
        d=math.hypot(x-a,z-b)
        c=tuple(p+t*(.65*unit((1.14*r-d)/(.62*r))+.26*g(d,2.4*r)) for p,t in zip(c,(.55,.217,.071)))
    wallcol.append(c)
    return at(x,6,z)
flat=grid('Apse',320,210,wallpoint,wall)
colordata(flat,wallcol)
flat.visible_shadow=False
flat.visible_diffuse=False
flat.visible_glossy=False

finish(person,material('Clay',(.525,.35,.25)))
sub=person.modifiers.new('Surface','SUBSURF')
sub.levels=2
sub.render_levels=2
bpy.context.view_layer.update()
surface=BVHTree.FromObject(person,bpy.context.evaluated_depsgraph_get())
W=person.matrix_world.copy()
I=W.inverted()
def depth(x,z,fallback=-.22):
    orig=I @ at(x,-3,z)
    hit=surface.ray_cast(orig,(I.to_3x3() @ Vector((0,1,0))).normalized())[0]
    if hit is None:return fallback
    return rel(W @ hit).y
def render(name,spp):
    bpy.context.view_layer.update()
    check(cam.matrix_world==locked,'Camera transform changed')
    path=out/(name+'.png')
    scene.cycles.samples=spp
    scene.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)
    check(path.stat().st_size>30000,'Empty frame')
    stats[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    print('RENDERED',name,stats[name],flush=True)
plain=[]
for e in eyes:
    plain.append(ball('Clay test eye',e,(.241,.241,.241),material('Sclera',(.65,.55,.45),.32),64))
    plain.append(ball('Iris',e+Vector((0,-.219*D,0)),(.096,.025,.096),material('Clay iris',(.112,.075,.050),.25),64))
    plain.append(ball('Pupil',e+Vector((0,-.242*D,0)),(.043,.006,.043),material('Clay pupil',(.017,.011,.009),.22)))
plain.append(ball('Opaque collar',at(0,.24,-2.40),(2.72,1.34,.74),material('Collar',(.045,.051,.067)),72))
check(target.z-1.80*D>max(v.z for v in visible)-.34, 'Unexpected portrait crop')
if __name__=='__main__':
    render('mpfb-base' if not detail else 'mpfb-shape',24)
for ob in plain: ob.hide_render=True

def surface_shader(m,src,amount=1.0,cloth=False):
    # Object-space structures are measured in metres, independent of camera zoom.
    bs=shader(m)
    tc=addnode(m,'TexCoord').outputs['Object']
    def noise(freq,detail=3):
        n=addnode(m,'TexNoise')
        n.inputs['Scale'].default_value=freq
        n.inputs['Detail'].default_value=detail
        n.inputs['Roughness'].default_value=.65
        link(m,tc,n.inputs['Vector'])
        return n.outputs[0]
    def blend(a,b,mode,f):
        n=addnode(m,'MixRGB')
        n.blend_type=mode
        n.inputs[0].default_value=f
        for k,v in enumerate((a,b)):
            if isinstance(v,tuple):n.inputs[k+1].default_value=(*v,1)
            else:link(m,v,n.inputs[k+1])
        return n.outputs[0]
    grain=noise(1650,2.5)
    n=noise(185,3)
    c=blend(src,n,'OVERLAY',(.20 if cloth else .285)*amount)
    height=grain
    if cloth:
        waves=[]
        for axis in ('X','Z'):
            w=addnode(m,'TexWave')
            w.wave_type='BANDS'
            w.bands_direction=axis
            link(m,tc,w.inputs['Vector'])
            w.inputs['Scale'].default_value=352 if axis=='X' else 300
            w.inputs['Distortion'].default_value=5.6
            w.inputs['Detail Scale'].default_value=243
            waves.append(w.outputs[0])
        height=blend(blend(*waves,'MULTIPLY',.88),grain,'MIX',.46)
        bs.inputs['Sheen Weight'].default_value=.39
        bs.inputs['Sheen Roughness'].default_value=.65
    else:
        # Pore clusters and a sparse wash of melanin.
        vor=addnode(m,'TexVoronoi')
        vor.inputs['Scale'].default_value=325
        link(m,tc,vor.inputs['Vector'])
        r=addnode(m,'ValToRGB')
        r.color_ramp.elements[0].position=.048
        r.color_ramp.elements[1].position=.151
        r.color_ramp.elements[0].color=(.53,.31,.19,1)
        link(m,vor.outputs['Distance'],r.inputs[0])
        c=blend(c,r.outputs[0],'MULTIPLY',.54)
    link(m,blend(c,height,'OVERLAY',.238*amount),bs.inputs['Base Color'])
    bump=addnode(m,'Bump')
    bump.inputs['Strength'].default_value=.47 if cloth else .25
    bump.inputs['Distance'].default_value=.00023 if cloth else .000082
    link(m,height,bump.inputs['Height'])
    link(m,bump.outputs['Normal'],bs.inputs['Normal'])

def skin():
    m=material('Complexion',(.38,.16,.09),.476)
    bs=shader(m)
    bs.inputs['Subsurface Weight'].default_value=.26
    bs.inputs['Subsurface Scale'].default_value=.00125
    bs.inputs['Subsurface Radius'].default_value=(1.,.41,.21)
    bs.inputs['Specular IOR Level'].default_value=.36
    liprings=[[455,454,450,456,409,5354,410,411,408,407,3737,402,403,3702,404,405,406,480,486,492,7241,7235,7166,7165,7164,10370,7163,7162,10405,7167,7168,7171,7170,11956,7169,7215,7210,7214],[466,463,460,457,451,5351,447,413,412,424,3736,422,423,3703,441,440,478,484,490,496,7245,7239,7233,7200,7201,10371,7183,7182,10404,7184,7172,7173,7207,11953,7211,7216,7219,7222],[467,464,461,458,452,5352,448,415,414,427,3735,425,426,3704,442,439,477,483,489,495,7244,7238,7232,7199,7202,10372,7186,7185,10403,7187,7174,7175,7208,11954,7212,7217,7220,7223],[509,508,507,506,505,5361,504,497,498,499,3734,500,501,3705,503,502,510,511,512,513,7260,7259,7258,7251,7252,10373,7250,7249,10402,7248,7247,7246,7253,11963,7254,7255,7256,7257],[468,465,462,459,453,5353,449,417,416,430,3733,428,429,3706,443,438,476,482,488,494,7243,7237,7231,7198,7203,10374,7189,7188,10401,7190,7176,7177,7209,11955,7213,7218,7221,7224],[474,473,472,471,470,5362,469,419,418,433,3732,431,432,3707,444,437,475,481,487,493,7242,7236,7230,7197,7204,10375,7192,7191,10400,7193,7178,7179,7225,11964,7226,7227,7228,7229]]
    lipstick={i:w for ring,w in zip(liprings,(.24,.90,.99,1,.89,.86)) for i in ring}
    colors=[]
    for i,p in enumerate(raw):
        x,y,z=rel(p)
        a=abs(x)
        c=(.351,.151,.098)
        c=mix(c,(.418,.131,.078),.50*g(a-.655,.34)*g(z+.42,.294))
        c=mix(c,(.323,.099,.052),.47*g(a,.21)*g(z+.66,.139))
        c=mix(c,(.222,.066,.051),.78*g(a-.5,.303)*g(z-.031,.186))
        c=mix(c,(.217,.083,.062),.58*g(a-.45,.31)*g(z+.156,.094))
        c=mix(c,(.066,.022,.017),.83*g(a-.513,.36)*g(z-(.165+.094*g(a-.71,.348)),.052))
        c=mix(c,(.265,.071,.067),lipstick.get(i,0))
        if i in liprings[-1]:c=scale(c,.76)
        colors.append(c)
    colordata(person,colors)
    surface_shader(m,colorattr(m))
    finish(person,m)
    # Dark recess behind the lips. Recess follows the head, not the projection.
    center=mark(474)
    ball('Mouth cavity',at(0,center.y+.214,center.z),(.269,.016,.089),material('Cavity',(.033,.007,.004),.81))

def textured_eyes():
    iris=material('Iris and limbus',(.18,.087,.03),.45)
    bs=shader(iris)
    bs.inputs['Coat Weight'].default_value=.45
    bs.inputs['Coat Roughness'].default_value=.075
    bs.inputs['Coat IOR'].default_value=1.376
    link(iris,colorattr(iris),bs.inputs['Base Color'])
    # A pair of miniature reflective highlights follows the local corneal cap.
    # With an orthographic lens, the catchlight direction is the same for both eyes.
    glints=[]
    for k,power in enumerate((2.9,.91)):
        m=material('Window reflection',(.78,.79,.83),.1)
        bs=shader(m)
        bs.inputs['Emission Color'].default_value=(.86,.937,1.,1.)
        bs.inputs['Emission Strength'].default_value=power
        glints.append(m)
    radii=[]
    for e in eyes:
        s=1 if e.x>M.x else -1
        lid=[6785,6825,6828,6838] if s==1 else [1,44,47,54]
        r=.98*min((raw[k]-e).length for k in lid)/D
        r=max(.228,min(.258,r))
        radii.append(round(r*D*1000,3))
        C=e+Vector((-s*.005,-.003,-.002))*D
        cols=[]
        def globe(u,v):
            a=2*pi*u
            q=.0001+(pi-.0002)*(v*.44+.56*v*v)
            rx=sin(q)*r
            t=rx/.096
            c=mix((.344,.264,.236),(.236,.134,.107),unit((t-1.12)*.84))
            if q<pi*.5 and t<1.04:
                spokes=.55+.14*sin(162*a+2.4*sin(9*t+19*a))+.15*cos(87*a+4*sin(3*t+21*a))+.09*sin(246*a+18*t)+rng.uniform(-.11,.11)
                c=mix((.025,.010,.005),(.134,.078,.025),spokes)
                c=mix(c,(.221,.106,.026),.34*g(t-.555,.113))
                c=mix(c,(.022,.007,.004),unit((t-.77)*5.1))
                c=mix(c,(.003,.0015,.0013),unit((.47-t)*27.))
            cols.append(scale(c,1-.40*unit((rx*sin(a)+.020)/.104)))
            return C+Vector((rx*cos(a),-r*cos(q)-.008*g(t,.83),rx*sin(a)))*D
        globe_ob=grid('Corneal cap',272,196,globe,iris,True,True)
        colordata(globe_ob,cols)
        for j,(x,z,sz) in enumerate([(.015,.020,.0065),(.029,.018,.0033)]):
            y=-sqrt(r*r-x*x-z*z)-.008*g(math.hypot(x,z)/.093,.83)
            highlight=ball('Window reflection',C+D*Vector((x,y-.0009,z)),(sz,sz*.32,sz*1.2),glints[j],18)
            highlight.visible_shadow=False
    stats['globe_radius_mm']=radii

def grooming(fit=False):
    umber=material('Dark umber',(.017,.007,.005),.65)
    deep=material('Root',(.010,.0045,.003),.54)
    sable=material('Sable',(.042,.016,.008),.59)
    wet=material('Waterline',(.259,.072,.057),.24)
    upper=[[69,66,63,102,60,57,54,1,0,6,9,12,15,18,21],
           [6853,6850,6847,6886,6844,6841,6838,6785,6784,6790,6793,6796,6799,6802,6805]]
    lower=[[69,72,53,5080,50,47,44,41,36,33,30,5078,27,24,21],
           [6853,6856,6837,11695,6834,6831,6828,6825,6820,6817,6814,11693,6811,6808,6805]]
    for sign,U,L in zip((-1,1),upper,lower):
        brows=[[],[],[]]
        for i in range(617):
            t=rng.random()
            a=.153+.733*t+rng.uniform(-.019,.019)
            z=.165+.089*sin(t*2.51)+.019*t + (.009 if sign>0 else -.004)
            w=.072*(1-.75*t**2)
            if fit:
                z-=.030*g(t,.46)+.025*g(t-.23,.56)+.013
                w*=.94+.12*g(t-.45,.26)
            z+=rng.gauss(0,.37)*w
            x=sign*a
            root=depth(x,z)
            length=rng.uniform(.057,.141)*(.7+.4*sin(t*pi))
            rise=(.041-.058*t+rng.uniform(-.022,.022))
            if fit:
                rise-=.016*g(t,.35)
                length*=.9
            line=[]
            for j in range(4):
                u=j/3
                X=x+sign*length*u*(.33+.67*unit(t*5))
                Z=z+rise*u+.013*sin(pi*u)
                y=depth(X,Z,root)-.0028-.0055*sin(pi*u)
                line.append((at(X,y,Z),[.8,1,.66,.045][j]*rng.uniform(.71,1.16)))
            brows[rng.choices([0,1,2],[.58,.26,.16])[0]].append(line)
        for mat,arr in zip([umber,deep,sable],brows):strands('Brow fibres',mat,arr,.0014)
        for high,loop in [(True,U),(False,L)]:
            centers=[mark(i) for i in loop]
            lengths=[0.]
            for a,b in zip(centers,centers[1:]): lengths.append(lengths[-1]+(a-b).length)
            def sample(t):
                f=t*lengths[-1]
                for a in range(1,len(centers)):
                    if f<=lengths[a]:
                        return centers[a-1].lerp(centers[a],(f-lengths[a-1])/max(1e-6,lengths[a]-lengths[a-1]))
                return centers[-1]
            rootline=[(at(c.x,c.y-.0038,c.z),.81) for c in centers]
            strands('Lid margin',umber if high else wet,[rootline],.0045 if high else .003)
            arr=[]
            count=123 if high else 57
            for i in range(count):
                t=.104+.847*(i+rng.random())/count
                p=sample(t)
                size=(.020+.059*sin(pi*t*.875))*rng.uniform(.60,1.10)*(1 if high else .44)
                if fit: size*=1.10+.17*t
                sweep=sign*((t-.34)*.81+rng.uniform(-.17,.16))
                arr.append([(at(p.x+sweep*size*u,p.y-.003-size*(.75*u+.19*sin(pi*u)),
                        p.z+(1 if high else -1)*size*(.12*u+.60*u*u)),r)
                        for u,r in [(0,.91),(.35,.95),(.75,.51),(1,.055)]])
            strands('Upper lashes' if high else 'Lower lashes',deep if high else umber,arr,(.00152 if fit else .00166) if high else .00087)

def cloth(fit=False):
    ivory=material('Unbleached linen',(.69,.54,.368),.77)
    surface_shader(ivory,(.313,.257,.202),1.88,True)
    band=material('Linen binding',(.70,.53,.362),.73)
    surface_shader(band,(.304,.246,.190),1.94,True)
    selvedge=material('Selvedge',(.493,.336,.212),.82)
    chin=-min(mark(i).z for i in (991,5171,5211))
    chin=min(1.93,max(1.55,chin))
    # A fitted oval lining flares into a pleated panel on each shoulder.
    def opening(a):
        co=cos(a)
        x=.949*sin(a)*(1+.157*co)+.006*sin(a*5+.36)
        z=.87-(.87+chin-.071)*(.5-.5*co)
        if fit:
            x*=1.+.059*g(z-.36,.30)+.029*g(z+1.24,.21)-.041*g(z+.64,.238)-.026*g(z+1.56,.12)
            z+=.012*g(z+1.52,.22)
        y=depth(x,z,-.205)
        return Vector((x,min(-.089,y)-.028,z))
    n=280
    profile=[opening(i*2*pi/n) for i in range(n)]
    for rep in range(4):
        profile=[(profile[(i-1)%n]+2*profile[i]+profile[(i+1)%n])*.25 for i in range(n)]
    def panel(u,v):
        theta=u*2*pi
        a=math.acos(cos(theta))/pi
        sign=1 if sin(theta)>=0 else -1
        p=profile[round(u*n)%n]
        outside=Vector((sign*curveval([(0,0),(.16,1.21),(.30,1.51),(.38,1.63),(.46,1.81),(.54,2.18),(.72,3.46),(.84,3.62),(1,0)],a),
                       .306-.76*a**3,curveval([(0,2.22),(.16,1.90),(.3,.87),(.38,.361),(.46,-.04),(.54,-.52),(.72,-2.48),(.84,-3),(1,-3.2)],a)))
        p=p.lerp(outside,v)
        folds=.067*sin(18*theta+1.4*v)+.038*sin(39*theta+2.5*v)+.021*cos(61*theta-3*v)
        p.y+=folds*(.14+.40*v)-.155*sin(pi*v)-.054*g(v-.048,.038)-.025*g(v-.111,.029)
        p.y-=.47*unit((a-.71)*4)*sin(pi*v)+.11*unit((a-.7)*4)*v
        p.y+=.036*sin(6*p.z+1.58*p.x+sign)*sin(pi*v)+.017*cos(19*theta+6*v)*sin(pi*v)
        p.y+=.019*sin(12*p.x+8*p.z+.8*sign)*sin(pi*v)+.009*sin(22*p.x-17*p.z)*sin(pi*v)
        p.x+=.041*sin(13*theta+3*v)*v+.013*cos(31*theta+v)*v
        if fit:
            # Make the coif edge lie against the cheeks and turn back at the temples.
            if .16<a<.86:
                front=depth(p.x,p.z,2.)
                if front<1.1:
                    p.y-=max(0.,p.y-front+.017)*unit((.4-v)/.18)
            p.y+=.96*v*v*unit((.80-a)*6)
            p.y-=.115*g(v-.53,.215)*g(a-.564,.158)
            p.x+=.018*sin(12*theta+3*v)*sin(v*pi)
        return M+D*p
    veil=grid('Pleated wimple',n,66,panel,ivory,True,True)
    sm=veil.modifiers.new('Linen smoothing','SUBSURF')
    sm.render_levels=1
    solid=veil.modifiers.new('Folded hem','SOLIDIFY')
    solid.thickness=D*.017
    solid.offset=0
    for v in (.013,.030):
        arr=[(panel(i/n,v)+D*Vector((0,-.011,0)),1) for i in range(n+1)]
        strands('Seam',selvedge if v<.02 else band,[arr],.0033)
    def coif(u,v):
        a=(u-.5)*pi*1.11
        x=1.571*sin(a)
        z=.594-.442*(abs(x)/1.48)**2.15+.013*sin(4*a)+v*(.688+.135*abs(sin(a)))-.268*unit((abs(a)-.81)*1.95)*(1-v)
        y=.186-.878*cos(a)-.059*sin(v*pi)-.032*sin(15*a+v)*sin(v*pi)+.126*unit((abs(a)-.87)*1.85)-.014*sin(9*a+5*v)
        return at(x,y,z)
    co=grid('Brow band',160,34,coif,band)
    solid=co.modifiers.new('Fabric thickness','SOLIDIFY')
    solid.thickness=.00133
    for t in [0,.046]:
        strands('Woven edge',band if t==0 else selvedge,[[(coif(i/180,t)+Vector((0,-.00035,0)),1) for i in range(181)]],.008 if not t else .002)
    if fit:
        # Roll the cut edge into the head. In a side view the frontal shell
        # alone would leave a slit of visible air at the opposite cheek.
        def lining(u,v):
            pos=rel(panel(u,0))
            pos.x*=1.-.034*v
            pos.y+=.36*v+.015*sin(v*pi)
            pos.z+=.015*v*sin(u*pi*2)
            return at(*pos)
        inner=grid('Turned linen edge',n,10,lining,ivory,True,True)
        inner.modifiers.new('Edge padding','SOLIDIFY').thickness=.00061
        # Rear mantle is continuous across the occiput, and spreads over
        # the back of the shoulders. Fit for the actual head dimensions.
        skull=[rel(v) for v in raw[:13380] if v.z>M.z-D*1.25]
        radius=max(1.37,max(abs(a.x) for a in skull)+.068)
        far=max(3.05,max(a.y for a in skull)+.18)
        centre=.93
        def hood(u,v):
            theta=(u-.5)*4.16
            z=-3.4+5.62*v
            spread=.277*max(-z-.04,0)**1.48
            roll=.60*unit((z-1.15)/1.18)**2
            fold=(.056*cos(theta*15+z*.42)+.028*sin(26*theta-z*.77)+.013*sin(45*theta+z))*unit(1.-z*.67)
            r=radius+spread+fold-roll
            x=r*sin(theta)
            y=centre+(far-centre+.20*spread+fold-roll)*cos(theta)
            # Bury the front edges of the hood just inside the coif.
            x*=1.-.16*unit((abs(theta)-1.63)/.45)
            y+=.29*unit((abs(theta)-1.68)/.4)
            return at(x,y,z)
        back=grid('Rear mantle',170,96,hood,ivory,False,True)
        back.modifiers.new('Bias cut','SUBSURF').render_levels=1
        back.modifiers.new('Hood thickness','SOLIDIFY').thickness=.0011
        stats['hood']=[round(radius,3),round(far,3)]
    # An opaque fabric inset extends behind the exposed seams.
    ball('Fold under chin',at(0,.54,-2.5),(1.77,.45,.71),ivory,64)
    stats['chin_d']=round(chin,4)

def diadem(fit=False):
    gold=material('Gilt bronze',(.349,.212,.071),.43,.9)
    light=material('Bright gold',(.571,.36,.134),.34,.92)
    dark=material('Recessed patina',(.23,.087,.024),.42,.74)
    pearl=material('Pearl',(.55,.494,.391),.28,.23)
    garnet=material('Garnet',(.091,.006,.011),.279,.34)
    shader(garnet).inputs['Coat Weight'].default_value=.65
    def ring(a,d,z):
        if fit:
            # Continuous elliptical band. The squared shoulders clear the rear mantle.
            lift=.25*(1.-cos(a))**2
            return at((1.695+d)*sin(a),1.161-(2.126+d)*cos(a)*(1+.34*sin(a)**2),
                      1.076+z-.243*(1-cos(a))+.328*lift)
        return at((1.514+d)*sin(a),.219-(1.064+d)*cos(a),1.088+z-.287*(1-cos(a)))
    grid('Chased band',240,12,lambda u,v:ring(2*pi*u,.025*sin(v*pi),.35*v),gold,True)
    for z,r,metal in [(.004,.028,light),(.052,.013,dark),(.081,.009,light),(.32,.017,light),(.347,.026,gold)]:
        strands('Fillet',metal,[[(ring(i*pi/120,.024,z),1) for i in range(241)]],r,2)
    if fit:
        seat=grid('Velvet underband',240,6,lambda u,v:ring(2*pi*u,-.032,v*.31+.018),dark,True)
        seat.modifiers.new('Band core','SOLIDIFY').thickness=.0048
    for i in range(-57,58):
        ball('Granulation',ring(i*.027,.038,.06),(.017,.018,.017),light,12)
    for i in (range(-26,27) if fit else range(-16,17)):
        a=.095*i
        gem=garnet if i%5==0 else pearl
        r=.074 if i%5==0 else (.056 if i%2==0 else .045)
        if fit: r*=1.056
        pos=ring(a,.06,.19+.021*cos(i*pi))
        mount=ball('Bezel',pos,(r*1.39,.047,r*1.42),light,32)
        mount.rotation_euler.z=a
        ball('Cabochon',ring(a,.104,.19+.021*cos(i*pi)),(r,r*.94,r),gem,32)
        path=[]
        for j in range(21):
            t=j/20
            path.append((ring(a+.095*(t-.5),.056,.189+(-1)**i*.109*sin(pi*t)),1))
        strands('Scroll',light,[path],.012,2)
if __name__=='__main__':
    if detail:
        skin()
        textured_eyes()
        grooming()
        cloth()
        diadem()
        render('mpfb-dressed',72)
    (out/(variant+'.json')).write_text(json.dumps(stats,sort_keys=True,indent=2)+'\n')
    print('PROFILE_TEST_OK',json.dumps(stats,sort_keys=True),flush=True)
