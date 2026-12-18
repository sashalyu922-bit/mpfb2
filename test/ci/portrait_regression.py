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
check(case in ['control','fit','surface','oblique','profile','relit'],'Unknown case')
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
if case=='relit':
    # Optional sensitivity test under soft upper fill and local amber light.
    # Geometry, materials, camera, exposure and view transform are untouched.
    def reset_light(name,energy,sz,col,pos,focus=(0.,0.,-.38)):
        lamp=bpy.data.objects[name]
        lamp.data.energy=energy
        lamp.data.size=sz*D
        lamp.data.color=col
        lamp.location=at(*pos)
        p.aim(lamp,at(*focus))
    reset_light('Low amber',1.53,1.34,(1.,.456,.127),(-1.78,-1.65,-2.06),(-.71,-.18,-.88))
    reset_light('Clerestory',2.75,5.05,(.876,.929,1.),(2.84,-5.4,4.38))
    reset_light('Diffused return',1.84,4.52,(1.,.884,.821),(.26,-5.36,.074))
    reset_light('Veil rim',3.85,2.05,(.823,.898,1.),(3.86,1.29,2.12))
    reset_light('West bounce',.52,4.32,(1.,.797,.582),(-3.37,-4.28,2.4))
    reset_light('Eye glint',.224,.22,(1.,.915,.801),(-.39,-4.8,.99))
    bpy.context.view_layer.update()
    check(cam.matrix_world==p.locked,'Lighting changed camera transform')
p.stats['lights']={o.name:[*list(o.location),o.data.energy,o.data.size,*list(o.data.color)] for o in scene.objects if o.type=='LIGHT'}
p.stats['lighting']=hashlib.sha256(json.dumps(p.stats['lights'],sort_keys=True).encode()).hexdigest()
print('FIT_RESULT',case,p.stats.get('change_mm'),p.stats['geometry'],p.stats['lighting'],flush=True)
def recolor(obj,colors):
    layer=obj.data.color_attributes['Pigment']
    check(len(layer.data)==len(colors),'Point pigment does not cover mesh')
    layer.data.foreach_set('color',[v for rgb in colors for v in (*rgb,1.)])
    obj.data.update()

def freckles(m,base,coords,frequency,radius,low,opacity):
    f=addnode(m,'TexVoronoi')
    f.inputs['Scale'].default_value=frequency
    link(m,coords,f.inputs['Vector'])
    r=addnode(m,'ValToRGB')
    r.color_ramp.elements[0].color=(*low,1.)
    r.color_ramp.elements[0].position=.012
    r.color_ramp.elements[1].position=radius
    link(m,f.outputs['Distance'],r.inputs['Fac'])
    return blend(m,base,r.outputs['Color'],'MULTIPLY',opacity)

def noise(m,v,hz,octaves=3,distort=0.):
    n=addnode(m,'TexNoise')
    n.inputs['Scale'].default_value=hz
    n.inputs['Detail'].default_value=octaves
    n.inputs['Roughness'].default_value=.624
    n.inputs['Distortion'].default_value=distort
    link(m,v,n.inputs['Vector'])
    return n.outputs['Fac']

def blend(m,u,v,mode='MIX',factor=1.):
    n=addnode(m,'MixRGB')
    n.blend_type=mode
    for i,value in enumerate((factor,u,v)):
        if isinstance(value,(int,float)): n.inputs[i].default_value=value
        elif isinstance(value,tuple): n.inputs[i].default_value=(*value,1.)
        else: link(m,value,n.inputs[i])
    return n.outputs[0]

def bump(m,bs,h,dist,gain):
    b=addnode(m,'Bump')
    b.inputs['Distance'].default_value=dist
    b.inputs['Strength'].default_value=gain
    link(m,h,b.inputs['Height'])
    link(m,b.outputs['Normal'],bs.inputs['Normal'])

def advanced():
    # Reuse the face and the iris surfaces, changing reflectance only.
    # Vertex masks follow topology, including through the subsurf modifier.
    m=material('Complexion - capillaries and pores',(.41,.19,.134),.485)
    bs=shader(m)
    bs.inputs['Subsurface Weight'].default_value=.355
    bs.inputs['Subsurface Radius'].default_value=(1.,.45,.253)
    bs.inputs['Subsurface Scale'].default_value=.00168
    bs.inputs['Specular IOR Level'].default_value=.416
    bs.inputs['Coat Weight'].default_value=.075
    bs.inputs['Coat Roughness'].default_value=.298
    cols,mask=[],[]
    for i,pos in enumerate(p.raw):
        x,y,z=rel(pos)
        a=abs(x)
        tone=(.417,.192,.125)
        # Separate underlying tissue colour from surface oil and fine lip grooves.
        cheek=g(a-.624,.36)*g(z+.49,.363)
        tone=mix(tone,(.54,.173,.124),.52*cheek)
        nose=g(a,.176)*g(z+.48,.43)
        tone=mix(tone,(.455,.164,.112),.49*nose)
        orbit=g(a-.50,.29)*g(z-.011,.186)
        tone=mix(tone,(.20,.059,.045),.79*orbit)
        tone=mix(tone,(.256,.093,.079),.62*g(a-.46,.29)*g(z+.138,.085))
        tone=mix(tone,(.050,.016,.012),.74*g(a-.507,.327)*g(z-(.113+.11*g(a-.676,.333)),.060))
        lip=unit((.092-person.data.color_attributes['Pigment'].data[i].color[1])/.024)*unit((.52-a)/.135)*g(z+1.1,.28)
        lip=max(lip,g(z+1.099,.106)*unit((.396-a)/.093))
        tone=mix(tone,(.276,.064,.067),lip)
        tone=mix(tone,(.214,.059,.046),.50*g(z+1.087,.029)*unit((.372-a)/.051))
        tone=mix(tone,(.501,.236,.155),.23*g(x+.575,.44)*g(z+.89,.51))
        gloss=.504-.120*nose-.031*cheek-.09*lip-.042*orbit
        mask.append((lip,gloss,cheek))
        cols.append(tone)
    recolor(person,cols)
    field=person.data.color_attributes.new(name='Surface zones',type='FLOAT_COLOR',domain='POINT')
    field.data.foreach_set('color',[a for row in mask for a in (*row,1.)])
    zones=addnode(m,'SeparateXYZ')
    link(m,colorattr(m,'Surface zones'),zones.inputs[0])
    finish(person,m)
    xyz=addnode(m,'TexCoord').outputs['Object']
    mottling=noise(m,xyz,112,4,.18)
    pore=noise(m,xyz,2090,2,.29)
    grain=noise(m,xyz,625,3,.17)
    c=blend(m,colorattr(m),mottling,'OVERLAY',.155)
    c=blend(m,c,grain,'OVERLAY',.288)
    c=freckles(m,c,xyz,225,.119,(.365,.12,.049),.478)
    c=freckles(m,c,xyz,493,.153,(.596,.39,.23),.326)
    c=blend(m,c,pore,'OVERLAY',.305)
    rough=blend(m,zones.outputs[1],grain,'OVERLAY',.44)
    link(m,rough,bs.inputs['Roughness'])
    warp=addnode(m,'VectorMath')
    warp.operation='MULTIPLY'
    warp.inputs[1].default_value=(1.,.38,.168)
    link(m,xyz,warp.inputs[0])
    striae=noise(m,warp.outputs[0],1345,3,.43)
    c=blend(m,c,blend(m,c,striae,'OVERLAY',.47),'MIX',zones.outputs[0])
    link(m,c,bs.inputs['Base Color'])
    h=blend(m,blend(m,pore,grain,'MIX',.24),striae,'MIX',zones.outputs[0])
    bump(m,bs,h,.000101,.344)
    # A warm subsurface approximation in shadowed vermilion only.
    lift=blend(m,(0.,0.,0.),(.19,.042,.032),'MIX',zones.outputs[0])
    link(m,lift,bs.inputs['Emission Color'])
    bs.inputs['Emission Strength'].default_value=.49
    # Lip recess, lash roots and tear meniscus reflect more than flat black.
    for name,rgb,rough in [('Cavity',(.138,.029,.018),.71),('Root',(.021,.007,.004),.64),
                         ('Dark umber',(.035,.013,.007),.69),('Sable',(.071,.027,.012),.57),
                         ('Waterline',(.33,.124,.094),.145)]:
        mat=bpy.data.materials.get(name)
        if not mat:continue
        bs=shader(mat)
        bs.inputs['Base Color'].default_value=(*rgb,1.)
        bs.inputs['Roughness'].default_value=rough
        if name=='Cavity':
            bs.inputs['Emission Color'].default_value=(.21,.049,.035,1)
            bs.inputs['Emission Strength'].default_value=.36
        if name=='Waterline':
            bs.inputs['Coat Weight'].default_value=.68
            bs.inputs['Coat Roughness'].default_value=.064
    iris=bpy.data.materials['Iris and limbus']
    bs=shader(iris)
    bs.inputs['Coat Weight'].default_value=.613
    bs.inputs['Coat Roughness'].default_value=.082
    bs.inputs['Roughness'].default_value=.52
    bs.inputs['Specular IOR Level'].default_value=.24
    globes=[ob for ob in scene.objects if ob.name.startswith('Corneal cap')]
    check(len(globes)==2,'Missing eye geometry')
    for ob in globes:
        radius=max(v.co.z for v in ob.data.vertices)-min(v.co.z for v in ob.data.vertices)
        centre=(max(v.co.x for v in ob.data.vertices)+min(v.co.x for v in ob.data.vertices))/2.
        zmid=(max(v.co.z for v in ob.data.vertices)+min(v.co.z for v in ob.data.vertices))/2.
        ymid=(max(v.co.y for v in ob.data.vertices)+min(v.co.y for v in ob.data.vertices))/2.
        check(.38<radius/D<.6,'Eye scale')
        pigments=[]
        for vert in ob.data.vertices:
            x=(vert.co.x-centre)/D
            z=(vert.co.z-zmid)/D
            a=p.atan2(z,x)
            r=sqrt(x*x+z*z)/.0965
            c=mix((.454,.357,.330),(.266,.128,.091),unit((r-1.08)*.85))
            if vert.co.y<ymid:
                fibre=.467+.119*sin(118*a+5*sin(13*a+4*r))+.12*cos(77*a+5*r)+.083*sin(180*a+14*r)
                stroma=mix((.052,.018,.007),(.203,.106,.047),fibre)
                stroma=mix(stroma,(.295,.160,.056),(.159+.095*sin(88*a+15*r))*g(r-.589,.118))
                stroma=mix(stroma,(.021,.009,.006),unit((r-.82)*7.75))
                stroma=mix(stroma,(.004,.0014,.001),unit((.483-r)*24.))
                c=mix(stroma,c,unit((r-.95)*9.6))
            pigments.append(scale(c,1.-.516*unit((z+.032)/.116)))
        recolor(ob,pigments)
    # Split wool breaks up a uniform repeating grid without touching geometry.
    for name in ('Unbleached linen','Linen binding'):
        mat=bpy.data.materials[name]
        bs=shader(mat)
        uv=addnode(mat,'TexCoord').outputs['Object']
        fuzz=noise(mat,uv,1290,2,.18)
        tint=noise(mat,uv,77,4,.28)
        micro=noise(mat,uv,360,3,.26)
        bs.inputs['Sheen Weight'].default_value=.55
        bs.inputs['Sheen Roughness'].default_value=.745
        bs.inputs['Subsurface Weight'].default_value=.081
        bs.inputs['Subsurface Scale'].default_value=.0013
        threads=[]
        for axis,hz in [('Z',171),('X',142)]:
            weave=addnode(mat,'TexWave')
            weave.wave_type='BANDS'
            weave.bands_direction=axis
            weave.inputs['Scale'].default_value=hz
            weave.inputs['Distortion'].default_value=11.
            weave.inputs['Detail Scale'].default_value=181.
            link(mat,uv,weave.inputs['Vector'])
            threads.append(weave.outputs[0])
        yarn=blend(mat,threads[0],threads[1],'MULTIPLY',.72)
        weave=blend(mat,blend(mat,micro,fuzz,'MIX',.55),yarn,'MIX',.236)
        flax=blend(mat,(.355,.297,.225),tint,'OVERLAY',.19)
        link(mat,blend(mat,flax,weave,'OVERLAY',.65),bs.inputs['Base Color'])
        bump(mat,bs,weave,.00025,.407)
    p.stats['zones']=len(mask)

p.skin()
p.textured_eyes()
p.grooming(fit=refit)
p.cloth(fit=refit)
p.diadem(fit=refit)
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
