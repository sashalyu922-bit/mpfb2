"""Public reference test for face-unit and tracked-pose import.
Transient files only. No reference pixels, face mesh, audio or anatomical
identity descriptors in any report. See motion_fixture_credits.md.
"""
from pathlib import Path
import hashlib, json, os, subprocess
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as v
from mediapipe.tasks.python import BaseOptions
cv2.setNumThreads(1)
root=Path(os.environ['RUNNER_TEMP'])/'ref'
root.mkdir(exist_ok=True)
def fetch(name,url):
    file=root/name
    subprocess.run(['curl','--proto','=https','-A','OpenMotionRegression/1.0 (https://github.com/sashalyu922-bit/mpfb2)',
                    '-fLsS','--retry','2','--max-time','125','--max-filesize','88000000',url,'-o',str(file)],check=True)
    print('FIXTURE',name,hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)
    return str(file)

def frames(path,start,end,maxfps):
    cap=cv2.VideoCapture(path)
    fps=cap.get(cv2.CAP_PROP_FPS)
    assert cap.isOpened() and 1 < fps < 130,(path,fps)
    f0=int(start*fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES,f0)
    nxt=start-.0001
    for k in range(f0,int(end*fps)):
        ok,frm=cap.read()
        if not ok:break
        if k/fps<nxt:continue
        nxt+=1/maxfps
        if frm.shape[1]>960:frm=cv2.resize(frm,(960,round(frm.shape[0]*960/frm.shape[1])),interpolation=cv2.INTER_AREA)
        yield k/fps,mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frm,cv2.COLOR_BGR2RGB))
    cap.release()

def face():
    src=fetch('speech.webm','https://upload.wikimedia.org/wikipedia/commons/f/f5/WIKITONGUES-_Regina_speaking_Spanish.webm')
    model=fetch('f.task','https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task')
    options=v.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=model),running_mode=v.RunningMode.VIDEO,num_faces=1,
              output_face_blendshapes=True, output_facial_transformation_matrixes=True,min_face_detection_confidence=.44)
    eyes=[];talk=[]
    with v.FaceLandmarker.create_from_options(options) as detector:
        for start,end in [(2,17),(68.8,75.2),(92.9,97.7)]:
            for t,img in frames(src,start,end,30):
                result=detector.detect_for_video(img,int(t*1000))
                if not result.face_blendshapes:continue
                w={q.category_name:q.score for q in result.face_blendshapes[0]}
                def avg(k):return (w[k+'Left']+w[k+'Right'])/2
                f=result.face_landmarks[0]
                pts=np.array([(p.x*img.width,p.y*img.height) for p in f])
                dist=lambda a,b:np.linalg.norm(pts[a]-pts[b])
                def eye(u,l,a,b):return dist(u,l)/dist(a,b)
                # Eyelid clearance and iris motion relative to the corners.
                def iris(c,a,b):
                    mid=(pts[a]+pts[b])/2
                    ux=(pts[b]-pts[a])/dist(a,b)
                    uy=np.array([-ux[1],ux[0]])
                    return (pts[c]-mid).dot(uy)/dist(a,b)
                iv=(iris(468,33,133)+iris(473,362,263))/2
                rot=result.facial_transformation_matrixes[0]
                tilt=np.arctan2(rot[2,1],rot[2,2])
                eyes.append([t,w['eyeBlinkLeft'],w['eyeBlinkRight'],avg('eyeLookDown')-avg('eyeLookUp'),avg('cheekSquint'),
                             w['browInnerUp'],eye(386,374,362,263),eye(159,145,33,133),iv,tilt])
                if 7.05<=t<=9.35 or 71.0<=t<=73.57:
                    talk.append([t,w['jawOpen'],w['mouthFunnel'],w['mouthPucker'],avg('mouthSmile'),avg('mouthStretch'),
                                 w['mouthClose'],avg('mouthUpperUp'),avg('mouthLowerDown'),dist(13,14)/dist(61,291),dist(61,291)/dist(33,263)])
    print('FACE_HITS',len(eyes),len(talk),mp.__version__,flush=True)
    assert len(talk)>50 and len(eyes)>180
    e=np.asarray(eyes)
    def merit(j):
        seg=e[j-10:j+19]
        if np.max(np.diff(seg[:,0]))>.10:return -10.
        closed=np.mean(e[j,1:3])-np.mean(seg[-6:,1:3])
        downward=np.mean(seg[1:9,3])-np.mean(seg[-7:,3])
        return closed+.7*downward+.1*np.mean(seg[-5:,6:8])-.23*abs(e[j,1]-e[j,2])
    idx=max(range(10,len(eyes)-19),key=merit)
    lo,hi=e[idx,0]-1.,e[idx,0]+1.82
    selected=e[(e[:,0]>=lo)&(e[:,0]<=hi)]
    print('EYE_SELECTION',e[idx,0],merit(idx),len(selected),flush=True)
    return {'eye':selected.round(6).tolist(),'speech':np.round(talk,6).tolist()}

def pose():
    model=fetch('p.task','https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task')
    options=v.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=model),running_mode=v.RunningMode.VIDEO,
              num_poses=1,min_pose_detection_confidence=.4,min_pose_presence_confidence=.4,min_tracking_confidence=.45)
    cases=[
        ('stairs.mp4','https://journals.plos.org/plosone/article/file?id=10.1371%2Fjournal.pone.0179637.s001&type=supplementary',0.,52.),
        ('walk.webm','https://upload.wikimedia.org/wikipedia/commons/4/4c/Dream_backstage_-_Walking_scene.webm',.18,6.4),
        ('stride.ogv','https://upload.wikimedia.org/wikipedia/commons/f/fa/Reflex-Control-of-Robotic-Gait-Using-Human-Walking-Data-pone.0109959.s005.ogv',9.,15.)]
    ids=[11,12,23,24,25,26,27,28,29,30,31,32]
    pool=[]
    for name,url,start,end in cases:
        frameset=[];quality=[];hips=[]
        try:
            path=fetch(name,url)
            with v.PoseLandmarker.create_from_options(options) as d:
                for t,img in frames(path,start,end,15):
                    r=d.detect_for_video(img,int(t*1000))
                    if not r.pose_world_landmarks:continue
                    f=r.pose_world_landmarks[0]
                    hips.append((r.pose_landmarks[0][23].y+r.pose_landmarks[0][24].y)/2)
                    frameset.append([t]+[z for i in ids for z in (f[i].x,f[i].y,f[i].z)])
                    quality.append(np.mean([f[i].visibility for i in ids[2:8]]))
        except Exception as ex:print('CASE_ERROR',name,type(ex).__name__,flush=True)
        if len(quality)<38:continue
        a=np.array(frameset)
        hits=np.array(quality)
        if name=='stairs.mp4':
            ys=np.array(hips)
            # Prefer a connected ascending interval, with lead-in and settling.
            best=(-1.,0)
            for k in range(0,len(a)-32):
                sl=slice(k,k+33)
                if np.max(np.diff(a[sl,0]))>.20:continue
                lift=np.median(ys[k:k+4])-np.median(ys[k+29:k+33])
                if lift>best[0]:best=lift,k
            print('ASCENT_WINDOW',float(best[0]),float(a[best[1],0]),len(ys),flush=True)
            if best[0]<.034:continue
            cut=max(0,best[1]-19)
            a=a[cut:cut+79];hits=hits[cut:cut+79]
        dz=a[:,21]-a[:,24]
        dy=a[:,20]-a[:,23]
        side=a[:,19]-a[:,22]
        span=np.std(dz)+np.std(dy)+np.std(side)
        score=np.mean(hits)*min(1.,len(a)/72)*min(1.,span/.16)
        print('POSE_CASE',name,len(a),round(float(np.mean(hits)),3),round(float(span),3),round(float(score),3),flush=True)
        pool.append((score,name,a))
        if name=='stairs.mp4' and score>.56 and np.max(np.diff(a[:,0]))<.28:break
    assert pool,'No pose response'
    score,name,points=max(pool,key=lambda q:q[0])
    print('POSE_USED',name,len(points),flush=True)
    return {'source':name,'pose':points.round(5).tolist()}

measurements=face()
measurements.update(pose())
(root/'motion.json').write_text(json.dumps(measurements))
