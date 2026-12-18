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


def scan():
    model=fetch('p.task','https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task')
    file='https://api.nga.gov/iiif/66a6710e-8f52-4e28-a9ba-6f429dc661de/full/'
    for size in ['full','!4800,4800','!2400,2400']:
        try:
            path=fetch('plate.jpg',file+size+'/0/default.jpg')
            a=cv2.imread(path,0)
            if a is not None:break
        except subprocess.CalledProcessError:continue
    assert a is not None
    print('PLATE_SIZE',a.shape,flush=True)
    scale=a.shape[1]/800
    options=v.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=model),running_mode=v.RunningMode.IMAGE,
              num_poses=1,min_pose_detection_confidence=.22,min_pose_presence_confidence=.25)
    ids=[11,12,23,24,25,26,27,28,29,30,31,32]
    found=[]
    with v.PoseLandmarker.create_from_options(options) as d:
        for j in range(12):
            best=None
            for base,pitch,start,stop in [(52.,58.4,23,135),(49.,58.5,36,146),(52.,58.4,40,174),(39.,60.1,19,135),(30.,61.6,11,131),(20.,63.,10,150),(57.,57.3,8,137),(66.,55.5,6,131)]:
                x0=int(scale*(base+j*pitch))
                x1=int(x0+scale*58.5)
                # Side elevation strip, first 12 plates in the grid.
                y0=int(scale*start)
                im=a[y0:round(scale*stop),x0:x1].copy()
                im=cv2.resize(im,(268,round(268*im.shape[0]/im.shape[1])),interpolation=cv2.INTER_CUBIC)
                for k in range(3):
                    b=im if k==0 else cv2.normalize(im,None,3,250,cv2.NORM_MINMAX) if k==1 else cv2.createCLAHE(2,(6,6)).apply(im)
                    b=cv2.copyMakeBorder(b,28,28,110,110,cv2.BORDER_CONSTANT,value=float(np.median(b)))
                    r=d.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(b,cv2.COLOR_GRAY2RGB)))
                    if not r.pose_world_landmarks:continue
                    f=r.pose_world_landmarks[0]
                    uv=r.pose_landmarks[0]
                    high=min(q.y for q in uv)
                    low=max(q.y for q in uv)
                    score=float(np.mean([f[i].visibility for i in ids[2:8]]))
                    if uv[23].y-uv[11].y < .048 or uv[27].y-uv[23].y < .065:continue
                    if score<.43 or low-high<.22 or high<-.02 or low>1.03:continue
                    xy=[[round(x0/scale+(uv[i].x*b.shape[1]-110)*58.5/268-j*58.36,2), round(y0/scale+(uv[i].y*b.shape[0]-28)*58.5/268,2)] for i in ids]
                    if best is None or score>best[0]:best=(score,xy,[j*.1]+[z for i in ids for z in (f[i].x,f[i].y,f[i].z)])
            if best is None:continue
            print('PROFILE_2D',j+1,round(best[0],3),json.dumps(best[1],separators=(',',':')),flush=True)
            found.append(best[2])
    print('PLATE_HITS',len(found),flush=True)
    return {'source':'plate-95 phase units, not seconds','pose':np.array(found).round(6).tolist() if len(found)>5 else []}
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


def video():
    model=str(root/'p.task')
    path=fetch('walk.ogv','https://upload.wikimedia.org/wikipedia/commons/9/92/Man_ascending_stairs.ogv')
    ids=[11,12,23,24,25,26,27,28,29,30,31,32]
    found=[]
    options=v.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=model),running_mode=v.RunningMode.VIDEO,
              num_poses=1,min_pose_detection_confidence=.26,min_pose_presence_confidence=.31,min_tracking_confidence=.36)
    with v.PoseLandmarker.create_from_options(options) as d:
        for t,img in frames(path,0,2.4,30):
            r=d.detect_for_video(img,round(1000*t))
            if not r.pose_world_landmarks:continue
            f=r.pose_world_landmarks[0]
            uv=r.pose_landmarks[0]
            score=float(np.mean([f[i].visibility for i in ids[2:8]]))
            if score<.43:continue
            print('UPSTAIRS_2D',round(t,4),round(score,2),json.dumps([[round(uv[i].x,3),round(uv[i].y,3)] for i in ids],separators=(',',':')),flush=True)
            found.append([t]+[z for i in ids for z in (f[i].x,f[i].y,f[i].z)])
    print('STAIR_VIDEO_HITS',len(found),flush=True)
    return {'source':'Peytonuit, Man ascending stairs, CC BY-SA 3.0, filtered joint orientations','pose':np.array(found).round(6).tolist() if len(found)>=12 else []}
if __name__=='__main__':
    data=scan()
    if not data['pose'] or len(data['pose'])<9:
        try:
            alt=video()
            if len(alt['pose'])>len(data['pose']):data=alt
        except Exception as exc:print('NO_SECOND_FIXTURE',exc)
    (root/'steps.json').write_text(json.dumps(data))
