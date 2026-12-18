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
            # Adjacent panel coordinates and subject occlusions can alias the X
            # position and the lower limbs. Test only the vertical trunk signal.
            obs=best[1]
            found.append([j+1,0.5*(obs[0][1]+obs[1][1]),0.5*(obs[2][1]+obs[3][1])])
    print('PLATE_HITS',len(found),flush=True)
    return {'source':'plate-95 (indices, not seconds)','profile':found}
if __name__=='__main__':
    data=scan()
    assert len(data['profile']) >= 8
    (root/'steps.json').write_text(json.dumps(data))
