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

def pose():
    model=fetch('p.task','https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task')
    options=v.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=model),running_mode=v.RunningMode.VIDEO,
              num_poses=1,min_pose_detection_confidence=.30,min_pose_presence_confidence=.31,min_tracking_confidence=.36)
    src='https://journals.plos.org/plosone/article/file?id=10.1371%2Fjournal.pone.0179637.s001&type=supplementary'
    path=fetch('stairs.mp4',src)
    ids=[11,12,23,24,25,26,27,28,29,30,31,32]
    found=[]
    with v.PoseLandmarker.create_from_options(options) as d:
        for t,img in frames(path,0,60,25):
            r=d.detect_for_video(img,int(t*1000))
            if not r.pose_world_landmarks:continue
            f=r.pose_world_landmarks[0]
            hip_y=(r.pose_landmarks[0][23].y+r.pose_landmarks[0][24].y)/2
            score=np.mean([f[i].visibility for i in ids[2:8]])
            if score<.38:continue
            found.append([t,hip_y,score]+[z for i in ids for z in (f[i].x,f[i].y,f[i].z)])
    z=np.array(found)
    print('STAIR_HITS',len(z),flush=True)
    assert len(z)>24
    for j in range(0,len(z),10):
        print('STAIR_SAMPLE',[round(v,3) for v in z[j,:3]],flush=True)
    best=(-100.,None)
    # Recover short dropouts, never bridge an edit or a sustained loss of body tracking.
    for k in range(len(z)):
        a=z[(z[:,0]>=z[k,0])&(z[:,0]<=z[k,0]+2.9)]
        if len(a)<26 or np.max(np.diff(a[:,0]))>.235 or np.ptp(a[:,0])<1.65:continue
        if np.max(np.abs(np.diff(a[:,1])))>.090: continue
        signal=np.median(a[:5,1])-np.median(a[-5:,1])
        if signal<.032:continue
        score=signal*np.mean(a[:,2])*min(1.,len(a)/56.)
        if score>best[0]:best=score,a
    if best[1] is None:
        print("STAIR_SKIP No continuous ascent meets minimum quality",flush=True)
        return {'source':'stairs.mp4','pose':[]}
    a=best[1]
    print('STAIR_SEGMENT',a[0,0],a[-1,0],len(a),np.mean(a[:,2]),np.median(a[:5,1])-np.median(a[-5:,1]),np.max(np.diff(a[:,0])),flush=True)
    return {'source':'stairs.mp4','pose':np.delete(a,[1,2],axis=1).round(6).tolist()}
def acoustic_timing():
    # VAD and sibilance test to assess the timestamp origin of the face fixture.
    import imageio_ffmpeg
    src=fetch('speech.webm','https://upload.wikimedia.org/wikipedia/commons/f/f5/WIKITONGUES-_Regina_speaking_Spanish.webm')
    for start,end in [(7.05,9.17),(71.35,73.55)]:
        data=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-ss',str(start),'-i',src,'-t',str(end-start),'-ac','1','-ar','16000','-f','f32le','-'])
        v=np.frombuffer(data,dtype='<f4')
        for i in range(0,len(v)-480,320):
            power=np.abs(np.fft.rfft(v[i:i+480]*np.hanning(480)))**2
            energy=[int(round(10*np.log10(np.sum(power[a:b])+1.e-9))) for a,b in [(3,15),(15,30),(30,54),(54,93),(93,220)]]
            print('SPECTRUM',round(start+i/16000+.015,3),*energy,flush=True)
if __name__=='__main__':
    acoustic_timing()
    (root/'steps.json').write_text(json.dumps(pose()))
