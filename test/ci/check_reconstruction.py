"""Test the downstream fidelity of three MPFB eyelid states on a CPU runner.
A single model, seed and prompt are shared across the three synthetic inputs.
This is not a temporal diffusion model or an identity-preserving adapter.
"""
import hashlib
import json
import os
from pathlib import Path
import resource
import time
from PIL import Image
import numpy as np
import torch
from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
from huggingface_hub import snapshot_download

out = Path(os.environ['MPFB_TEST_OUT'])
geom = json.loads((out/'geometry.json').read_text())
assert geom['commit'] == os.environ['GITHUB_SHA']
repo='stable-diffusion-v1-5/stable-diffusion-v1-5'
rev='451f4fe16113bff5a5d2269ed5ad43b0592e9a14'
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
revision=snapshot_download(repo,revision=rev,max_workers=3,allow_patterns=[
    'model_index.json','scheduler/scheduler_config.json','tokenizer/*.json','tokenizer/merges.txt',
    'feature_extractor/preprocessor_config.json','safety_checker/config.json','safety_checker/model.fp16.safetensors',
    'unet/config.json','unet/diffusion_pytorch_model.fp16.safetensors',
    'vae/config.json','vae/diffusion_pytorch_model.fp16.safetensors',
    'text_encoder/config.json','text_encoder/model.fp16.safetensors'])
pipe=StableDiffusionImg2ImgPipeline.from_pretrained(revision,variant='fp16',torch_dtype=torch.float32,
    local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True)
assert pipe.safety_checker is not None
pipe.scheduler=DPMSolverMultistepScheduler.from_config(pipe.scheduler.config,algorithm_type='dpmsolver++')
pipe.unet.to(memory_format=torch.channels_last)
pipe.vae.to(memory_format=torch.channels_last)
pipe.set_progress_bar_config(disable=True)
prompt=('Close cinematic portrait of one adult woman in her thirties, frontal, gold circlet with pearls and garnets, '
        'ivory woven linen wimple covering hair and neck, quiet composure, natural unretouched face, warm olive skin, '
        'natural lips together, fine pores and skin texture, candlelight on left cheek, soft dim chapel light, photographic detail')
negative=('child, doll, wax, mannequin, plastic, glamour makeup, painted eyebrows, painting, drawing, CGI, cartoon, '
          'open mouth, teeth, smile, text, watermark, doubled face, distorted, blurred')
stats={'model':repo,'revision':rev,'steps':20,'seed':21413,'device':'cpu','outputs':{}}
subjects=['closed','half','open']
samples={}
for tag in subjects:
    p=out/('mesh-'+tag+'.png')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==geom['poses'][tag]['digest']
    samples[tag]=Image.open(p).convert('RGB')
    assert samples[tag].size==(512,512)
def rgb(im): return np.array(im,dtype=np.float32)
for level,strength in [('low',.30),('medium',.50)]:
    outputs={}
    for tag in subjects:
        start=time.monotonic()
        with torch.inference_mode():
            result=pipe(prompt,negative_prompt=negative,image=samples[tag],num_inference_steps=20,
                        guidance_scale=5.5,strength=strength,
                        generator=torch.Generator(device='cpu').manual_seed(stats['seed']))
        assert result.nsfw_content_detected == [False], 'Output blocked by model safety checker'
        im=result.images[0]
        a=rgb(im)
        assert im.size==(512,512) and a.std()>9
        outputs[tag]=a
        name=level+'-'+tag
        file=out/(name+'.png')
        im.save(file)
        stats['outputs'][name]={'strength':strength,'seconds':round(time.monotonic()-start,2),
                               'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
        print('PROBE',name,stats['outputs'][name],flush=True)
    # Measure drift away from the eyes without mistaking stillness for successful closure.
    eye=np.zeros((512,512),dtype=bool)
    eye[164:226,132:235]=True
    eye[164:226,277:380]=True
    def delta(views):
        d=np.abs(views['closed']-views['open']).mean(axis=2)
        return {'eye_area_mae':round(float(d[eye].mean()),3),'outside_eye_mae':round(float(d[~eye].mean()),3)}
    stats['reference']=delta({k:rgb(v) for k,v in samples.items()})
    stats[level]=delta(outputs)
    stats['peak_rss_mib']=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (out/'reconstruction.json').write_text(json.dumps(stats,indent=2))
print('CPU_PROBE_OK',json.dumps(stats),flush=True)
