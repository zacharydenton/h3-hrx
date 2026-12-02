#!/usr/bin/env python3
"""Regenerate CPU fixtures using a ComfyUI checkout at the pinned revision.
Usage: python scripts/image_fixture.py /path/to/ComfyUI
No model execution or downloads; requires Torch, NumPy and Pillow.
"""
import argparse
import ast
import json
import math
from pathlib import Path
import numpy as np
import torch
from PIL import Image

REVISION='89f6f3d5e3c60deb13d82573bd1aeb85908f12e7'

def main():
    p=argparse.ArgumentParser();p.add_argument('comfyui',type=Path);args=p.parse_args()
    model=args.comfyui/'comfy/ldm/minimax/model.py'
    tree=ast.parse(model.read_text())
    names={'_axis_from_sqrt_area','_frame_grid','_video_t_spans','_video_t_grid','_ref_t_span','_audio_grid','_video_grid','PackedLayout'}
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    ns={'torch':torch,'math':math,'FRAME_PER_TOKEN':(1,4,4,4,4),'FRAME_RESCALE':5/3}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(model),'exec'),ns)
    layout=ns['PackedLayout'](7,1,8,12,0,refs=[{'kind':'image','latent_h':4,'latent_w':6},{'kind':'image','latent_h':8,'latent_w':4}])
    grid=torch.tensor([1.,0.9675236940383911,0.8875485062599182,0.75,0.5327739119529724,0.23200887441635132,0.]).flip(0)
    ts=(torch.arange(1,1001)/1000)*1000
    pos=(ts/1000).clamp(0,1)*6;i=pos.floor().long().clamp(max=5)
    sigmas=torch.lerp(grid[i],grid[i+1],pos-i)
    schedules={str(n):[float(sigmas[-(1+int(x*1000/n))]) for x in range(n)]+[0.] for n in [1,3,6,9]}
    noise=torch.randn(96,generator=torch.Generator().manual_seed(42)).tolist()
    rgb=np.array([(i*71+i//17*13)%256 for i in range(37*53*3)],dtype=np.uint8).reshape(53,37,3)
    resized=np.asarray(Image.fromarray(rgb).resize((64,96),Image.Resampling.LANCZOS)).reshape(-1).tolist()
    vae=ast.parse((args.comfyui/'comfy/ldm/minimax/vae.py').read_text())
    stats={n.targets[0].id:ast.literal_eval(n.value) for n in vae.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['LATENTS_MEAN','LATENTS_STD']}
    dest=Path(__file__).resolve().parents[1]/'tests/fixtures/image/host.json'
    dest.write_text(json.dumps({'comfyui_revision':REVISION,'torch':torch.__version__,'schedules':schedules,'posterior_noise':noise,'lanczos':resized,'positions':layout.position_ids.flatten().tolist(),'stats':stats}))

if __name__=='__main__': main()
