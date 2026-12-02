#!/usr/bin/env python3
"""Independent Torch checks for H3 Image. Uses cached weights; never downloads.

Decoder equations follow ComfyUI 89f6f3d5e3c60deb13d82573bd1aeb85908f12e7,
comfy/ldm/minimax/vae.py (MiniMaxH3ImageVAE, ViT3DDecoder, TransformerBlock).
Run the Rust dump first, then: python scripts/image_reference.py target/image-reference
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import try_to_load_from_cache
from safetensors import safe_open


def decoder_reference():
    path=try_to_load_from_cache('Comfy-Org/MiniMax-H3-Image','vae/minimax_h3_image_vae_fp16.safetensors')
    if not isinstance(path,str): raise FileNotFoundError('image VAE is not cached')
    torch.set_num_threads(8)
    with safe_open(path,framework='pt',device='cpu') as ck:
        w=lambda name: ck.get_tensor(name).float()
        linear=lambda x,name: F.linear(x.half().float(),w(name+'.weight'),w(name+'.bias'))
        norm=lambda x,name: F.rms_norm(x,(x.shape[-1],),w(name+'.weight'),1e-5)
        z=torch.tensor([((i*13%97)-48)/48 for i in range(24*4*6)]).reshape(24,4*6)
        x=F.linear(z.T,w('post_quant_conv.weight').reshape(24,24),w('post_quant_conv.bias')).half().float()
        x=linear(x,'decoder.x_embedder')
        x=torch.cat([x,w('decoder.register_tokens')[0],torch.zeros(1,1024)])
        yy,xx=torch.meshgrid(torch.arange(4,dtype=torch.float64),torch.arange(6,dtype=torch.float64),indexing='ij')
        pos=torch.stack([2*((yy+0.5)/4)-1,2*((xx+0.5)/6)-1],-1).reshape(24,2)
        freq=100.0**(-torch.arange(8,dtype=torch.float64)/8)
        angle=(2*torch.pi*pos[:,:,None]*freq).reshape(24,16)
        cos=torch.cat([angle.cos().float(),torch.ones(5,16)])[:,None,:]
        sin=torch.cat([angle.sin().float(),torch.zeros(5,16)])[:,None,:]
        def rotary(v):
            v=F.rms_norm(v,(64,),None,1e-5)
            a,b=v[:,:,:16],v[:,:,16:32]
            return torch.cat([a*cos-b*sin,b*cos+a*sin,v[:,:,32:]],-1)
        for i in range(24):
            p=f'decoder.transformer_blocks.{i}'
            q,k,v=linear(norm(x,p+'.norm1'),p+'.attn.to_qkv').reshape(-1,16,192).chunk(3,-1)
            q,k=rotary(q),rotary(k)
            q,k,v=(t.half().float().transpose(0,1) for t in (q,k,v))
            a=F.scaled_dot_product_attention(q,k,v).transpose(0,1).reshape(-1,1024)
            x=x+linear(a,p+'.attn.to_out')*w(p+'.scale1')
            gate,up=linear(norm(x,p+'.norm2'),p+'.ff.w1').chunk(2,-1)
            x=x+linear(F.silu(gate)*up,p+'.ff.w2')*w(p+'.scale2')
        x=F.layer_norm(x,(1024,),w('decoder.norm_out.weight'),w('decoder.norm_out.bias'),1e-5)
        x=linear(x,'decoder.proj_out').half().float()[:24]
        return x.reshape(4,6,3,16,16).permute(2,0,3,1,4).reshape(3,64,96).numpy()


def encoder_reference():
    import json
    path=try_to_load_from_cache('Comfy-Org/MiniMax-H3-Image','vae/minimax_h3_image_vae_fp16.safetensors')
    torch.set_num_threads(8)
    with safe_open(path,framework='pt',device='cpu') as ck:
        w=lambda name: ck.get_tensor(name).float()
        narrow=lambda x:x.half().float()
        def conv(x,name,stride=1,pad=(1,1,1,1),residual=None):
            weight=w(name+'.weight')[:,:,-1]
            out=F.conv2d(F.pad(x,pad,mode='reflect') if any(pad) else x,weight,w(name+'.bias'),stride=stride)
            if residual is not None:out=out+residual
            return narrow(out)
        def norm(x,name):return narrow(F.silu(F.group_norm(x,32,w(name+'.weight'),w(name+'.bias'),1e-6)))
        x=torch.tensor([((i*17+i//13)%256)/255 for i in range(64*96*3)]).reshape(64,96,3).permute(2,0,1)[None]
        x=narrow((x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None])
        x=conv(x,'encoder.conv_in')
        for level in range(6):
            for block in range(2):
                p=f'encoder.down.{level}.block.{block}'
                h=conv(norm(x,p+'.norm1'),p+'.conv1')
                residual=conv(x,p+'.nin_shortcut',pad=(0,0,0,0)) if p+'.nin_shortcut.weight' in ck.keys() else x
                x=conv(norm(h,p+'.norm2'),p+'.conv2',residual=residual)
            p=f'encoder.down.{level}.downsample.conv'
            if p+'.weight' in ck.keys():
                x=conv(x,p,stride=2,pad=(0,1,0,1))
        x=conv(norm(x,'encoder.norm_out'),'encoder.conv_out')
        moments=conv(x,'quant_conv',pad=(0,0,0,0))
        mean,logvar=moments.chunk(2,1)
        noise=torch.randn(mean.shape,generator=torch.Generator().manual_seed(42))
        stats=json.loads((Path(__file__).resolve().parents[1]/'tests/fixtures/image/host.json').read_text())['stats']
        center=narrow(torch.tensor(stats['LATENTS_MEAN']))[None,:,None,None]
        scale=narrow(torch.tensor(stats['LATENTS_STD']))[None,:,None,None]
        return ((mean+torch.exp(0.5*logvar.clamp(-30,20))*noise-center)/scale).numpy()


def check_heads(directory):
    import json
    path=try_to_load_from_cache('Comfy-Org/MiniMax-H3-Image','diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors')
    with safe_open(path,framework='pt',device='cpu') as ck:
        grid=json.loads(ck.metadata()['config'])['transformer']['pdd_sigmas']
        rows=ck.get_tensor('final_layer.video_out.weight').reshape(6,96,5376)
        for start,stop in [(0,1),(3,4),(1,4),(0,6)]:
            dt=torch.tensor([grid[k]-grid[k+1] for k in range(start,stop)],dtype=torch.float32)
            coefficients=dt/dt.sum()
            first=max(start,1)
            expected=rows[0]+torch.einsum('n,noi->oi',coefficients[first-start:],rows[first:stop])
            actual=np.fromfile(directory/f'head-{start}-{stop}.f32',dtype=np.float32).reshape(96,5376)
            np.testing.assert_allclose(actual,expected.numpy(),atol=2e-6,rtol=2e-6)
    print('image PDD heads: all interval comparisons passed')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args()
    expected=decoder_reference(); actual=np.fromfile(args.directory/'decoder.f32',dtype=np.float32).reshape(expected.shape)
    rmse=float(np.sqrt(np.mean((actual-expected)**2))); relative=rmse/float(np.sqrt(np.mean(expected**2)))
    maximum=float(np.max(np.abs(actual-expected)))
    print(f'image decoder: nrmse={relative:.6g}, max_abs={maximum:.6g}')
    np.save(args.directory/'decoder-reference.npy',expected)
    if not np.isfinite(actual).all() or relative>0.002: raise SystemExit('decoder parity failed')
    expected=encoder_reference();actual=np.fromfile(args.directory/'encoder.f32',dtype=np.float32).reshape(expected.shape)
    error=float(np.sqrt(np.mean((actual-expected)**2))/np.sqrt(np.mean(expected**2)))
    print(f'image encoder: nrmse={error:.6g}')
    if not np.isfinite(actual).all() or error>0.002:raise SystemExit('encoder parity failed')
    check_heads(args.directory)

if __name__=='__main__': main()
