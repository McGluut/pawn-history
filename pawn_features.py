"""NumPy CPU port of d3xvn/pawn's public weights. Same learned parameters."""
import json
import struct
from pathlib import Path
import numpy as np
from scipy.special import erf, expit

def load_weights(path):
    with open(path,'rb') as f:
        n,=struct.unpack('<Q',f.read(8))
        h=json.loads(f.read(n)); raw=f.read()
    w={}
    for k,item in h.items():
        if k=='__metadata__': continue
        a,b=item['data_offsets']; d=item['dtype']
        if d=='BF16':
            x=(np.frombuffer(raw[a:b],dtype='<u2').astype('uint32')<<16).view('float32')
        elif d=='F32':
            x=np.frombuffer(raw[a:b],dtype='<f4')
        else: raise ValueError(d)
        w[k]=x.reshape(item['shape'])
    return w

def gelu(x): return x*(1+erf(x*np.float32(0.7071067811865476)))*np.float32(.5)

def bf16(x):
    u=x.view(np.uint32)
    return ((u+np.uint32(0x7fff)+((u>>16)&1))&np.uint32(0xffff0000)).view(np.float32)

class Model:
    def __init__(self, path, round_bf16=False):
        path = str(path)
        self.cfg=json.loads(Path(path+'.json').read_text())
        self.w=load_weights(path+'.safetensors'); self.round=bf16 if round_bf16 else lambda z:z
    def lin(self,x,k,cast=True):
        z=x@self.w[k+'.weight'].T
        if k+'.bias' in self.w: z=z+self.w[k+'.bias']
        return self.round(z) if cast else z
    def rms(self,x,k,cast=True):
        z=(x/np.sqrt((x*x).mean(-1,keepdims=True)+np.float32(1e-5)))*self.w[k+'.weight']
        return self.round(z) if cast else z
    def layer(self,x,k):
        mu=x.mean(-1,keepdims=True); y=x-mu
        return self.round((y/np.sqrt((y*y).mean(-1,keepdims=True)+np.float32(1e-5)))*self.w[k+'.weight']+self.w[k+'.bias'])
    def hidden(self,pieces,aux):
        w=self.w; c=self.cfg; B=len(pieces); T=64; D=c['dim']; H=c['heads']; P=D//H; M=c['gab_templates']; G=c['gab_pool']
        x=self.round(w['piece.weight'][pieces]+w['square']+(w['castle.weight'][aux[:,0]]+w['ep.weight'][aux[:,1]])[:,None])
        factor=np.float32(P**-.5)
        for i in range(c['layers']):
            j=f'blocks.{i}.'
            y=self.rms(x,j+'n1')
            q,k,v=self.lin(y,j+'qkv').reshape(B,T,3,H,P).transpose(2,0,3,1,4)
            q=self.rms(q,j+'qn'); k=self.rms(k,j+'kn')
            g=j+'gab.'
            pool=self.round(y.reshape(B,T,G,-1).mean(-1)).reshape(B,-1)
            z=self.layer(self.round(gelu(self.lin(pool,g+'compress'))),g+'norm1')
            z=self.layer(self.round(gelu(self.lin(z,g+'mix'))).reshape(B,H,M),g+'norm2')
            bias=self.lin(z,'templates').reshape(B,H,T,T)
            a=(q@k.swapaxes(-1,-2))*factor+bias
            a=np.exp(a-a.max(axis=-1,keepdims=True))
            a=a/a.sum(axis=-1,keepdims=True)
            out=self.round(a@v).transpose(0,2,1,3).reshape(B,T,D)
            x=self.round(x+self.lin(out,j+'proj'))
            g,u=np.split(self.lin(self.rms(x,j+'n2'),j+'up'),2,axis=-1)
            x=self.round(x+self.lin(self.round(self.round(g*expit(g))*u),j+'down'))
        return self.rms(x,'norm',False)

    def __call__(self,pieces,aux):
        x=self.hidden(pieces,aux)
        p=self.lin(x,'pq',False) @ self.lin(x,'pk',False).swapaxes(-1,-2)
        return p.reshape(len(x),-1)*np.float32(self.cfg['policy_dim']**-.5)
