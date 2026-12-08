from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageOps
import torch, torch.nn as nn, torch.nn.functional as F
import cv2, numpy as np, math, json
device='cpu'

S=160
def encoder(ch):
    layers=[]
    for out in (24,48,96,128):
        layers.extend([nn.Conv2d(ch,out,4,2,1),nn.LeakyReLU(.2)])
        ch=out
    return nn.Sequential(*layers)

def compose(bg,layer):
    return layer[:,:3]+bg*(1-layer[:,3:])

class Placement(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(encoder(8),nn.AdaptiveAvgPool2d(4),nn.Flatten(),nn.Linear(128*16,128),nn.LeakyReLU(.2))
        self.head=nn.Linear(128,4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    def forward(self,bg,mask,layer):
        # Input includes the current composite, original scene, paper mask and pen alpha.
        inp=torch.cat([compose(bg,layer),bg,mask,layer[:,3:]],1)
        return self.head(self.features(inp)).tanh()

class STGAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.steps=nn.ModuleList([Placement(),Placement()])
    def forward(self,bg,mask,original):
        n=len(bg)
        total=torch.eye(3,device=bg.device).expand(n,3,3)
        layer=original
        moves=[]
        axis=(torch.arange(S,device=bg.device)+.5)*2/S-1
        for step in self.steps:
            delta=step(bg,mask,layer)
            moves.append(delta)
            dx,dy,angle,zoom=delta.unbind(1)
            alpha=layer[:,3]
            mass=alpha.sum((1,2)).clamp_min(1)
            cx=(alpha*axis).sum((1,2))/mass
            cy=(alpha*axis[:,None]).sum((1,2))/mass
            # Inverse sampling around the current pen center
            u,v=cx+.09*dx,cy+.09*dy
            c=torch.cos(.23*angle)*torch.exp(-.08*zoom)
            s=torch.sin(.23*angle)*torch.exp(-.08*zoom)
            zero=torch.zeros_like(c)
            mat=torch.stack([c,s,cx-c*u-s*v,-s,c,cy+s*u-c*v,zero,zero,zero+1],1).view(n,3,3)
            total=total@mat
            grid=F.affine_grid(total[:,:2],original.shape,align_corners=False)
            layer=F.grid_sample(original,grid,align_corners=False)
        return total[:,:2]



@lru_cache(maxsize=1)
def load_model():
    model=STGAN()
    model.load_state_dict(torch.load(Path(__file__).with_name('generator_0350.pt'),map_location='cpu',weights_only=True),strict=True)
    return model.eval()

def segment(rgb,ispen):
    h,w=rgb.shape[:2]
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if ispen:
        lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(float)
        rim=np.concatenate([lab[0],lab[-1],lab[:,0],lab[:,-1]])
        delta=np.linalg.norm(lab-np.median(rim,axis=0),axis=2)
        binary=(delta>max(22,np.percentile(np.linalg.norm(rim-np.median(rim,axis=0),axis=1),70)+8)).astype('uint8')*255
    else:
        binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    k=max(3,int(min(h,w)*.009)|1)
    binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    choices=[]
    for c in cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        (x,y),(a,b),_=cv2.minAreaRect(c)
        ratio=max(a,b)/max(1,min(a,b))
        area=cv2.contourArea(c)/(h*w)
        if ispen and not (.001<area<.35 and ratio>2.5):continue
        if not ispen and not (.06<area<.96):continue
        choices.append((area/(1+6*((x/w-.5)**2+(y/h-.5)**2)),c))
    assert choices,'No clear object found. Retry with stronger contrast or use a transparent pen PNG.'
    contour=max(choices,key=lambda t:t[0])[1]
    if not ispen:contour=cv2.convexHull(contour)
    return cv2.drawContours(np.zeros_like(binary),[contour],-1,255,-1)

def read_photo(path):
    with Image.open(path) as im:
        pic=ImageOps.exif_transpose(im).convert('RGBA')
        pic.thumbnail((1400,1400))
        return np.array(pic)

@torch.inference_mode()
def predict(pen_path,paper_path,shadow=0.2,paper_mask=None,edge=False):
    if not 0<=shadow<=0.5: raise ValueError('Use a shadow value from 0 to 0.5')
    G=load_model()
    pen=read_photo(pen_path)
    scene=read_photo(paper_path)[:,:,:3].copy()
    alpha=pen[:,:,3]
    if alpha.min()==255:alpha=segment(pen[:,:,:3].copy(),True)
    cut=Image.fromarray(pen)
    cut.putalpha(Image.fromarray(alpha))
    assert cut.getbbox(),'Empty pen mask'
    cut=cut.crop(cut.getbbox())
    N=800
    photo=ImageOps.contain(Image.fromarray(scene),(N,N))
    offset=((N-photo.width)//2,(N-photo.height)//2)
    bg=Image.new('RGB',(N,N),(127,127,127))
    bg.paste(photo,offset)
    mask=Image.new('L',(N,N))
    if paper_mask is None:
        region=Image.fromarray(segment(np.array(photo),False))
    else:
        with Image.open(paper_mask) as src:
            region=ImageOps.exif_transpose(src).convert('L').resize(photo.size,Image.Resampling.NEAREST)
    mask.paste(region,offset)
    M=np.array(mask)>127
    if not M.any():raise ValueError('Empty paper mask')
    @torch.no_grad()
    def paste(edge=False):
        ys,xs=np.where(M)
        scale=.60*math.sqrt(len(xs))/math.hypot(*cut.size)
        def init(cx,cy,scale):
            w,h=[max(2,round(v*scale)) for v in cut.size]
            x,y=round(cx-w/2),round(cy-h/2)
            if x<0 or y<0 or x+w>N or y+h>N:return None
            a=np.array(cut.resize((w,h),Image.Resampling.LANCZOS),dtype=np.float32)/255
            a[:,:,:3]*=a[:,:,3:]
            layer=np.zeros((N,N,4),np.float32)
            layer[y:y+h,x:x+w]=a
            return layer
        def spill(a):
            return float(a[:,:,3][~M].sum()/max(1e-8,a[:,:,3].sum()))
        first=init(xs.mean(),ys.mean(),scale)
        assert first is not None and first[:,:,3].sum()>1,'Center the paper and retry.'
        if edge:
            # Pick an unclipped example near 12% spill without querying the network.
            yy,xx=np.where(first[:,:,3]>0)
            weights=first[yy,xx,3]
            best=None
            for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)]:
                for d in range(5,N,5):
                    X,Y=xx+dx*d,yy+dy*d
                    if X.min()<offset[0] or Y.min()<offset[1] or X.max()>=offset[0]+photo.width or Y.max()>=offset[1]+photo.height:break
                    f=float(weights[~M[Y,X]].sum()/weights.sum())
                    if .03<f<.45 and (best is None or abs(f-.12)<best[0]):
                        best=(abs(f-.12),dx*d,dy*d)
            if best is None:return None
            first=np.roll(first,(best[2],best[1]),axis=(0,1))
        initial=spill(first)
        chosen=first
        method='Initial placement preserved'
        proposed=None
        if initial>.01:
            def tensor(a):
                return torch.from_numpy(a).permute(2,0,1)[None].to(device)
            def small(a):return F.interpolate(tensor(a),size=(S,S),mode='area')
            theta=G(small(np.array(bg,dtype=np.float32)/255),small(M.astype(np.float32)[:,:,None]).round(),small(first))
            layer=tensor(first)
            grid=F.affine_grid(theta,layer.shape,align_corners=False)
            candidate=F.grid_sample(layer,grid,align_corners=False)[0].permute(1,2,0).cpu().numpy()
            proposed=spill(candidate)
            ratio=candidate[:,:,3].sum()/first[:,:,3].sum()
            x0,y0=offset
            def intact(a):
                yy,xx=np.nonzero(a[:,:,3]>.001)
                return len(xx)>0 and xx.min()>x0 and yy.min()>y0 and xx.max()<x0+photo.width-1 and yy.max()<y0+photo.height-1
            usable=.8<ratio<1.2 and intact(candidate) and proposed<initial
            if usable and proposed<=.01:
                chosen=candidate
                method='ST-GAN correction'
            else:
                # Search outward from the learned result for a small in-frame translation.
                if usable:
                    yy,xx=np.nonzero(candidate[:,:,3]>0)
                    weights=candidate[yy,xx,3]
                    for radius in range(1,61):
                        options=[]
                        for angle in np.arange(16)*math.pi/8:
                            dx,dy=round(radius*math.cos(angle)),round(radius*math.sin(angle))
                            X,Y=xx+dx,yy+dy
                            if X.min()<x0 or Y.min()<y0 or X.max()>=x0+photo.width or Y.max()>=y0+photo.height:continue
                            f=weights[~M[Y,X]].sum()/weights.sum()
                            if f<=.01:options.append((f,dx,dy))
                        if options:
                            _,dx,dy=min(options)
                            chosen=np.roll(candidate,(dy,dx),axis=(0,1))
                            method=f'ST-GAN + rule shift ({dx}, {dy}) px'
                            break
            if spill(chosen)>.01:
                method='Geometric fallback' 
                dist=cv2.distanceTransform(M.astype('uint8'),cv2.DIST_L2,5)
                y,x=np.unravel_index(dist.argmax(),dist.shape)
                for factor in [1,.9,.8,.7,.6,.5]:
                    chosen=init(int(x),int(y),scale*factor)
                    if chosen is not None and spill(chosen)<=.01:break
                else:raise ValueError('No reliable fit. Check masks and try a flatter sheet.')

        return first, candidate if proposed is not None else None, chosen, method


    def render(a,strength):
        alpha=a[:,:,3]
        soft=cv2.GaussianBlur(alpha,(0,0),4)
        soft=cv2.warpAffine(soft,np.float32([[1,0,3],[0,1,5]]),(N,N))
        contact=cv2.GaussianBlur(alpha,(0,0),1.6)
        shade=1-strength*(soft+.6*contact)*M
        rgb=np.asarray(bg)*shade[:,:,None]*(1-alpha[:,:,None])+255*a[:,:,:3]
        x,y=offset
        return Image.fromarray(np.clip(rgb,0,255).astype('uint8')).crop((x,y,x+photo.width,y+photo.height))

    result=paste(edge)
    if result is None:raise ValueError('No unclipped challenge possible')
    initial,raw,chosen,method=result
    def pct(a):
        return None if a is None else float(100*a[:,:,3][~M].sum()/max(1e-8,a[:,:,3].sum()))
    box=(*offset,offset[0]+photo.width,offset[1]+photo.height)
    return render(chosen,shadow),dict(method=method,model_used=raw is not None,initial_outside_pct=pct(initial),raw_outside_pct=pct(raw),final_outside_pct=pct(chosen)),mask.crop(box)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('pen')
    p.add_argument('paper')
    p.add_argument('--mask')
    p.add_argument('--edge',action='store_true')
    p.add_argument('--output',default='result.png')
    args=p.parse_args()
    image,info,mask=predict(args.pen,args.paper,paper_mask=args.mask,edge=args.edge)
    image.save(args.output)
    mask.save(Path(args.output).with_suffix('.mask.png'))
    print(json.dumps(info,indent=2))
