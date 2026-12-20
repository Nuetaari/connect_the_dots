"""Connect-the-dots contour simplification experiment. Python 3.9+."""
import argparse
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw, ImageFont

METHODS = ('uniform', 'douglas_peucker', 'curvature', 'adaptive')
COUNTS = (10,20,30,50,75,100)

def load(path, size):
    im = Image.open(path).convert('RGBA')
    bg = Image.new('RGBA', im.size, 'white'); bg.alpha_composite(im)
    im = bg.convert('RGB'); im.thumbnail((size-32,size-32))
    canvas = Image.new('RGB',(size,size),'white'); canvas.paste(im,((size-im.width)//2,(size-im.height)//2))
    rgb = np.asarray(canvas)
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours: raise ValueError('No foreground contour')
    c = max(contours,key=cv2.contourArea)
    if cv2.contourArea(c)<10: raise ValueError('Foreground too small')
    truth = np.zeros_like(mask); cv2.drawContours(truth,[c],-1,255,-1)
    p = c[:,0,:].astype(float)
    # Stable start at topmost, then leftmost point.
    p = np.roll(p,-np.lexsort((p[:,0],p[:,1]))[0],axis=0)
    return rgb,truth,p

def arc(p):
    return np.r_[0,np.cumsum(np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1))]

def sample(p,k,weights=None):
    a=arc(p); steps=np.diff(a)
    if weights is not None: a=np.r_[0,np.cumsum(steps*weights)]
    targets=np.arange(k)*a[-1]/k
    idx=np.searchsorted(a,targets,side='right')-1
    # Snap to distinct original contour points, filling any duplicates.
    chosen=set(idx.tolist())
    while len(chosen)<k:
        ids=np.array(sorted(chosen)); d=np.min(np.abs(np.arange(len(p))[:,None]-ids),axis=1)
        d=np.minimum(d, np.min(len(p)-np.abs(np.arange(len(p))[:,None]-ids),axis=1))
        chosen.add(int(np.argmax(d)))
    return p[sorted(chosen)]

def select(p,k,method):
    k=min(k,len(p))
    if method=='uniform': return sample(p,k)
    if method=='curvature':
        w=max(2,round(len(p)/100)); u=p-np.roll(p,w,axis=0); v=np.roll(p,-w,axis=0)-p
        cos=np.sum(u*v,axis=1)/np.maximum(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1),1e-9)
        return sample(p,k,1+4*np.arccos(np.clip(cos,-1,1)))
    if method=='douglas_peucker':
        c=p.astype(np.float32).reshape(-1,1,2); lo=0.; hi=arc(p)[-1]; best=p
        for _ in range(30):
            mid=(lo+hi)/2; q=cv2.approxPolyDP(c,mid,True)[:,0,:]
            if len(q)>=3 and abs(len(q)-k)<abs(len(best)-k): best=q
            if len(q)==k: return q
            if len(q)>k: lo=mid
            else: hi=mid
        return best
    # Fixed-budget greedy maximum point-to-segment error, cyclic contour.
    a=arc(p); chosen=set(np.searchsorted(a,np.arange(3)*a[-1]/3,side='right')-1)
    while len(chosen)<k:
        ids=sorted(chosen); best=(-1.,None)
        for i,j in zip(ids,ids[1:]+[ids[0]+len(p)]):
            ix=np.arange(i+1,j)%len(p)
            if not len(ix): continue
            start=p[i]; v=p[j%len(p)]-start; u=p[ix]-start
            t=np.clip(u@v/max(v@v,1e-12),0,1)
            d=np.linalg.norm(u-t[:,None]*v,axis=1); m=int(np.argmax(d))
            if d[m]>best[0]: best=(d[m],int(ix[m]))
        if best[1] is None: break
        chosen.add(best[1])
    return p[sorted(chosen)]

def evaluate(truth,q):
    mask=np.zeros_like(truth); cv2.fillPoly(mask,[np.rint(q).astype(np.int32)],255)
    a=truth>0; b=mask>0; inter=np.count_nonzero(a&b)
    def boundary(m):
        return np.argwhere((m>0)&(cv2.erode(m,np.ones((3,3),np.uint8))==0))
    x,y=boundary(truth),boundary(mask)
    d=cKDTree(y).query(x)[0]; e=cKDTree(x).query(y)[0]
    return mask,[inter/np.count_nonzero(a|b),2*inter/(a.sum()+b.sum()),(d.mean()+e.mean())/2,max(d.max(),e.max()),100*np.mean(a!=b)]

def font(n):
    try: return ImageFont.truetype('DejaVuSans.ttf',n)
    except OSError: return ImageFont.load_default()

def puzzle(q,size):
    # Larger canvas for readable labels; greedy local label placement.
    scale=2; pad=40; im=Image.new('RGB',(size*scale+2*pad,)*2,'white'); d=ImageDraw.Draw(im); f=font(14)
    pts=q*scale+pad; boxes=[]
    for i,(x,y) in enumerate(pts):
        d.ellipse((x-3,y-3,x+3,y+3),fill='black')
        s=str(i+1); box=d.textbbox((0,0),s,font=f); w=box[2]-box[0]+4; h=box[3]-box[1]+4
        options=[]
        for r in (9,16,24,34):
            for angle in np.arange(8)*np.pi/4:
                xx=x+r*np.cos(angle)-w/2; yy=y+r*np.sin(angle)-h/2; b=(xx,yy,xx+w,yy+h)
                overlap=sum(max(0,min(b[2],z[2])-max(b[0],z[0]))*max(0,min(b[3],z[3])-max(b[1],z[1])) for z in boxes)
                hits=np.sum((pts[:,0]>=b[0]-3)&(pts[:,0]<=b[2]+3)&(pts[:,1]>=b[1]-3)&(pts[:,1]<=b[3]+3))
                outside=b[0]<0 or b[1]<0 or b[2]>=im.width or b[3]>=im.height
                options.append((overlap+100*hits+10000*outside+r*.01,b))
        _,b=min(options,key=lambda t:t[0]); boxes.append(b); d.text((b[0]+2,b[1]+2-box[1]),s,fill='black',font=f)
    return im

def sheet(items,path,size):
    im=Image.new('RGB',(size*len(items),size+35),'white'); d=ImageDraw.Draw(im)
    for i,(title,img) in enumerate(items):
        img=img.convert('RGB'); img.thumbnail((size,size)); im.paste(img,(i*size+(size-img.width)//2,35+(size-img.height)//2)); d.text((i*size+8,8),title,fill='black',font=font(15))
    im.save(path)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',type=Path,default=Path('input_ctd')); ap.add_argument('--output',type=Path,default=Path('output_ctd')); ap.add_argument('--size',type=int,default=512); ap.add_argument('--counts',type=int,nargs='+',default=COUNTS); args=ap.parse_args()
    if args.size<64 or min(args.counts)<3: ap.error('size >=64 and counts >=3 required')
    args.input.mkdir(parents=True,exist_ok=True); args.output.mkdir(parents=True,exist_ok=True)
    paths=sorted(p for p in args.input.rglob('*') if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'))
    rows=[]; errors=[]
    for n,path in enumerate(paths):
        print(f'[{n+1}/{len(paths)}] {path}',flush=True)
        try: rgb,truth,p=load(path,args.size)
        except Exception as e: errors.append(f'{path}: {e}'); continue
        name=str(path.relative_to(args.input)); out=args.output/f'{n+1:03d}_{path.stem}'; out.mkdir(exist_ok=True)
        for k in sorted(set(args.counts)):
            recon=[('Input',Image.fromarray(rgb)),('Reference',Image.fromarray(255-truth))]; puzzles=[]
            for method in METHODS:
                t=perf_counter(); q=select(p,k,method); ms=(perf_counter()-t)*1000
                mask,metrics=evaluate(truth,q); rows.append((name,method,k,len(q),*metrics,ms))
                pu=puzzle(q,args.size); pu.save(out/f'{k:03d}_{method}_puzzle.png'); puzzles.append((method,pu))
                line=np.full_like(truth,255); cv2.polylines(line,[np.rint(q).astype(np.int32)],True,0,2)
                Image.fromarray(line).save(out/f'{k:03d}_{method}_connected.png'); recon.append((method,Image.fromarray(255-mask)))
            sheet(recon,out/f'{k:03d}_reconstruction_comparison.png',args.size); sheet(puzzles,out/f'{k:03d}_puzzle_comparison.png',args.size)
    report=['# Connect-the-dots experiment','',f'Images discovered: {len(paths)}; processed: {len(set(r[0] for r in rows))}; cases: {len(rows)}. Resolution: {args.size}.','', 'Reference: filled largest external contour after Otsu thresholding. Holes and internal details excluded. Close the puzzle by connecting the last dot to the first. Timing measures point selection only. Distances in pixels; pixel difference relative to full canvas. DP may return a different actual count; compare actual counts when interpreting results.','', '## Aggregate means','', '| Method | Target | Cases | Actual dots | IoU | Dice | Chamfer | Hausdorff | Pixel diff % | ms |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        for k in sorted(set(args.counts)):
            rr=[r[3:] for r in rows if r[1]==m and r[2]==k]
            if rr: report.append(f'| {m} | {k} | {len(rr)} | '+' | '.join(f'{v:.4f}' for v in np.mean(rr,axis=0))+' |')
    report+=['','## Minimum observed actual dot count reaching IoU threshold','', 'Only tested configurations; not a global minimum.','', '| Image | Method | 90% | 95% | 99% |','|---|---|---:|---:|---:|']
    for name in sorted(set(r[0] for r in rows)):
        for m in METHODS:
            vals=[min((r[3] for r in rows if r[0]==name and r[1]==m and r[4]>=t),default='—') for t in (.9,.95,.99)]
            report.append(f'| {name} | {m} | '+' | '.join(map(str,vals))+' |')
    report+=['','## Per-image results','','| Image | Method | Target | Actual | IoU | Dice | Chamfer | Hausdorff | Pixel diff % | ms |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows: report.append('| '+' | '.join(map(str,r[:4]))+' | '+' | '.join(f'{v:.6f}' for v in r[4:])+' |')
    report+=['','## Skipped images','']+ (errors or ['None.'])
    (args.output/'experiment_results.md').write_text('\n'.join(report)+'\n',encoding='utf-8'); print(f'Completed {len(rows)} cases. Report: {args.output}/experiment_results.md')

if __name__=='__main__': main()
