import io, json, struct
from pathlib import Path
from PIL import Image, ImageOps, ImageFilter
import numpy as np
root=Path('textures')
# Stone from the approved authored wall map, using only the interiors of the blocks.
src=Image.open(root/'wall_albedo.webp').convert('RGB')
w,h=src.size
patch=src.crop((int(w*.11),int(h*.035),int(w*.46),int(h*.215))).resize((512,256),Image.Resampling.LANCZOS)
p=np.asarray(patch).astype(float)
# Mirror the texture around the cylinder to make its seam continuous.
row=np.concatenate((p[:,:256],p[:,:256][:,::-1]),axis=1)
a=np.vstack([row if i%2==0 else row[::-1] for i in range(4)])
rng=np.random.default_rng(42)
a+=rng.normal(0,1.8,a.shape[:2])[:,:,None]
# Horizontal stone-drum joints are subtle; no repeated brick-grid vertical joints.
yy,xx=np.indices(a.shape[:2]); seam=np.ones_like(yy,dtype=float)
for pos in (170,341,512,683,853):
    dist=yy-pos-1.6*np.sin(xx/36+pos)
    seam*=1-.49*np.exp(-(dist/2.5)**2)+.13*np.exp(-((dist-4)/2.3)**2)
a=np.clip(a*seam[:,:,None],0,255).astype('uint8')
Image.fromarray(a).save(root/'column_albedo.webp',quality=92)
lum=np.asarray(Image.fromarray(a).convert('L')).astype(float)/255
height=lum
dx=(np.roll(height,-1,axis=1)-np.roll(height,1,axis=1))*2
dy=(np.roll(height,-1,axis=0)-np.roll(height,1,axis=0))*2
normal=np.stack((-dx,dy,np.ones_like(dx)),axis=-1);normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
Image.fromarray(((normal*.5+.5)*255).astype('uint8')).save(root/'column_normal.webp',lossless=True)
Image.fromarray(np.clip(218+(1-lum)*27,0,255).astype('uint8')).save(root/'column_roughness.webp',lossless=True)
Image.fromarray(np.clip(190+lum*65,0,255).astype('uint8')).save(root/'column_ao.webp',lossless=True)
# Preserve original GLBs: repack copies with smaller embedded textures, no geometry change.
for name in ('altar','sun','column'):
    path=Path('models')/(name+'.glb')
    raw=path.read_bytes(); magic,version,total=struct.unpack_from('<4sII',raw)
    assert magic==b'glTF' and version==2
    n,typ=struct.unpack_from('<I4s',raw,12); doc=json.loads(raw[20:20+n])
    off=20+n; blen,btyp=struct.unpack_from('<I4s',raw,off); old=raw[off+8:off+8+blen]
    images={i['bufferView']:i for i in doc.get('images',[]) if 'bufferView' in i}
    out=bytearray()
    for j,v in enumerate(doc['bufferViews']):
        st=v.get('byteOffset',0); data=old[st:st+v['byteLength']]
        if j in images:
            im=Image.open(io.BytesIO(data)); im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            buf=io.BytesIO()
            if im.mode in ('RGBA','LA') or 'transparency' in im.info:
                im.convert('RGBA').save(buf,format='PNG',optimize=True);images[j]['mimeType']='image/png'
            else:
                im.convert('RGB').save(buf,format='JPEG',quality=87,optimize=True);images[j]['mimeType']='image/jpeg'
            data=buf.getvalue()
        while len(out)%4: out.append(0)
        v['byteOffset']=len(out); v['byteLength']=len(data);out.extend(data)
    while len(out)%4:out.append(0)
    doc['buffers'][0]['byteLength']=len(out)
    js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4)
    dst=path.with_name(name+'_web.glb')
    dst.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(out))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(out),b'BIN\x00')+out)
    print(name, len(raw),dst.stat().st_size)
