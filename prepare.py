import zipfile,re,hashlib,io,csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

def decode(name):
    with Image.open(io.BytesIO(z.read(name))) as im:
        return np.array(im.convert('L').resize((224,224),Image.Resampling.BILINEAR))

with zipfile.ZipFile('../chest.zip') as z, ThreadPoolExecutor(5) as pool:
    names=sorted(n for n in z.namelist() if n.count('/')==3 and n.endswith('.jpeg'))
    assert len(names)==5856
    rows=[]
    seen={}
    images=[]
    for n,x in zip(names,pool.map(decode,names)):
        label=int('PNEUMONIA' in n)
        pid=re.match(r'(person[0-9]+|(?:NORMAL2-)?IM-[0-9]+)',n.split('/')[-1]).group()
        key=hashlib.sha256(x.tobytes()).hexdigest()
        if key in seen:
            assert label==seen[key]
            continue
        seen[key]=label
        images.append(x)
        rows.append((n,pid,label))
groups=dict((g,y) for n,g,y in rows)
def split(ids,f):
    return train_test_split(ids,test_size=f,random_state=305,stratify=[groups[i] for i in ids])
train,other=split(sorted(groups),.3)
val,test=split(other,.5)
assign={i:k for k,ids in [('train',train),('val',val),('test',test)] for i in ids}
with open('data/manifest.csv','w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['file','group','label','split'])
    for n,g,y in rows: out.writerow([n,g,y,assign[g]])
np.savez('data/internal.npz',x=np.array(images),y=[r[2] for r in rows],split=[assign[g] for n,g,y in rows])
print(len(images),len(groups))
