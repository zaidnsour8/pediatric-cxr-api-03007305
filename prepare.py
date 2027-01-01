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
# Check the exported split manifest.
from collections import Counter

counts = {name: Counter() for name in ("train", "val", "test")}
group_split = {}
with open("data/manifest.csv", newline="", encoding="utf-8-sig") as source:
    for row in csv.DictReader(source):
        group = row["group"].strip()
        part = row["split"]
        label = row["label"]
        if not group or part not in counts or label not in ("0", "1"):
            raise ValueError("Invalid manifest row")
        previous = group_split.setdefault(group, part)
        if previous != part:
            raise ValueError(f"Group {group} occurs in {previous} and {part}")
        counts[part][label] += 1

for part, c in counts.items():
    if not c["0"] or not c["1"]:
        raise ValueError(f"Missing class in {part}")
    print(part, "normal", c["0"], "pneumonia", c["1"], "total", sum(c.values()))
print("No group overlap. Unique groups:", len(group_split))
np.savez('data/internal.npz',x=np.array(images),y=[r[2] for r in rows],split=[assign[g] for n,g,y in rows])
print(len(images),len(groups))
