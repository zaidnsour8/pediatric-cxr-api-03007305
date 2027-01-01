"""Sample 500 labelled challenge IDs without replacement before any model evaluation."""
import csv,random,io,time,requests,pydicom
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from pathlib import Path
import numpy as np
base='https://huggingface.co/datasets/Baldezo313/rsna-pneumonia-dataset/resolve/main/'
def get(name):
    for attempt in range(6):
        try:
            r=requests.get(base+name,timeout=45)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt==5: raise
            time.sleep(2**attempt)
def read(pid):
    cache=Path('../rsna')/(pid+'.png')
    if not cache.exists():
        ds=pydicom.dcmread(io.BytesIO(get(paths[pid])))
        im=ds.pixel_array
        assert im.dtype==np.uint8
        if ds.PhotometricInterpretation=='MONOCHROME1': im=255-im
        Image.fromarray(im).resize((224,224),Image.Resampling.BILINEAR).save(cache)
    return np.asarray(Image.open(cache))
if __name__=='__main__':
    Path('../rsna').mkdir(exist_ok=True)
    files=requests.get('https://huggingface.co/api/datasets/Baldezo313/rsna-pneumonia-dataset',timeout=60).json()['siblings']
    paths={Path(item['rfilename']).stem:item['rfilename'] for item in files}
    labels={r['patientId']:int(r['Target']) for r in csv.DictReader(get('stage_2_train_labels.csv').decode().splitlines())}
    ids=random.Random(305).sample(sorted(labels),500)
    with ThreadPoolExecutor(6) as pool:
        X=np.stack(list(pool.map(read,ids)))
    y=np.array([labels[i] for i in ids])
    np.savez('data/external.npz',x=X,y=y,id=ids)
    print(X.shape,y.sum())

