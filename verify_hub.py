from pathlib import Path
import requests,onnxruntime as ort,numpy as np,json
base="https://huggingface.co/ZaidRNsour/pediatric-cxr-densenet121-03007305/resolve/d3f1ff7dcc9082affbc7b9394e94407b5057e7ca/"
for name in ['preprocess.json','fp32.onnx','int8.onnx']:
    r=requests.get(base+name,timeout=90)
    r.raise_for_status()
    assert r.content==Path('model',name).read_bytes()
    print(name,len(r.content),'bytes matched')
    if name.endswith('json'):
        config=r.json()
        continue
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    session=ort.InferenceSession(r.content,options,providers=['CPUExecutionProvider'])
    d=np.load('data/internal.npz')
    mean,std=[np.array(config[k],np.float32)[None,:,None,None] for k in ('mean','std')]
    preds=[int(session.run(None,{'image':(im[None,None].astype('float32')/255-mean)/std})[0].argmax()) for im in d['x'][d['split']=='test'][:12]]
    print(name,preds)
    assert set(preds)=={0,1}


