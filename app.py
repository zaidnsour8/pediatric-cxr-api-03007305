from flask import Flask,request,jsonify
from PIL import Image
from werkzeug.exceptions import HTTPException
import numpy as np
import base64,io,json,onnxruntime as ort
from pathlib import Path
from itertools import count
import sys,time

# Record aggregate process measurements only. Never log images or scores.
requests_served=count(1)
def record_usage():
    n=next(requests_served)
    if sys.platform.startswith("linux") and n % 100 == 1:
        import resource
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"cxr_resources predictions={n} peak_rss_KiB={peak} cpu_seconds={time.process_time():.4f}",flush=True)


app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=8*1024*1024
cfg=json.loads(Path('model/preprocess.json').read_text())
options=ort.SessionOptions()
options.intra_op_num_threads=4
session=ort.InferenceSession('model/int8.onnx',options,providers=['CPUExecutionProvider'])
warning='Educational use only. Not for clinical use.'

@app.errorhandler(HTTPException)
def error(e):
    return jsonify(error=e.name),e.code

def decode(value):
    raw=base64.b64decode(value,validate=True)
    with Image.open(io.BytesIO(raw),formats=['JPEG','PNG']) as im:
        if im.width*im.height>16000000 or getattr(im,'n_frames',1)!=1:
            raise ValueError()
        size=cfg['size']
        x=np.asarray(im.convert('L').resize((size,size),Image.Resampling.BILINEAR),np.float32)/255
    mean,std=[np.array(cfg[k],np.float32)[None,:,None,None] for k in ('mean','std')]
    return (x[None,None]-mean)/std

@app.post('/predict')
def predict():
    if not request.is_json: return jsonify(error='Expected application/json'),415
    body=request.get_json(silent=True)
    if not isinstance(body,dict) or set(body)!={'image'} or not isinstance(body['image'],str):
        return jsonify(error='Provide one image string'),400
    try: x=decode(body['image'])
    except Exception: return jsonify(error='Invalid base64 PNG or JPEG'),400
    try:
        a,b=session.run(None,{'image':x})[0][0]
        p=float(1/(1+np.exp(float(a-b))))
        if not np.isfinite(p): raise ValueError()
    except Exception: return jsonify(error='Prediction unavailable'),500
    record_usage()
    return jsonify(label=cfg['classes'][int(p>=cfg['threshold'])],pneumonia_score=p,warning=warning)

if __name__=='__main__':
    app.run(host='127.0.0.1',port=7860)
