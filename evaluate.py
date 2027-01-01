import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader,quantize_static,QuantType,QuantFormat
from train import *
ext=np.load('data/external.npz')
sets={'test':(x[test],y[test]),'external':(ext['x'],ext['y'])}
def inputs(images,kind='full'):
    v=images[:,None].astype('float32')/255
    if kind=='masked':
        a,b,c,d=cfg['box']
        mask=np.zeros((224,224),np.float32)
        mask[b:d,a:c]=1
        v*=mask
    mean,std=[np.array(cfg[k],np.float32)[None,:,None,None] for k in ('mean','std')]
    return (v-mean)/std
class Calibration(CalibrationDataReader):
    def __init__(self):
        ids=np.random.default_rng(305).choice(train,32,replace=False)
        self.it=iter([{'image':inputs(x[[i]])} for i in ids])
    def get_next(self):
        return next(self.it,None)
def predict(model,z):
    out=model.run(None,{'image':z})[0][0]
    return 1/(1+np.exp(out[0]-out[1]))
results={}
for kind in ('masked','full'):
    net=network()
    net.load_state_dict(torch.load('model/'+kind+'.pt',map_location='cpu',weights_only=True))
    net.eval().to(device)
    with torch.no_grad():
        results[kind]={}
        for s,(images,labels) in sets.items():
            probs=torch.cat([net(torch.from_numpy(inputs(images[i:i+32],kind)).to(device)).softmax(1)[:,1] for i in range(0,len(images),32)])
            results[kind][s]=metrics(labels,probs.cpu().numpy())
        print(kind,results[kind],flush=True)
Path('evaluation.json').write_text(json.dumps(results,indent=2))
fp='model/fp32.onnx'
q='model/int8.onnx'
torch.onnx.export(net.cpu(),torch.zeros(1,3,224,224),fp,opset_version=17,input_names=['image'],output_names=['logits'],dynamo=False)
quantize_static(fp,q,Calibration(),quant_format=QuantFormat.QDQ,nodes_to_exclude=['/features/conv0/Conv'],activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=['Conv','Gemm'])
for path in [fp,q]:
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    session=ort.InferenceSession(path,opts,providers=['CPUExecutionProvider'])
    valid=np.array([predict(session,inputs(x[[i]])) for i in val[:120]])
    print('validation',metrics(y[val[:120]],valid),flush=True)
    entry={'bytes':Path(path).stat().st_size}
    for s,(images,labels) in sets.items():
        probs=[]
        times=[]
        for im in images:
            start=time.perf_counter()
            probs.append(predict(session,inputs(im[None])))
            times.append((time.perf_counter()-start)*1000)
        entry[s]=metrics(labels,np.array(probs))
        if s=='test': entry.update(mean_ms=float(np.mean(times[1:101])),p95_ms=float(np.percentile(times[1:101],95)))
    results[Path(path).stem]=entry
    print(path,entry,flush=True)
    Path('evaluation.json').write_text(json.dumps(results,indent=2))



