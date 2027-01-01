"""Run from the project directory with the prepared data."""
import torch, timm, time, json, psutil
from torch import nn
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from PIL import Image
import numpy as np
from pathlib import Path
cfg=dict(size=224,mean=[.485,.456,.406],std=[.229,.224,.225],box=[28,20,196,204],threshold=.5,classes=['NORMAL','PNEUMONIA'])
Path('model/preprocess.json').write_text(json.dumps(cfg,indent=2))
device='cuda' if torch.cuda.is_available() else 'cpu'
data=np.load('data/internal.npz')
x,y,split=data['x'],data['y'],data['split']
train,val,test=[np.flatnonzero(split==s) for s in ('train','val','test')]
def metrics(y,p):
    tn,fp,fn,tp=confusion_matrix(y,p>=.5).ravel().tolist()
    return dict(auc=float(roc_auc_score(y,p)),accuracy=(tp+tn)/len(y),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),counts=[tn,fp,fn,tp])
def network():
    return timm.create_model('densenet121',num_classes=2)
def fit(kind):
    torch.manual_seed(305)
    if device=='cuda': torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    net=network()
    weights=load_file('../model.safetensors')
    missing,unexpected=net.load_state_dict({k:v for k,v in weights.items() if not k.startswith('classifier')},strict=False)
    assert not unexpected and len(missing)==2
    for name,p in net.named_parameters():
        p.requires_grad_(name.startswith(('features.denseblock4','features.norm5','classifier')))
    net.to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,net.parameters()),lr=.0003)
    loss=nn.CrossEntropyLoss(weight=torch.tensor(len(train)/(2*np.bincount(y[train])),device=device,dtype=torch.float))
    X=torch.from_numpy(x).to(device)
    Y=torch.from_numpy(y).long().to(device)
    mean,std=[torch.tensor(cfg[k],device=device).view(1,3,1,1) for k in ['mean','std']]
    mask=torch.ones((224,224),device=device)
    if kind=='masked':
        a,b,c,d=cfg['box']
        mask.zero_()[b:d,a:c]=1
    def inputs(ids,aug=False):
        images=X[ids].float()[:,None]/255
        if aug: images=torch.where(torch.rand(len(ids),1,1,1,device=device)<.5,images.flip(3),images)
        return ((images*mask-mean)/std).contiguous(memory_format=torch.channels_last)
    best=-1
    history=[]
    for epoch in range(4):
        net.eval()
        net.features.denseblock4.train()
        net.features.norm5.train()
        for ids in torch.tensor(train)[torch.randperm(len(train))].split(32):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
                L=loss(net(inputs(ids)),Y[ids])
            L.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p=torch.cat([net(inputs(i)).softmax(1)[:,1] for i in torch.tensor(val).split(32)]).cpu().numpy()
        stats=metrics(y[val],p)
        history.append(stats)
        print(kind,epoch,stats, time.perf_counter()-start,flush=True)
        if stats['auc']>best:
            torch.save(net.state_dict(),'model/'+kind+'.pt')
            best=stats['auc']
    return dict(seconds=time.perf_counter()-start,params=sum(p.numel() for p in net.parameters()),tuned=sum(p.numel() for p in net.parameters() if p.requires_grad),peak_gpu=torch.cuda.max_memory_allocated(),peak_ram=getattr(psutil.Process().memory_info(),'peak_wset',None),validation=history)
if __name__=='__main__':
    for kind in ['full','masked']:
        Path(kind+'.json').write_text(json.dumps(fit(kind),indent=2))
    z=np.stack([np.asarray(Image.fromarray(i).resize((64,64),Image.Resampling.BILINEAR)) for i in x]).reshape(len(x),-1)/255
    lr=LogisticRegression(class_weight='balanced',C=.01,max_iter=1000).fit(z[train],y[train])
    Path('baseline.json').write_text(json.dumps(metrics(y[test],lr.predict_proba(z[test])[:,1]),indent=2))

