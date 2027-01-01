import requests,sys,time,json,statistics,psutil,subprocess,base64,io
import numpy as np
from PIL import Image
from pathlib import Path
server=None
if len(sys.argv)==1:
    server=subprocess.Popen([sys.executable,'-m','waitress','--listen=127.0.0.1:7860','app:app'])
    url='http://127.0.0.1:7860'
else: url=sys.argv[1].rstrip('/')
try:
    data=np.load('data/internal.npz')
    images=data['x'][data['split']=='test'][:101]
    times=[]
    client=requests.Session()
    for j,image in enumerate(images):
        buf=io.BytesIO()
        Image.fromarray(image).save(buf,format='PNG')
        payload={'image':base64.b64encode(buf.getvalue()).decode()}
        t=time.perf_counter()
        r=client.post(url+'/predict',json=payload,timeout=180)
        latency=(time.perf_counter()-t)*1000
        r.raise_for_status()
        assert r.status_code==200 and r.json()['label'] in ('NORMAL','PNEUMONIA')
        if j%10==0: print(j, file=sys.stderr,flush=True)
        if j: times.append(latency)
        else: print(r.status_code,r.json())
    bad=client.post(url+'/predict',json={},timeout=30)
    assert bad.status_code==400
    print(bad.status_code,bad.json())
    result=dict(url=url,count=len(times),mean_ms=statistics.mean(times),p95_ms=float(np.percentile(times,95)),median_ms=statistics.median(times))
    result.update(
        min_ms=min(times),
        max_ms=max(times),
        std_ms=statistics.pstdev(times),
    )
    if server:
        proc=psutil.Process(server.pid)
        procs=proc.children(recursive=True)+[proc]
        result['rss']=sum(p.memory_info().rss for p in procs)
        result['cpu_seconds']=sum(sum(p.cpu_times()[:2]) for p in procs)
    print(json.dumps(result,indent=2))
finally:
    if server:
        for child in psutil.Process(server.pid).children(recursive=True): child.terminate()
        server.terminate()

