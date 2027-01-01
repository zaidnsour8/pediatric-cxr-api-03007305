# Pneumonia on chest X-rays | 03007305
Educational project only. Not for clinical use. Never send private images.

## Running from GitHub
The repository includes all Python source and the two files needed for INT8 inference. The submission ZIP already includes the prepared arrays, both checkpoints, ONNX exports, measurement logs and report. Keep data and student records out of the public repository.

For Docker from a fresh clone, use the Docker section below. To run Python directly from a clone, first prepare the paths with Python 3.12.

```sh
python -c "from pathlib import Path; import shutil; Path('model').mkdir(exist_ok=True); Path('data').mkdir(exist_ok=True); [shutil.copyfile(f,'model/'+f) for f in ('int8.onnx','preprocess.json')]"
```
For tests and evaluation copy the data/ and model/ directories from the submission ZIP, or follow the reproduction steps below. For the Hub comparison also obtain fp32.onnx from the linked model revision if you do not have the ZIP. A new training run may produce different weights. Run verification before retraining.

## Run and test
Use Python 3.12 x64 in the extracted directory. The trained service runs offline. Training and tests use training.txt. For inference alone install requirements.txt.
```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux instead: source .venv/bin/activate
python -m pip install -r training.txt
python test_api.py
python benchmark.py
waitress-serve --listen=127.0.0.1:7860 app:app
```
The benchmark starts and stops its own local server when run without arguments. Leave port 7860 free. For serving alone use requirements.txt instead. From another terminal with the environment activated:
```sh
python -c "from test_api import sample; import requests; print(requests.post('http://127.0.0.1:7860/predict',json=sample(),timeout=30).json())"
```
POST /predict takes exactly one JSON field, image, containing a base64 PNG or JPEG without a data URI prefix. The response contains label, pneumonia_score and warning. Input limits are 8 MiB per request, one frame and 16 million pixels. Invalid data returns 400, excess bytes 413, wrong media type 415 and server errors 500. No image storage.

## Docker and deployment
Stop the previous server first.
```sh
docker build -t cxr:1 .
docker run --rm -d --name cxr -p 127.0.0.1:7860:7860 cxr:1
python benchmark.py http://127.0.0.1:7860
docker logs cxr
docker stats --no-stream cxr
docker image inspect cxr:1 --format "{{.Size}}"
docker stop cxr
```
Published model and card: [https://huggingface.co/ZaidRNsour/pediatric-cxr-densenet121-03007305](https://huggingface.co/ZaidRNsour/pediatric-cxr-densenet121-03007305). The deployed preprocessing and both ONNX files were downloaded and verified byte for byte at revision d3f1ff7dcc9082affbc7b9394e94407b5057e7ca. Use four intra-op threads to match evaluation. Run python verify_hub.py for the download check.

Docker was built and run on Alpine under WSL2. See docker.txt for 100 warm requests, Linux peak RSS and CPU counters at predictions 1 and 101 and image size in bytes. 

## Live deployment
[GitHub project code](https://github.com/zaidnsour8/pediatric-cxr-api-03007305) · [Render prediction endpoint](https://pediatric-cxr-api-03007305.onrender.com/predict) · [Render free-tier limits](https://render.com/docs/free)

The measured Render deployment used commit 8a404cd in Frankfurt with the Docker runtime on the Free plan. The GitHub Dockerfile copies the two inference assets from the repository root into /service/model. The archive keeps them inside model/. Both layouts load the same files in the container. The API accepts POST only. Opening the address in a browser sends GET. After inactivity, allow a minute or more for the first request.

From the activated environment, run this check using one bundled public image.
```sh
python -c "from test_api import sample; import requests; print(requests.post('https://pediatric-cxr-api-03007305.onrender.com/predict',json=sample(),timeout=180).json())"
```
To repeat the cloud measurement, run the command below. It sends 101 public PNGs from the internal test set, then an empty object. Do not use private images.
```sh
python benchmark.py https://pediatric-cxr-api-03007305.onrender.com
```
See cloud.txt for the recorded output. On Linux, the service prints cumulative CPU seconds and peak RSS in KiB after prediction 1 and every 100 predictions thereafter. Subtract the first CPU reading from the last for the timed group. The warm mean was 4136.31 ms versus 68.42 ms for local Docker.

## Reproduce
The ZIP includes the complete model-ready dataset. From a fresh GitHub clone without the ZIP, rebuild the datasets in step 1 before training or running tests. data/internal.npz contains x (uint8 grayscale), y (0 normal, 1 pneumonia) and split in manifest order. data/external.npz contains 500 resized images, proxy targets and IDs. No raw DICOM headers are required.
1. Optional rebuild only. Download https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia as ../chest.zip. Run python prepare.py and python external.py. The latter uses https://huggingface.co/datasets/Baldezo313/rsna-pneumonia-dataset and caches resized PNGs in ../rsna.
2. For training, download https://huggingface.co/timm/densenet121.ra_in1k/resolve/main/model.safetensors into the parent directory. Use the CUDA 12.8 wheels for torch 2.7.1 and torchvision 0.22.1 for the measured GPU configuration. Run python train.py then python evaluate.py. These overwrite saved outputs. Training measurements use Windows peak working set. GPU kernels can vary between runs.
3. Files full.json and masked.json record validation history and resource use. baseline.json and evaluation.json contain held-out scores. Counts follow TN, FP, FN, TP order. Model files full.pt and masked.pt contain timm DenseNet-121 two-class state dictionaries. The API uses the full-image INT8 export. See the report for methods and data attribution.

## Data use
Kermany et al., Cell (2018), https://doi.org/10.1016/j.cell.2018.02.010. Pediatric images resized, deduplicated and regrouped under CC BY 4.0 https://creativecommons.org/licenses/by/4.0/.
NIH Clinical Center provided the external radiographs, https://nihcc.app.box.com/v/ChestXray-NIHCC. X. Wang et al., ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases, CVPR, 3462-3471, 2017.
RSNA-STR Pneumonia Detection Challenge images and annotations, https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018. G. Shih et al., Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia, Radiology: AI, 2019, https://doi.org/10.1148/ryai.2019180041. Preserve attribution. Never identify or contact subjects.
