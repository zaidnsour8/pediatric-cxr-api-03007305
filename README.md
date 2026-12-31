# Chest X-ray prediction API
Educational use only. Not for clinical use. Never upload private images.

The Flask service uses the [published DenseNet-121 model](https://huggingface.co/ZaidRNsour/pediatric-cxr-densenet121-03007305) and its INT8 preprocessing settings. The weights were adapted from timm/densenet121.ra_in1k under Apache 2.0. See the model card for data attribution and limitations.

Build with `docker build -t cxr:1 .` and run with `docker run --rm -p 127.0.0.1:7860:7860 cxr:1`. Send POST /predict with a JSON object containing one image field, a base64-encoded JPEG or PNG. The service returns label, pneumonia_score and warning. GET / is not a prediction request.
