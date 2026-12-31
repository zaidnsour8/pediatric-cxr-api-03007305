FROM python:3.12-slim
WORKDIR /service
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY int8.onnx preprocess.json ./model/
USER 1000
EXPOSE 7860
CMD ["waitress-serve","--listen=0.0.0.0:7860","app:app"]

