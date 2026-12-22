FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime
WORKDIR /worker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY train.py export.py inference.py validate_pipeline.py ./
ENTRYPOINT ["python3", "train.py"]
