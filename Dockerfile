FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY train.py infer.py ./
CMD ["python", "-u", "train.py"]
