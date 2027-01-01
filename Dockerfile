# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base
WORKDIR /app
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY train.py infer.py tokenizer.py ./

# docker build --target trained-model --output type=local,dest=/tmp/photon-model .
FROM base AS training
RUN --network=none MODEL_OUTPUT=/model.pt python -u train.py

FROM scratch AS trained-model
COPY --from=training /model.pt /model.pt

# Place model.pt in the build context before building this target.
# docker build --target verified-model --output type=local,dest=/tmp/photon-verify .
FROM base AS verify
COPY model.pt ./
RUN --network=none python infer.py model.pt 'あさ、ねこは'

FROM scratch AS verified-model
COPY --from=verify /app/model.pt /model.pt

# The final stage is the default for docker build -t photon-local .
FROM base AS runtime
CMD ["python", "-u", "train.py"]
