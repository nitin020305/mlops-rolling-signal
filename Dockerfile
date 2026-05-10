FROM python:3.9-slim

# set working directory inside the container
WORKDIR /app

# copy requirements first so docker can cache this layer
# (if requirements dont change, pip install wont re-run on rebuild)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy the actual project files
COPY run.py .
COPY config.yaml .
COPY data.csv .

# run the pipeline when the container starts
# metrics.json and run.log will be created inside the container
CMD ["python", "run.py", \
     "--input", "data.csv", \
     "--config", "config.yaml", \
     "--output", "metrics.json", \
     "--log-file", "run.log"]