# Using an official Python runtime as a parent image
FROM python:3.10-slim

# Setting the working directory in the container
WORKDIR /app

# Installing system dependencies for audio processing (Librosa needs these)
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copying the requirements file into the container
COPY requirements.txt .

# Installing the Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copying the rest of the application code in the container.
COPY . .

# Exposing the port Streamlit runs on
EXPOSE 8501

# Defining the command to run the app
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]