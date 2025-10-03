# Base image
FROM python:3.11-slim

# Working directory
WORKDIR /app

# Install dependencies
RUN apt-get update && apt-get install -y \
    curl \
    git \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama CLI
RUN curl -fsSL https://ollama.ai/install.sh | sh
ENV PATH="/root/.ollama/bin:${PATH}"

# Pull Nomic embed model
RUN ollama pull nomic-embed-text

# Copy app
COPY . /app

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose the port (Railway will override $PORT)
EXPOSE 8501
EXPOSE 11435

# Set Railway PORT environment variable for Streamlit
ENV STREAMLIT_SERVER_ENABLECORS=false
ENV STREAMLIT_SERVER_HEADLESS=true

# Run both embedding server and Streamlit app
CMD sh -c "ollama nomic embed serve & streamlit run app_resume_matcher.py --server.port $PORT --server.address 0.0.0.0"
