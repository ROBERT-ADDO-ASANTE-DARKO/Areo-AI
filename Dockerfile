# Install Qdrant
#RUN apt-get update && apt-get install -y qdrant
#CMD qdrant & python app.py  # Start Qdrant before your app

FROM python:3.10-slim

# Install necessary tools
RUN apt-get update && apt-get install -y curl unzip

# Download and install Qdrant
RUN curl -L https://github.com/qdrant/qdrant/releases/download/v1.7.0/qdrant-linux-x86_64.zip -o qdrant.zip \
    && unzip qdrant.zip -d /qdrant \
    && rm qdrant.zip

# Copy your app code into the container
WORKDIR /app
COPY . .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose default Streamlit port
EXPOSE 7860

# Start Qdrant in the background, then run your app
CMD /qdrant/qdrant & streamlit run app.py --server.port 7860 --server.enableCORS false