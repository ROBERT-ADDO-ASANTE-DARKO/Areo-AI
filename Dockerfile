# Install Qdrant
RUN apt-get update && apt-get install -y qdrant
CMD qdrant # & python app.py  # Start Qdrant before your app