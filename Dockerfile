# Use official lightweight Python image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy requirements first to leverage Docker layer caching
COPY requirement.txt .

# Install dependencies
RUN pip install --upgrade pip && pip install -r requirement.txt

# Copy the rest of the project
COPY . .

# Streamlit uses port 8501 by default
EXPOSE 8501

# Run Streamlit app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.enableCORS=false", "--server.headless=true"]
