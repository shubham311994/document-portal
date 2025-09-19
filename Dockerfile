# using official python image
FROM python:3.10-slim

# set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1


# set work directory
WORKDIR /app

# Install OS dependencies
RUN apt-get update \
    && apt-get -y install build-essential poppler-utils \ 
    && rm -rf /var/lib/apt/lists/*

# copy requirements file
COPY requirements.txt .

# copy project files
COPY . .

# install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# epxpose port 8080
EXPOSE 8000

# RUN FASTAPI with uvicorn
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080", "--reload"]

# # Replacing the above CMD with uvicorn for production
# CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "4"]