# MLflow Configuration

This directory contains MLflow configuration files and instructions for setting up the remote MLflow tracking server.

## Remote MLflow Setup

### Requirements

1. **AWS EC2 Instance**
   - Launch an EC2 instance (Ubuntu 22.04 recommended)
   - Configure security group to allow port 5000 (MLflow)
   - SSH access configured

2. **Neon PostgreSQL Database**
   - Sign up at https://neon.tech
   - Create a new project and database
   - Note the connection string

3. **AWS S3 Bucket**
   - Create an S3 bucket for MLflow artifacts
   - Configure IAM user with S3 access
   - Note the bucket name and credentials

### EC2 Setup

1. SSH into your EC2 instance:
   ```bash
   ssh -i your-key.pem ubuntu@your-ec2-ip
   ```

2. Install dependencies:
   ```bash
   sudo apt update
   sudo apt install -y python3-pip postgresql-client
   pip3 install mlflow psycopg2-binary boto3
   ```

3. Set environment variables:
   ```bash
   export MLFLOW_BACKEND_STORE_URI="postgresql://user:password@host:5432/dbname"
   export MLFLOW_DEFAULT_ARTIFACT_ROOT="s3://your-bucket-name/mlflow-artifacts"
   export AWS_ACCESS_KEY_ID="your-access-key"
   export AWS_SECRET_ACCESS_KEY="your-secret-key"
   export AWS_DEFAULT_REGION="us-east-1"
   ```

4. Start MLflow server:
   ```bash
   mlflow server \
     --backend-store-uri $MLFLOW_BACKEND_STORE_URI \
     --default-artifact-root $MLFLOW_DEFAULT_ARTIFACT_ROOT \
     --host 0.0.0.0 \
     --port 5000
   ```

5. (Optional) Run as a service using systemd:
   Create `/etc/systemd/system/mlflow.service`:
   ```ini
   [Unit]
   Description=MLflow Tracking Server
   After=network.target

   [Service]
   Type=simple
   User=ubuntu
   Environment="MLFLOW_BACKEND_STORE_URI=postgresql://user:password@host:5432/dbname"
   Environment="MLFLOW_DEFAULT_ARTIFACT_ROOT=s3://your-bucket-name/mlflow-artifacts"
   Environment="AWS_ACCESS_KEY_ID=your-access-key"
   Environment="AWS_SECRET_ACCESS_KEY=your-secret-key"
   Environment="AWS_DEFAULT_REGION=us-east-1"
   ExecStart=/usr/bin/python3 -m mlflow server --host 0.0.0.0 --port 5000
   Restart=always

   [Install]
   WantedBy=multi-user.target
   ```

   Then:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable mlflow
   sudo systemctl start mlflow
   ```

### Local Configuration

1. Set MLflow tracking URI:
   ```bash
   export MLFLOW_TRACKING_URI="http://your-ec2-ip:5000"
   ```

   Or create a `.env` file:
   ```
   MLFLOW_TRACKING_URI=http://your-ec2-ip:5000
   AWS_ACCESS_KEY_ID=your-access-key
   AWS_SECRET_ACCESS_KEY=your-secret-key
   AWS_DEFAULT_REGION=us-east-1
   ```

2. Verify connection:
   ```bash
   python -c "import mlflow; print(mlflow.get_tracking_uri())"
   ```

### Testing

Run a test script to verify MLflow connection:

```python
import mlflow

mlflow.set_experiment("test-experiment")
with mlflow.start_run():
    mlflow.log_param("test_param", "test_value")
    mlflow.log_metric("test_metric", 1.0)
    print("MLflow connection successful!")
```

## Local Development (Optional)

For local development without remote server, you can use local MLflow:

```bash
export MLFLOW_TRACKING_URI="file:./mlflow/mlruns"
```

This will store MLflow data locally in the `mlflow/mlruns` directory.

