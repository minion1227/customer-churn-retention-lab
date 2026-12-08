# Deploying on AWS (guide)

This repository runs fully on a laptop. The steps below show how the same pieces would map to AWS.
They are documented rather than automated: nothing here creates paid resources for you.

| Local piece | AWS service |
|---|---|
| `data/raw`, `artifacts/` | S3 bucket (`s3://<bucket>/churnlab/raw`, `.../artifacts`) |
| DuckDB snapshot SQL | DuckDB in the job container reading parquet from S3 (`httpfs`), or Athena |
| Airflow DAG | Amazon MWAA (managed Airflow) running `airflow/dags/weekly_churn_scoring.py` |
| PostgreSQL | Amazon RDS for PostgreSQL |
| Redis | ElastiCache for Redis |
| MongoDB (call briefs) | Amazon DocumentDB (MongoDB-compatible) |
| FastAPI container | ECS on Fargate behind an Application Load Balancer, or EKS with `k8s/` manifests |
| Secrets (`DATABASE_URL`, `OPENAI_API_KEY`) | AWS Secrets Manager |

## Steps
1. **Image:** `docker build -f docker/Dockerfile -t churnlab-api .`, push to Amazon ECR.
2. **Data:** `aws s3 sync data/raw s3://<bucket>/churnlab/raw` and the same for `artifacts/`.
3. **Database:** create an RDS Postgres instance; run `churnlab load-postgres` with its `DATABASE_URL`.
4. **API:** an ECS Fargate service with the image, env vars from Secrets Manager, and the `/health` path as
   the load-balancer health check. Or: EKS + `kubectl apply -f k8s/`.
5. **Schedule:** upload the DAG to the MWAA DAGs bucket, or use the `k8s/weekly-scoring-cronjob.yaml`
   on EKS, or an EventBridge rule that runs an ECS task every Monday 06:00.
6. **Monitoring:** CloudWatch alarms on API 5xx/latency; the weekly `churnlab monitor` output
   (PSI, realized precision@100) written to S3 and charted in the dashboard.

## Cost control
Tear the stack down after a demo. For a portfolio, the local `docker compose` stack is enough; mention
this mapping in an interview rather than paying to keep it running.
