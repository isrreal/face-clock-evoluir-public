# Deployment guide

This guide describes a generic production workflow for Face Clock Evoluir. It is intentionally environment-agnostic: replace the example values with secrets and infrastructure settings managed by your organization.

## Prerequisites

- Docker Engine and Docker Compose v2.
- Internet access on the target host for public base images and the first InsightFace model download.
- Optional NVIDIA GPU and NVIDIA Container Toolkit for faster ML inference.

## Build the production images

Build the backend and ML inference images from the repository root:

```bash
docker compose -f docker-compose.prod.yml build backend ml-api
```

The training and inference Dockerfiles are kept under `docker/`. The build context remains the repository root because the images copy application code, models, and dependency definitions from different top-level directories.

## Prepare a portable delivery package

For an offline or controlled delivery, export the custom images and assemble a package containing the production Compose file, environment template, and the selected inference model:

```bash
docker save faceclock-backend:latest faceclock-ml-api:latest -o faceclock-images.tar

mkdir -p delivery/ml/models
cp docker-compose.prod.yml .env.example delivery/
cp ml/models/best_model_fold_1.pth delivery/ml/models/
mv faceclock-images.tar delivery/
tar czf faceclock-delivery.tar.gz delivery/
```

Public base images must also be transferred separately when the target host has no internet access.

## Configure the target host

```bash
tar xzf faceclock-delivery.tar.gz
cd delivery
docker load -i faceclock-images.tar
cp .env.example .env
```

Set the real values in `.env` before starting the stack. At minimum, configure the database connection, a strong JWT secret, the public application URL, and tunnel credentials if remote HTTPS access is enabled.

Never commit the real `.env` file or place credentials in the Compose file. Generate secrets with a cryptographically secure tool, for example:

```bash
openssl rand -hex 32
```

## Start and validate the stack

```bash
docker compose -f docker-compose.prod.yml up -d
docker compose -f docker-compose.prod.yml ps
docker compose -f docker-compose.prod.yml logs -f backend ml-api
```

The backend runs database migrations during production startup. The first boot can take longer while the face-recognition model is downloaded. Verify health checks before testing authentication, document uploads, and biometric punches.

## Persistence and backups

Production data is stored in named Docker volumes for the database, uploaded documents, profile photos, face-recognition assets, and the ML dataset. Recreating containers does not remove these volumes.

Back up the database regularly and test restoration separately:

```bash
docker compose -f docker-compose.prod.yml exec db \
  pg_dump -U "$DB_USER" "$DB_NAME" > backup_$(date +%F).sql
```

Do not use `docker compose down -v` unless deleting all persistent data is intentional.

## Updates and rollback

Build and export a new image package, transfer it to the host, load the images, and restart the stack:

```bash
docker load -i faceclock-images.tar
docker compose -f docker-compose.prod.yml up -d
```

Keep the previous image package and database backup until the new version has passed its smoke tests. This provides a recoverable rollback path.

## Optional GPU support

Install the NVIDIA Container Toolkit and enable the GPU reservation in the production Compose file. The inference service detects CUDA through `torch.cuda.is_available()` and falls back to CPU when no GPU is available.

## Operational checklist

- [ ] Secrets are stored outside version control.
- [ ] Database and upload volumes are backed up.
- [ ] Health checks are green after startup.
- [ ] Migrations completed successfully.
- [ ] Authentication and a test punch were verified.
- [ ] Public HTTPS access uses a trusted domain and tunnel configuration.
- [ ] Previous images and backups remain available during rollout.
