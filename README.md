# Face Clock Evoluir

[![CI](https://github.com/isrreal/face-clock-evoluir/actions/workflows/ci.yml/badge.svg)](https://github.com/isrreal/face-clock-evoluir/actions/workflows/ci.yml)

Face Clock Evoluir is a workforce time-tracking system built around facial biometrics, geofencing, and deep-learning document classification.

![System architecture](architecture.svg)

## Technology stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| Backend | `Python 3.10+` / `FastAPI` | API with deliberate sync and async handlers |
| Database | `PostgreSQL 15` + `pgvector` | Relational persistence and vector KNN search |
| Migrations | `Alembic` | Incremental schema versioning |
| Face recognition | `InsightFace` (`buffalo_l`) | 512-dimensional face embeddings |
| Image processing | `OpenCV` | Image decoding and color conversion |
| Deep learning | `PyTorch` + `torchvision` | EfficientNet-B0 medical-document classifier |
| OCR | `pytesseract` | Complementary text signal for document classification |
| ML service | `FastAPI` + `httpx` | Isolated inference service (`ml-api`) |
| Frontend | `HTML5 / CSS / JavaScript` | WebRTC and Geolocation API interface |
| Infrastructure | `Docker Compose` + `Makefile` | Service orchestration and local workflows |
| Remote access | `Cloudflare Tunnel` | HTTPS without exposing router ports |

## Engineering highlights

### Deliberate sync/async boundaries

FastAPI dispatches synchronous handlers to a thread pool and runs asynchronous handlers on the event loop. This project uses `def` for synchronous database access, CPU-bound face inference, and password hashing, while `async def` is reserved for fully awaitable paths such as `httpx.AsyncClient` calls to `ml-api` and file reads.

The rule is simple: if a handler touches a synchronous library, the handler stays synchronous. An `async def` function containing blocking work would freeze the event loop and reduce concurrency.

### Face recognition

InsightFace's `buffalo_l` model generates normalized 512-dimensional embeddings. Because the vectors are normalized, cosine similarity is computed directly as a dot product. Each user may have multiple embeddings to represent changes in lighting, angle, and appearance.

Punch verification uses multiple camera frames instead of a single image. The system computes the full frame-to-embedding similarity matrix, keeps the best match per frame, and aggregates those scores with a median. This reduces the influence of a single blurry or poorly lit frame.

The totem mode performs 1:N identification through cosine-distance KNN in PostgreSQL with `pgvector`. Liveness checks reject static images, and a SHA-256 fingerprint prevents replaying a recent frame set.

High-confidence matches can update the user's embedding set automatically, allowing the biometric profile to adapt over time without manual re-enrollment.

### Medical-document classifier

The `ml/` module contains the training and evaluation pipeline for classifying medical documents as `atestado` or `nao_atestado`. Inference runs in the isolated `app/ml_service` container so the backend does not need to carry the full PyTorch runtime.

The model is an ImageNet-pretrained EfficientNet-B0 with selective fine-tuning. The final feature blocks and classifier are trainable by default, while earlier layers remain frozen. Training supports fixed train/validation splits, stratified K-fold cross-validation, and Optuna-based Bayesian optimization.

CNN confidence can be combined with OCR signals. Human decisions feed approved samples back into the training dataset using an asymmetric agreement rule: an approved document is labeled as an atestado, while a rejected document is labeled as nao_atestado only when the ML model agrees.

### Security controls

- JWT authentication protects application routes.
- Revoked tokens are persisted in PostgreSQL, so logout survives restarts.
- Passwords are never stored in plaintext: the system uses **bcrypt** through Passlib, with deliberate computational cost to make offline attacks harder. Verification compares the supplied secret with the hash and never recovers the original password.
- Password resets use single-use, expiring tokens. A corrective migration invalidates legacy values that were not valid bcrypt hashes instead of preserving an insecure default.
- Totems are authenticated with device API keys and provisioned through a maintenance PIN.
- Punch routes never accept an unauthenticated `user_id` from the request body.
- Biometric requests include replay protection and liveness checks.
- Attached documents are protected against IDOR and deduplicated by document hash.
- Face embeddings are handled as sensitive LGPD data.
- First-run setup is automatically disabled after the first administrator is created.

### Geofencing

Location validation uses the Haversine formula with coordinate validation and an elliptical perimeter check. The implementation lives in `app/services/location_service.py`.

## Running the project

### Development stack

```bash
cp .env.example .env
make up
```

The development Compose file provides PostgreSQL, the backend, the ML inference service, optional training, notebooks, and an opt-in Cloudflare Tunnel profile.

Useful commands:

```bash
make test
make migrate
make train
make notebook
```

### Production deployment

Production uses `docker-compose.prod.yml` with named images and persistent volumes. The backend is published only on localhost; the Cloudflare Tunnel is responsible for public HTTPS access. See the [deployment guide](docs/deployment.md) for the generic delivery and operations workflow.

## Project structure

```text
app/                         FastAPI application and frontend
├── api/                     HTTP routes
├── auth/                    Authentication and authorization
├── core/                    Configuration, database, logging
├── models/                  SQLAlchemy models
├── repositories/            Data-access queries
├── schemas/                 Pydantic schemas
├── services/                Domain and integration services
└── ml_service/              Isolated ML inference API

ml/                          Training, evaluation, OCR, and inference pipeline
alembic/                     Database migrations
docker/                      Backend, training, and inference Dockerfiles
requirements/               Dependencies by environment and service
tests/                       Automated test suite
docs/                        Architecture and project documentation
```

## Data model

![Entity relationship diagram](er-diagram.svg)

The `users` table is the center of the model, with relationships to time records, face embeddings, medical certificates, password-reset tokens, and bank-hour movements. Totems, revoked tokens, and academic-calendar tables support the application independently.

## Design principles

- Keep blocking work out of the event loop.
- Isolate heavy ML dependencies from the main API.
- Treat biometric data as sensitive data.
- Prefer reproducible migrations and explicit configuration.
- Validate production images without relying on development bind mounts.
- Favor simple boundaries over premature service decomposition.

## License and project status

This repository is a portfolio and study project. Its documentation emphasizes the technical reasoning behind the architecture, security controls, and ML pipeline.
