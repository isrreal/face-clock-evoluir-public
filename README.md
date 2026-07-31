# Face Clock Evoluir

> **Documentation-only public technical case study derived from a production system.**
>
> The production source code, automated tests, biometric data, deployment configuration, and client-specific information remain private.

Face Clock Evoluir is a production attendance and workforce time-tracking system built around facial biometrics, geofencing, and deep-learning document classification.

This public repository documents the system architecture, engineering decisions, security controls, and Machine Learning workflows without exposing proprietary implementation details or sensitive data.

![System architecture](architecture.svg)

## Technology Stack

| Layer            | Technology                     | Role                                                             |
| :--------------- | :----------------------------- | :--------------------------------------------------------------- |
| Backend          | `Python 3.10+` / `FastAPI`     | HTTP API with deliberate synchronous and asynchronous boundaries |
| Database         | `PostgreSQL 15` + `pgvector`   | Relational persistence and vector similarity search              |
| Migrations       | `Alembic`                      | Incremental and reproducible schema versioning                   |
| Face recognition | `InsightFace` (`buffalo_l`)    | Generation of 512-dimensional facial embeddings                  |
| Image processing | `OpenCV`                       | Image decoding, validation, and color conversion                 |
| Deep learning    | `PyTorch` + `torchvision`      | EfficientNet-B0 medical-document classifier                      |
| OCR              | `pytesseract`                  | Complementary textual signals for document classification        |
| ML service       | `FastAPI` + `httpx`            | Isolated model-inference service                                 |
| Frontend         | `HTML5` / `CSS` / `JavaScript` | WebRTC camera capture and browser geolocation                    |
| Infrastructure   | `Docker Compose` + `Makefile`  | Service orchestration and development workflows                  |
| Remote access    | `Cloudflare Tunnel`            | HTTPS access without exposing router ports                       |

## Engineering Highlights

### Deliberate Sync/Async Boundaries

FastAPI dispatches synchronous handlers to a thread pool and runs asynchronous handlers on the event loop.

The system uses synchronous handlers for operations involving synchronous database access, CPU-bound facial inference, and password hashing. Asynchronous handlers are reserved for fully awaitable workflows, such as HTTP communication with the isolated ML service and asynchronous file operations.

The guiding rule is straightforward: a handler that depends on a blocking library remains synchronous. Running blocking work directly inside an `async def` handler could stall the event loop and reduce application concurrency.

### Facial Recognition

InsightFace's `buffalo_l` model generates normalized 512-dimensional facial embeddings. Because the vectors are normalized, cosine similarity can be calculated directly through their dot product.

Each user may have multiple embeddings to represent differences in lighting, camera angle, appearance, and image quality.

Attendance verification uses multiple camera frames instead of relying on a single image. The system:

1. extracts embeddings from the captured frames;
2. computes the frame-to-reference similarity matrix;
3. retains the strongest match for each frame;
4. aggregates the resulting scores using the median.

This process reduces the influence of individual blurry, poorly lit, or misaligned frames.

Totem mode performs 1:N identification using cosine-distance KNN search in PostgreSQL with `pgvector`. Liveness validation rejects static images, while a SHA-256 fingerprint prevents recently captured frame sets from being replayed.

High-confidence matches may also update a user's biometric representation, allowing the embedding set to adapt gradually without requiring complete manual re-enrollment.

### Medical-Document Classification

The production codebase contains a training and evaluation pipeline for classifying uploaded medical documents as either `atestado` or `nao_atestado`.

Inference runs in an isolated ML service so that the primary backend does not need to include the complete PyTorch runtime.

The classifier uses an ImageNet-pretrained EfficientNet-B0 with selective fine-tuning. The final feature blocks and classification layer remain trainable, while earlier layers are frozen by default.

The training workflow supports:

* fixed training and validation splits;
* stratified K-fold cross-validation;
* Optuna-based Bayesian hyperparameter optimization;
* independent model evaluation;
* combination of CNN confidence with OCR-derived signals.

Human review decisions can feed approved samples back into the training dataset through an asymmetric agreement rule:

* an approved document is labeled as `atestado`;
* a rejected document is labeled as `nao_atestado` only when the ML model agrees with the human decision.

This approach reduces the risk of adding ambiguous negative samples to the training data.

### Security Controls

The production system includes the following security measures:

* JWT authentication for protected application routes;
* persisted token revocation, allowing logout state to survive application restarts;
* password hashing with **bcrypt** through Passlib;
* single-use, expiring password-reset tokens;
* device API keys and maintenance PINs for attendance terminals;
* authenticated identity resolution for attendance operations;
* liveness validation and replay protection for biometric requests;
* protection against insecure direct object references for uploaded documents;
* document deduplication using cryptographic hashes;
* restricted handling of facial embeddings as sensitive personal data under Brazil's LGPD — they do not directly expose the original image, but they remain subject to correlation, re-identification, and approximate inversion attacks, so they are protected as personal data rather than treated as anonymized;
* automatic disabling of first-run setup after the initial administrator is created.

Passwords are never stored or recovered in plaintext. Verification compares a supplied password against its stored hash.

A corrective database migration also invalidates legacy values that do not conform to valid bcrypt hashes rather than preserving insecure defaults.

### Geofencing

Location validation uses the Haversine formula together with coordinate validation and an elliptical perimeter model.

The system verifies whether an attendance request originates within the authorized geographic region while accounting for configurable latitude and longitude radii.

## System Architecture

The production architecture separates the main application, Machine Learning inference, persistence, and external access concerns.

```text
Browser / Attendance Terminal
            │
            ▼
      FastAPI Backend
       │           │
       │           ├── Authentication and authorization
       │           ├── Attendance and geofencing
       │           ├── Document workflows
       │           └── Administrative operations
       │
       ├──────────────► PostgreSQL + pgvector
       │
       └──────────────► Isolated ML Inference Service
                               │
                               ├── Facial inference
                               ├── Document classification
                               └── OCR processing
```

Production deployment uses containerized services, persistent storage, explicit database migrations, and private HTTPS access through a Cloudflare Tunnel.

The backend is bound locally, while the tunnel provides encrypted remote access without directly exposing application ports through the institution's router.

## Production Codebase Structure

The private production codebase follows a structure similar to the following:

```text
app/
├── api/                     HTTP routes
├── auth/                    Authentication and authorization
├── core/                    Configuration, database, and logging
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
docs/                        Architecture and deployment documentation
```

This structure is presented for architectural context. The corresponding proprietary source files are not included in this public repository.

## Data Model

![Entity relationship diagram](er-diagram.svg)

The `users` table is at the center of the relational model, with relationships to:

* attendance records;
* facial embeddings;
* medical certificates;
* password-reset tokens;
* bank-hour movements.

Additional tables support attendance terminals, revoked authentication tokens, institutional settings, and the academic calendar.

## Quality and Validation

The private production codebase includes:

* **115 automated tests**;
* continuous integration;
* API-route and service-level validation;
* database-migration testing;
* authentication and authorization checks;
* biometric and document-processing tests;
* production image validation.

These tests and CI workflows belong to the private production repository and are not executed from this public documentation repository.

## Design Principles

* Keep blocking work outside the asynchronous event loop.
* Isolate heavy Machine Learning dependencies from the primary API.
* Treat biometric representations as sensitive data.
* Use reproducible database migrations and explicit configuration.
* Validate production containers without relying on development bind mounts.
* Prefer clear architectural boundaries over premature service decomposition.
* Combine automated decisions with human review when classification uncertainty is meaningful.
* Avoid exposing proprietary code or identifiable institutional data in public artifacts.

## Repository Scope and Project Status

This repository is a **sanitized, documentation-only technical case study derived from a production system**.

It is intended to demonstrate:

* system architecture;
* applied Machine Learning decisions;
* backend and data-engineering practices;
* biometric-security controls;
* production deployment considerations;
* technical reasoning behind the implementation.

The following materials are intentionally excluded:

* production source code;
* automated test implementation;
* CI configuration;
* biometric images and facial embeddings;
* medical documents;
* credentials and environment files;
* client-specific configuration;
* operational deployment details;
* identifiable employee, student, or institutional information.

The diagrams and descriptions have been generalized to preserve confidentiality while accurately representing the engineering principles used in the production system.
