# Face Clock Evoluir

> **Documentation-only public technical case study derived from a private system currently in supervised pilot testing.**
>
> The production source code, automated tests, biometric data, deployment configuration, and client-specific information remain private.

Face Clock Evoluir is an attendance and workforce time-tracking system built around facial biometrics, geofencing, and deep-learning document classification. Its current delivery is a supervised institutional pilot; it is not presented as a fully rolled-out production service or as a certified Brazilian electronic time-recording program.

This public repository documents the system architecture, engineering decisions, security controls, and Machine Learning workflows without exposing proprietary implementation details or sensitive data.

## Current Project Stage

The latest project cycle prepared the `v1.3.0-rc.3` candidate for an accompanied institutional pilot. I personally deployed the system in the test environment, following the installation and institutional-setup flow and supporting the practical validation of devices and attendance journeys.

That field step complements, rather than replaces, automated and browser-based checks. The institution's existing timekeeping system remains the official record during the pilot; the test installation does not feed payroll automatically. The public case study intentionally omits the institution's identity, domain, network configuration, credentials, biometric data, and test results tied to individual participants.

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
| Progressive web app | Web App Manifest + Service Worker | Installable on mobile without an app-store distribution       |
| Infrastructure   | `Docker Compose` + `Makefile`  | Service orchestration and development workflows                  |
| Remote access    | `Cloudflare Tunnel`            | HTTPS access without exposing router ports                       |

## Engineering Highlights

### Deliberate Sync/Async Boundaries

FastAPI dispatches synchronous handlers to a thread pool and runs asynchronous handlers on the event loop.

The system uses synchronous handlers for operations involving synchronous database access, CPU-bound facial inference, and password hashing. Asynchronous handlers are reserved for fully awaitable workflows, such as HTTP communication with the isolated ML service and asynchronous file operations.

The guiding rule is straightforward: a handler that depends on a blocking library remains synchronous. Running blocking work directly inside an `async def` handler could stall the event loop and reduce application concurrency.

Where an asynchronous handler genuinely needs synchronous work — facial extraction during biometric enrollment, PDF page conversion, a sequence of ORM writes — that work is moved off the event loop explicitly rather than being allowed to block it.

### Connection Pooling as a Concurrency Boundary

A load test surfaced a failure mode worth documenting, because the obvious diagnosis was the wrong one.

Under a burst of simultaneous logins, a share of requests failed with connection-pool timeouts. The apparent cause was an undersized pool. The actual cause was subtler: the login path queried the user record — implicitly opening a transaction — and then computed the bcrypt hash. Since a SQLAlchemy session holds its connection until the transaction ends, the connection stayed checked out for the entire duration of a deliberately expensive CPU operation that never touches the database.

The arithmetic explains the ceiling directly. With a hash costing roughly 100 ms, a single pooled connection can serve at most about ten logins per second regardless of how much CPU capacity is idle. The system saturated its pool long before saturating any real resource.

The resolution had two parts, in order of importance:

1. release the database connection before the hash, so the pool is not held during CPU-bound work;
2. size the pool explicitly, bounded by the database server's own connection limit divided across worker processes.

The second alone would have raised the ceiling; only the first removes the coupling between password-hashing cost and database concurrency.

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

### Role-Based Access Control

Access is governed by five roles rather than a binary administrator/employee split, following least privilege and separation of duties: a director role with full access including the audit trail, a people-management role, a device-and-credentials role, a read-only reporting role, and a standard employee role.

Each route depends on a small set of reusable role combinations rather than ad-hoc conditionals scattered across handlers.

The interesting constraint is privilege escalation, which is treated as a test case rather than an implementation detail. The same endpoint that lets the people-management role edit an employee record also carries the access-level field. Without a dedicated guard, that role could promote itself, or modify the account and biometrics of another privileged user. The rule enforced is that only the director role may grant an elevated role or modify an account that already holds one — with the single exception of a user editing their own record.

The frontend centralizes the same role predicates to hide actions the backend would refuse, but the interface is never the authority; it only avoids dead clicks.

### Security Controls

The production system includes the following security measures:

* JWT authentication for protected application routes;
* persisted token revocation, allowing logout state to survive application restarts;
* password hashing with **bcrypt** through Passlib;
* single-use, expiring password-reset tokens stored as hashes rather than as recoverable secrets;
* brute-force lockout on login, terminal activation, and first-run setup;
* a request body size limit enforced before parsing, including for chunked requests that declare no content length;
* device API keys and maintenance PINs for attendance terminals;
* authenticated identity resolution for attendance operations;
* liveness validation and replay protection for biometric requests;
* protection against insecure direct object references for uploaded documents and biometric sample images;
* document deduplication using cryptographic hashes;
* an audit trail for sensitive administrative actions, storing the acting administrator's name as a snapshot so the record survives deletion of that account;
* context-aware output encoding in the administrative panel: user-controlled values are written through DOM construction with `textContent` and `addEventListener` rather than serialized into markup. HTML escaping does not protect a JavaScript string inside an inline handler, because the HTML parser decodes entities before the script is compiled and hands the quote back — so the fix removes the string boundary instead of escaping it;
* a health endpoint that compares the applied migration revision against the one the running code expects, since a database answering `SELECT 1` reports healthy even when a column is missing;
* restricted handling of facial embeddings as sensitive personal data under Brazil's LGPD — they do not directly expose the original image, but they remain subject to correlation, re-identification, and approximate inversion attacks, so they are protected as personal data rather than treated as anonymized;
* a first-run setup route that additionally requires a deployment secret, and disables itself once the initial administrator exists.

The setup secret deserves a note on reasoning. An empty user table is not a sufficient guard on its own: restoring a database backup or reverting a migration would reopen a publicly reachable bootstrap endpoint. Requiring a value known only to whoever holds the server configuration closes that window.

Passwords are never stored or recovered in plaintext. Verification compares a supplied password against its stored hash.

A corrective database migration also invalidates legacy values that do not conform to valid bcrypt hashes rather than preserving insecure defaults.

### Geofencing

Location validation uses the Haversine formula together with coordinate validation and an elliptical perimeter model.

The system verifies whether an attendance request originates within the authorized geographic region. Attendance terminals with their own registered coordinates are validated against their own perimeter, which allows a site to have more than one marking point.

### Working Time, Schedules, and Hour Banking

Hour calculation does not assume a fixed workday. It combines three sources, in order of specificity: the employee's weekly schedule, which defines working days and the intervals within each day, including split and overnight shifts; the institutional calendar, which defines whether a day counts and what workload it expects; and the actual attendance records for the day.

Schedule validation enforces that the sum of a day's intervals matches the declared daily workload, and rejects overlapping intervals. Calendar changes automatically reconcile the closed days they affect.

Two deliberate decisions in the calculation are worth naming:

* A day with an entry but no exit becomes a **pending item for human review**, not an automatic debit. A forgotten punch should not silently penalize an employee.
* The expected daily workload is deducted once per day even when an employee opens and closes two cycles within it.

### Attendance Receipts and Regulatory Scope

Each attendance record carries a sequential number and a deterministic integrity hash, and employees can issue a receipt for their own records.

The scope boundary is stated explicitly, both in the code and in the delivery documentation: this covers the *content* required of an attendance receipt under the applicable Brazilian regulation, but the system **is not a certified electronic time-recording program**. The receipt is returned as data rather than as a signed document, its electronic signature is an HMAC with a server key rather than a qualified digital certificate, and the regulation's audit-file formats are not implemented.

Documenting that boundary was a deliberate engineering decision. Claiming partial regulatory compliance is worse than claiming none, because it invites the system to be relied upon in exactly the context it cannot support.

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

Additional tables support attendance terminals, revoked authentication tokens, the institutional calendar with its exception days, and the administrative audit trail.

Deletion behavior is part of the model rather than an afterthought. Attendance records use a restrictive foreign key so that removing an employee cannot destroy their working-time history; the application refuses the deletion and directs the operator to deactivation instead. The audit trail, by contrast, keeps the acting administrator's name as a snapshot and nulls the reference, so a record of who did what survives the removal of the account that did it.

## Quality and Validation

The private codebase includes:

* targeted validation for the current `v1.3.0-rc.3` pilot candidate: **63 checks passed**, covering setup progression, role boundaries, rendered pages, and responsive layouts from 320 px upward;
* the last full-suite record for the preceding candidate: **873 passed, 70 skipped, and 5 known failures** in existing dashboard and attendance tests when run on a Saturday. Those failures were documented rather than represented as resolved by the later visual candidate;
* continuous integration running the suite, applying the full migration chain to an empty PostgreSQL instance, auditing declared dependencies for known vulnerabilities, and validating documentation links on every push;
* API-route and service-level validation;
* authentication, authorization, and role-boundary checks;
* biometric and document-processing tests;
* production hardening checks (secure cookies, security headers, protected uploads);
* a manual acceptance script for what automation cannot cover.

Several tests exist specifically to pin down a concrete failure rather than to exercise a route: privilege escalation between roles, attendance without credentials, insecure direct object references on medical documents and biometric images, replay of reset tokens and of biometric frames, user enumeration through password recovery, uploads with a valid declared type and invalid content, and deletion of an employee who already has attendance history.

The suite's boundaries are documented as explicitly as its coverage. It does not exercise end-to-end recognition through a real camera, anti-spoofing, browser-level frontend behavior, classifier accuracy as a metric, or migration against a populated legacy database.

These tests and CI workflows belong to the private repository and are not executed from this public documentation repository. Field deployment adds a separate acceptance layer for real devices and operating conditions; it does not turn the pilot into a compliance certification.

### Auditing the Package, Not the Working Tree

A passing suite says nothing about what was packaged. That distinction stopped being theoretical: a review of the built release — the images themselves and the documentation exactly as a client would receive it — found that the delivered inference image carried a classification model that had never been validated.

The recorded checksum for the training checkpoint did not match the file on disk. The intuitive reading was a stale record, and it was wrong: the checksum was correct, and an unpromoted later experiment had overwritten the promoted checkpoint. The packaged ONNX model matched no versioned checkpoint at all, a divergence visible only by comparing per-image probabilities.

The historical metrics did not reveal this, because they were not comparable to each other: each training run had used a different data split. Measuring both checkpoints on the same held-out test set, inside the packaged image and under the runtime that ships to the client, gave **95.31% for the promoted model against 76.56% for the one being delivered**.

The root cause was not an isolated oversight. The documented export command could not run at all, because the dependencies its own script instructed the reader to install had never been declared. A broken official path pushes work toward ad-hoc execution, and provenance is lost there.

Three corrections followed:

* the release gate verified only that model files *existed*; existence was never in question, the pairing was. It now verifies checksums and reports expected against obtained;
* two independent checksums prove each file against itself and neither proves that one was derived from the other, so the export step now records that link and the release verifies it;
* the documented export path was restored to working order, and the export is reproducible — run twice, byte-for-byte identical.

The generalizable lesson is not about machine learning. Test suites validate source code; they do not inspect the artifact a client installs. Auditing the package is a separate activity from testing the code, and it needs its own gate.

## Measured Performance and Known Limits

Load testing was run against a local instance with the face engine on **CPU**, and the results are documented as measured rather than as targets.

| Scenario | Observed behavior |
| :--- | :--- |
| Simultaneous logins | Stable to 50; failures beyond that traced to the connection-pool issue described above, since corrected but not yet re-measured |
| 1:N facial identification | No errors up to 20 concurrent requests, but latency grows sharply; practical interactive capacity is near 5 |
| Mixed entry-time peak | No failures; facial latency dominates response time |

Two honest caveats accompany those numbers. The concurrent identification requests used a single biometric identity, so they measure API and model concurrency rather than a realistic population of distinct identities. And the results reflect CPU execution; they cannot be extrapolated to a GPU deployment.

The delivery documentation carries a corresponding catalog of known limitations, classified by severity, covering regulatory scope, capacity without a GPU, offline contingency, data-governance obligations that belong to the operating institution, and functionality deliberately left out of scope.

Publishing measured limits alongside capabilities is intentional. A system described only by what it does well is not documented — it is advertised.

## Design Principles

* Keep blocking work outside the asynchronous event loop.
* Isolate heavy Machine Learning dependencies from the primary API.
* Treat biometric representations as sensitive data.
* Use reproducible database migrations and explicit configuration.
* Validate production containers without relying on development bind mounts.
* Prefer clear architectural boundaries over premature service decomposition.
* Combine automated decisions with human review when classification uncertainty is meaningful.
* Hold a pooled resource only while it is actually in use.
* Treat privilege escalation between roles as a test case, not an implementation detail.
* State regulatory and capacity boundaries explicitly; partial compliance claimed as full is worse than none.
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
