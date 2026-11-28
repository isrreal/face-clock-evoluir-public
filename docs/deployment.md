# Deployment guide

This guide describes a generic deployment workflow for Face Clock Evoluir. It is intentionally environment-agnostic: replace the example values with secrets and infrastructure settings managed by your organization.

## Current delivery context

The REP-P system is undergoing homologation. The documented `v1.3.0-rc.3` deployment is in an institutional test environment; test deployment and homologation are separate statuses, and the deployment does not mean approval or certification is complete. Calibration with the institution's real population remains necessary.

The institution's existing timekeeping system remains the official record during testing; no payroll integration is implied. Site-specific domains, credentials, network settings, participant information, and test evidence remain private.

## Prerequisites

- Docker Engine and Docker Compose v2.
- Internet access on the target host for public base images, outbound mail, and the encrypted tunnel.
- Check disk requirements for the complete exported package separately from the inference-image measurement; the current documented inference image is 423 MB.
- The documented `v1.3.0-rc.3` inference target is CPU-only; a GPU deployment is not benchmarked here.

## Delivery model

The target host receives prebuilt images and a small operational package. It does not receive source code, Python dependencies, or model weights as separate artifacts.

Model weights are baked into the versioned images. This is a deliberate choice: the host performs no model download on first boot, and the image tag ties application code, dependencies, and model version to a single identifier. An offline or tightly controlled host can therefore be provisioned without runtime network access to model registries.

A release script builds both images, exports them to a single archive, generates a checksum, and assembles the package together with the production Compose file, the environment template, the operational scripts, and the delivery documentation.

## Configure the target host

```bash
tar xzf faceclock-delivery.tar.gz
cd faceclock-delivery
sha256sum -c faceclock-images.tar.sha256
docker load -i faceclock-images.tar
cp .env.example .env
```

Set the real values in `.env` before starting the stack.

### Independent secrets

Several unrelated secrets are required, and they must be generated separately rather than reused across roles:

| Purpose | Consequence of reuse |
| :--- | :--- |
| Session token signing | Compromise of any one secret would extend to session forgery |
| First-run setup authorization | Whoever holds it could bootstrap an administrator account |
| Attendance receipt signing | Receipt integrity would no longer be independently verifiable |
| Terminal maintenance PIN | Terminal provisioning would be exposed |

Generate each with a cryptographically secure tool:

```bash
openssl rand -hex 32
```

The deployment script validates that the required values are present, that none still contains a placeholder, and that the independent secrets differ from one another. The application itself refuses to start in production when a required value is missing, so validating early converts an opaque health-check timeout into a message naming the missing variable.

Never commit the real environment file or place credentials in the Compose file.

### Connection pool sizing

The database pool is configured explicitly and applies **per worker process**. The ceiling per worker must fit within the database server's connection limit, minus reserved connections, divided by the number of workers. Raising the pool beyond that trades a pool timeout for a connection refusal from the database itself; increasing the server's own limit is the prerequisite for going further.

## Start and validate the stack

A validated deployment script brings up the services in dependency order, waits for each health check, verifies mail connectivity without sending a message, connects the tunnel, and confirms the public URL answers over HTTPS. It aborts rather than leaving a half-configured system running.

```bash
docker compose -f docker-compose.prod.yml ps
docker compose -f docker-compose.prod.yml logs -f backend ml-api
curl -s https://<your-domain>/health
```

The backend runs database migrations during production startup. The health endpoint reports database connectivity, writability of the upload directories, mail configuration, and whether the institutional calendar has been configured. The calendar signal is diagnostic rather than fatal, so that a fresh installation remains reachable for an administrator to complete that configuration.

### Tunnel transport

The tunnel is pinned to an HTTP/2 (TCP) transport rather than the default QUIC (UDP). On networks that degrade or block UDP, QUIC connections enter a reconnection loop and the application becomes intermittently slow behind the tunnel. This was diagnosed in practice, and the setting is preserved in both development and production configurations.

## First use

With an empty database, the application presents a first-run screen that creates the initial administrator. It requires the setup secret in addition to the account details, and disables itself afterward.

The institutional calendar should be configured immediately after. Until it exists, working-time calculations treat every day as a standard working day.

## Persistence and backups

Production data is stored in named Docker volumes for the database, uploaded documents, profile photos, and the ML dataset. Recreating containers does not remove these volumes; only an explicit volume-removing teardown does.

A backup script captures a consistent database dump together with the persisted files and writes checksums for verification. A companion restore script verifies those checksums before touching any data and requires explicit confirmation.

Backups must be scheduled by the operating institution — the script does not run itself. Copy each set to encrypted storage off the host, and exercise restoration periodically in a test environment rather than for the first time during an incident.

## Updates and rollback

Load the new image archive and re-run the validated deployment. Keep the previous archive and a fresh backup until the new version has passed its smoke tests; that pair is the rollback path.

## CPU inference image and ONNX parity

The documented `v1.3.0-rc.3` inference target is a CPU-only server. The MLOps path removes CUDA/PyTorch runtime dependencies, exports the classifier to ONNX Runtime, and optimizes image packaging. These combined changes reduced the inference image from 8.06 GB to 423 MB (94.8%). A separate multi-stage Docker build comparison, with the runtime held fixed, saved 32.9 MiB (7.4%); this isolated gain is distinct from the combined reduction.

On 44 images with identical preprocessing, the maximum PyTorch-to-ONNX probability difference was 9.4e-05 and no decision changed at the tested threshold. This is a parity result for that image set; it does not establish general model quality, real-world performance, or GPU capacity.

## Operational responsibilities

The software emits the signals; the surrounding operational practice belongs to the deploying organization.

- [ ] Secrets are stored outside version control and generated independently.
- [ ] Backups are **scheduled**, copied off-host, and encrypted.
- [ ] Restoration has been tested outside of an incident.
- [ ] The health endpoint is monitored, with an alert routed to a named owner.
- [ ] Edge rate limiting is configured for authentication, password recovery, and terminal activation; in-application lockout is a second barrier, not the first.
- [ ] Log rotation and retention are defined.
- [ ] A data-protection policy exists covering legal basis, retention, and subject requests, given that facial biometrics are sensitive personal data.
