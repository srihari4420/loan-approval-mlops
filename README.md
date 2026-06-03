# Loan Default Risk Scoring Platform

[![CI](https://github.com/srihari4420/loan-approval-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/srihari4420/loan-approval-mlops/actions)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Coverage](https://img.shields.io/badge/coverage-75%25-green)
![License](https://img.shields.io/badge/license-MIT-blue)
![Deploy](https://img.shields.io/badge/deployed-Cloud%20Run-4285F4)

Production-grade MLOps platform for loan default risk classification. End-to-end: data validation → champion/challenger model serving → SHAP explainability → drift monitoring → automated retraining → containerised deployment.

> **Live demo:** https://loan-mlops-api-1093412478504.europe-west2.run.app/
>
> Form-based UI at the root URL, Swagger interactive docs at `/docs`.

---

## At a glance

| What | How |
|---|---|
| **Model** | XGBoost classifier, 0.76 ROC-AUC on 60k held-out test set |
| **Dataset** | Home Credit Default Risk (Kaggle) — 307k applications, 8% default rate, 122 features |
| **Serving** | FastAPI with ~150ms median latency including SHAP explanations |
| **A/B testing** | Champion/challenger with deterministic SHA-256 routing (90/10 split) |
| **Audit trail** | Every prediction logged with correlation ID, model version, cohort, factors |
| **Drift monitoring** | Evidently AI across 105 features, automated retraining via Prefect |
| **Deployment** | Multi-stage Docker → Google Cloud Run with HTTPS and autoscaling |
| **Testing** | 70+ tests at 75% coverage, 5-stage GitHub Actions CI |

---

## Architecture

```
┌─────────────────┐
│   Client / UI   │
│  (form or API)  │
└────────┬────────┘
         │  HTTPS
         ▼
┌──────────────────────────────────────────────────┐
│            Google Cloud Run (autoscaling)        │
│  ┌────────────────────────────────────────────┐  │
│  │   FastAPI service                          │  │
│  │   ┌──────────┐  ┌──────────┐  ┌─────────┐ │  │
│  │   │ /health  │  │ /predict │  │ /stats  │ │  │
│  │   └──────────┘  └────┬─────┘  └─────────┘ │  │
│  │                       │                    │  │
│  │   Correlation ID middleware                │  │
│  │   ↓                                        │  │
│  │   SHA-256 routing → champion or challenger │  │
│  │   ↓                                        │  │
│  │   XGBoost / LogReg pipeline                │  │
│  │   ↓                                        │  │
│  │   SHAP explanation                         │  │
│  │   ↓                                        │  │
│  │   Audit log (SQLAlchemy → SQLite/Postgres) │  │
│  └────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────┐
│   MLflow registry │ Evidently drift │ Prefect    │
│   (versioned)     │ (105 features)  │ (retrain)  │
└──────────────────────────────────────────────────┘
```

---

## Quick start

### Try it live
1. Open [https://loan-mlops-api-476eqb4qnq-nw.a.run.app][(https://loan-mlops-api-476eqb4qnq-nw.a.run.app)](https://loan-mlops-api-1093412478504.europe-west2.run.app/)
2. The form is pre-filled with realistic defaults
3. Click **Score Application**

### Run locally

Requires Python 3.12 and [uv].

```bash
git clone https://github.com/srihari4420/loan-approval-mlops.git
cd loan-approval-mlops
uv sync

# Fetch the training data (~280MB)
# Download from https://www.kaggle.com/competitions/home-credit-default-risk
# and place application_train.csv in data/raw/

# Train models
uv run python -m loan_mlops.train model=xgboost
uv run python -m loan_mlops.train model=baseline

# Serve the API
uv run uvicorn loan_mlops.api.app:app --port 8000
```

Open http://localhost:8000 for the UI or http://localhost:8000/docs for Swagger.

### Run via Docker

```bash
docker build -t loan-mlops:latest .
docker run -p 8080:8080 loan-mlops:latest
```

The Docker build retrains models inside the image to guarantee environment parity — no version-drift bugs at runtime.

---

## API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Form-based UI for live demo |
| `/health` | GET | Model load status and version |
| `/predict` | POST | Score a loan application; returns decision, probability, model version, SHAP factors |
| `/stats` | GET | Per-cohort aggregate metrics |
| `/docs` | GET | Interactive Swagger UI |

### Example request

```bash
curl -X POST https://loan-mlops-api-476eqb4qnq-nw.a.run.app/predict \
  -H "Content-Type: application/json" \
  -H "X-Correlation-ID: my-trace-001" \
  -d '{
    "application_id": "demo-001",
    "CODE_GENDER": "M",
    "DAYS_BIRTH": -12000,
    "CNT_CHILDREN": 1,
    "NAME_INCOME_TYPE": "Working",
    "NAME_EDUCATION_TYPE": "Higher education",
    "AMT_INCOME_TOTAL": 180000,
    "DAYS_EMPLOYED": -2000,
    "OCCUPATION_TYPE": "Core staff",
    "NAME_CONTRACT_TYPE": "Cash loans",
    "AMT_CREDIT": 500000,
    "AMT_ANNUITY": 24000,
    "AMT_GOODS_PRICE": 450000,
    "EXT_SOURCE_1": 0.7,
    "EXT_SOURCE_2": 0.6,
    "EXT_SOURCE_3": 0.5
  }'
```

### Example response

```json
{
  "application_id": "demo-001",
  "decision": "approve",
  "default_probability": 0.338,
  "threshold": 0.5,
  "model_version": "xgboost_v1",
  "risk_factors": [],
  "protective_factors": [],
  "correlation_id": "my-trace-001"
}
```

The same correlation ID returns in the `x-correlation-id` response header and is written to the audit log — enabling full request tracing across the prediction lifecycle.

---

## Project structure

```
loan-approval-mlops/
├── .github/workflows/         5-stage CI pipeline
├── conf/                      Hydra configuration
│   ├── config.yaml
│   ├── model/                 baseline.yaml, xgboost.yaml
│   └── training/default.yaml
├── data/raw/                  DVC-tracked training data
├── docs/                      Data cards, drift reports, architecture
├── models/                    Trained joblib artefacts (gitignored)
├── scripts/                   Smoke tests, drift triggers
├── src/loan_mlops/
│   ├── api/
│   │   ├── app.py             FastAPI service
│   │   ├── db.py              SQLAlchemy audit log
│   │   ├── dependencies.py    Champion/challenger injection
│   │   ├── routing.py         SHA-256 cohort assignment
│   │   ├── schemas.py         Pydantic request/response
│   │   ├── settings.py        pydantic-settings configuration
│   │   └── static/index.html  Form-based UI
│   ├── flows/                 Prefect orchestration
│   │   ├── drift_check.py     Scheduled drift detection
│   │   └── retrain.py         Automated retraining
│   ├── data.py                Pandera schema validation
│   ├── drift.py               Evidently drift detection
│   ├── explain.py             SHAP per-prediction explanations
│   ├── features.py            ColumnTransformer pipeline
│   ├── logging_setup.py       Structured JSON + correlation IDs
│   ├── model.py               Train, evaluate, persist
│   ├── tracking.py            MLflow registry integration
│   ├── train.py               Hydra-driven training entrypoint
│   └── tuning.py              Optuna hyperparameter search
├── tests/                     70+ tests, 75% coverage
├── Dockerfile                 Multi-stage build with in-container retraining
├── pyproject.toml             uv-managed dependencies
└── uv.lock                    Reproducible builds
```

---

## Engineering practices

### Reproducibility
- `uv.lock` pins every dependency transitively
- `.python-version` pins Python interpreter
- DVC tracks training data with MD5 fingerprints
- Hydra config makes every training run reproducible from a single YAML

### Type safety
- Mypy strict mode across `src/`
- Full type hints on every function signature
- Pydantic schemas validate API requests with `extra="forbid"`

### Testing
- 70+ tests covering unit logic, integration paths, and end-to-end flows
- pytest fixtures with parametrisation
- `pytest.mark.skipif` for environment-dependent tests (e.g. SHAP optional)
- In-memory SQLite via SQLAlchemy `StaticPool` for integration tests
- Coverage gate enforced in CI

### CI/CD
GitHub Actions, 5 stages on every PR:

1. **Lint** — ruff check + format verification
2. **Typecheck** — mypy strict mode
3. **Test matrix** — pytest on Python 3.11 + 3.12
4. **Security audit** — pip-audit for known CVEs
5. **License audit** — verify all dependencies have permissive licences

Branch protection on `main` requires all stages green before merge.

### Observability
- Structured JSON logs (human-readable in dev, JSON in prod)
- Correlation IDs propagate through middleware → logs → audit log → response headers
- Per-cohort performance tracked via `/stats` endpoint

### Resilience
- Model registry loads with graceful fallback to local files
- Audit log failures are caught and logged but don't break predictions
- Pandera schema validation rejects malformed inputs before they reach the model
- Multi-stage Docker build runs as non-root user with healthcheck

---

## MLOps capabilities

### Experiment tracking & model registry
- **MLflow** logs every training run with params, metrics, and artefacts
- Model registry with staged promotion (None → Staging → Production)
- API loads from registry by default, falls back to local joblib if unavailable

### Hyperparameter tuning
- **Optuna** Bayesian search over XGBoost parameter space (30 trials)
- TPE sampler for sequential model-based optimisation
- Finding: model is feature-bounded, not hyperparameter-bounded — top Kaggle solutions reach 0.79+ through bureau/previous-application feature engineering

### A/B testing
- Champion (XGBoost) + challenger (Logistic Regression) served simultaneously
- Deterministic SHA-256 routing on application ID — same applicant always sees the same model
- Per-cohort performance tracked via SQLAlchemy audit log

### Drift detection
- **Evidently AI** compares production data against training reference
- Wasserstein distance for numeric columns, chi-squared for categorical
- Configurable threshold; system flags overall drift when > 50% of features drift
- Verified via synthetic drift injection (2x perturbation triggers 66% drift detection)

### Automated retraining
- **Prefect** orchestrates scheduled drift checks
- When drift exceeds threshold, retraining flow runs the full training pipeline
- New model registered to MLflow but not auto-promoted — promotion gated by validation

---

## Deployment

Deployed to Google Cloud Run via multi-stage Docker build.

```
┌─────────────────────────────────────────┐
│  Stage 1: Builder                       │
│  ├── Install dependencies via uv         │
│  ├── Copy source                         │
│  └── Train models inside image           │
│      (guarantees env parity)             │
└─────────────────┬───────────────────────┘
                  │ COPY --from=builder
                  ▼
┌─────────────────────────────────────────┐
│  Stage 2: Runtime                       │
│  ├── Slim Python 3.12 base               │
│  ├── Copy venv + source + trained models │
│  ├── Run as non-root user (UID 1001)     │
│  ├── Healthcheck on /health              │
│  └── Uvicorn on $PORT (Cloud Run sets it)│
└─────────────────────────────────────────┘
```

### Deploy yourself

```bash
# Build
docker build -t loan-mlops:latest .

# Tag for Artifact Registry
PROJECT_ID=$(gcloud config get-value project)
IMAGE="europe-west2-docker.pkg.dev/$PROJECT_ID/loan-mlops/api:v1"
docker tag loan-mlops:latest $IMAGE

# Push and deploy
docker push $IMAGE
gcloud run deploy loan-mlops-api \
    --image=$IMAGE \
    --region=europe-west2 \
    --allow-unauthenticated \
    --memory=2Gi --cpu=2 \
    --port=8080 \
    --max-instances=3
```

---

## Dataset

**Home Credit Default Risk** (Kaggle competition, 2018):

- 307,511 loan applications from Home Credit Group
- Binary target: loan default within 24 months (8% positive rate)
- 122 features including demographics, employment, credit bureau data, external scores
- Heavy class imbalance handled via XGBoost `scale_pos_weight`
- `DAYS_EMPLOYED` sentinel value (`365243`) flagged as informative missingness

Top Kaggle solutions reach ~0.79 ROC-AUC by joining additional tables (bureau, previous_application, instalments_payments). This project uses application_train.csv only — feature engineering across the full data model would be the natural next step.

---

## What I'd add for real bank production

This is production-*shaped*, not production-*running*. Honest list of what's still needed:

1. **Authentication** — OAuth2 / mTLS instead of unauthenticated public access
2. **Postgres** for the audit log (one env var change with current SQLAlchemy setup)
3. **Dedicated MLflow tracking server** with Postgres + GCS artefacts (file backend doesn't scale)
4. **Load testing** with Locust or k6 to baseline p99 latency under concurrent traffic
5. **Statistical significance testing** on champion/challenger outcomes (chi-squared on approval rate, t-test on AUC)
6. **Monitoring & alerting** via Grafana + PagerDuty integration
7. **Multi-region failover** for disaster recovery
8. **Secrets management** via Google Secret Manager or HashiCorp Vault
9. **Rate limiting** to prevent abuse and contain costs
10. **Terraform** for infrastructure-as-code


---

## Tech stack

**Languages & frameworks:** Python 3.12 · FastAPI · Pydantic

**ML:** XGBoost · LightGBM · scikit-learn · SHAP · MLflow · Optuna

**Data & validation:** pandas · numpy · Pandera · DVC · Hydra

**Storage & messaging:** SQLAlchemy 2.0 · SQLite (dev) / Postgres (prod)

**MLOps:** Evidently AI · Prefect

**Testing & quality:** pytest · pytest-cov · ruff · mypy strict · pre-commit

**Infra:** uv · Docker (multi-stage) · Google Cloud Run · GitHub Actions


---

## License

MIT. See [LICENSE](LICENSE).

---

Built by [Srihari](https://github.com/srihari4420) · 2026
