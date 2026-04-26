# Coding Agent Instructions

Welcome! This document provides instructions and context for AI coding agents exploring or contributing to this workspace.

## 📖 Architecture & Quickstart

- **Architecture Overview:** See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Getting Started:** See [docs/README.md](docs/README.md) and [docs/QUICKSTART.md](docs/QUICKSTART.md)

## 🛠️ Tech Stack & Conventions

- **Frontend:** React 18 (Node.js), Craco (`npm install -D @craco/craco`), Firebase for services. Run `npm run build` from `frontend/`. 
- **Backend:** FastAPI (Python 3.8+). Endpoints in `backend/api/routes.py` and `backend/main.py`.
- **Machine Learning Scripts:** PyTorch and scikit-learn training scripts for vulnerability detection models (SMOTE, Ensemble, AL/SSL, K-fold) in `scripts/python/`.

## 🚦 Commands 

Use these provided batch files when requested to spin up or manage the project components (they run on Windows):
- `start_all.bat` - Starts both frontend and backend
- `start_backend.bat` - Starts the FastAPI server (`http://localhost:8000`)
- `start_frontend.bat` - Starts the React frontend (`http://localhost:3000`)
- `clean_models.bat` - Cleans generated machine learning models
- `install_smote.bat` - Runs SMOTE installation pipeline

## 🤖 AI Guidelines

- **Minimal Modifications:** When interacting with ML scripts in `scripts/python/` or the FastAPI `backend/`, avoid breaking existing paths or altering the model serialization format (`.pt`/`.joblib`) unless intentionally optimizing.
- **Frontend Changes:** Ensure Firebase-related services in `frontend/src/services/` are maintained. Do not modify the existing UI components (`frontend/src/pages/`, `frontend/src/components/`) without ensuring responsive, multi-page routing layout is preserved.
- **Paths:** Refer to data via the `dataset/` or `data/` directories when loading `.csv` files or raw `.sol` contracts.
- **Linking, not copying:** If you need specific API or architectural flow documentation, refer directly to `docs/ARCHITECTURE.md` as needed. Do not recreate these docs.
