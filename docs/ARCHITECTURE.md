# 🏗️ System Architecture

## Overall Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     USER BROWSER                            │
│                  http://localhost:3000                       │
└────────────────────┬────────────────────────────────────────┘
                     │
                     │ HTTP/REST
                     │
┌────────────────────▼────────────────────────────────────────┐
│                  REACT FRONTEND                             │
│              (Node.js + React 18)                           │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  Dashboard   │  │   Analyze    │  │ Model Info   │      │
│  │   Page       │  │  Contract    │  │    Page      │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐                        │
│  │  Features    │  │   History    │                        │
│  │   Page       │  │    Page      │                        │
│  └──────────────┘  └──────────────┘                        │
│                                                              │
│  ┌────────────────────────────────────┐                    │
│  │        Sidebar Navigation           │                    │
│  └────────────────────────────────────┘                    │
│                                                              │
└────────────────────┬────────────────────────────────────────┘
                     │
                     │ REST API
                     │ JSON over HTTP
                     │
┌────────────────────▼────────────────────────────────────────┐
│                  FASTAPI BACKEND                            │
│              (Python 3.8+ + FastAPI)                        │
│              http://localhost:8000                          │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              API Routes                              │  │
│  ├──────────────────────────────────────────────────────┤  │
│  │ POST   /api/analyze          → Analyze Contract      │  │
│  │ GET    /api/model-info       → Get Model Details     │  │
│  │ GET    /api/features         → Get Feature List      │  │
│  │ GET    /api/stats            → Get Statistics        │  │
│  │ GET    /api/history          → Get Analysis History  │  │
│  │ GET    /api/health           → Health Check          │  │
│  │ GET    /docs                 → API Documentation     │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │         Middleware & Utilities                       │  │
│  ├──────────────────────────────────────────────────────┤  │
│  │ CORS Handler        → Cross-Origin Requests         │  │
│  │ Error Handler       → Exception Management           │  │
│  │ Logging             → Request/Response Logging       │  │
│  │ Validation          → Input Validation              │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                              │
└────────────────────┬────────────────────────────────────────┘
                     │
                     │ File Access
                     │
┌────────────────────▼────────────────────────────────────────┐
│                   ML MODELS                                 │
│              (PyTorch + Transformers)                       │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │    ASSBert Model (assbert_best.pth)                  │  │
│  │                                                       │  │
│  │  Attention-based Smart Contract BERT                 │  │
│  │  • Encoder: microsoft/codebert-base                 │  │
│  │  • Attention Pooling: 8 heads                       │  │
│  │  • Max Sequence Length: 512 tokens                  │  │
│  │  • Classes: 4 vulnerability types                   │  │
│  │  • Active Learning: Enabled                         │  │
│  │  • Semi-Supervised Learning: Enabled                │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │    CodeBERT Tokenizer                                │  │
│  │                                                       │  │
│  │  Transformer Tokenizer                               │  │
│  │  • Source: microsoft/codebert-base                  │  │
│  │  • Converts code → token embeddings                 │  │
│  │  • Context-aware representations                    │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                              │
└─────────────────────────────────────────────────────────────┘


```

---

## Data Flow Diagram

```
┌─────────────────────┐
│  User Input Code    │
│  (Solidity)         │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────────────────────┐
│  Frontend Processing                │
│ ┌───────────────────────────────┐  │
│ │ 1. Validate Code Syntax       │  │
│ │ 2. Prepare JSON Payload       │  │
│ │ 3. Show Loading State         │  │
│ └───────────────────────────────┘  │
└──────────┬──────────────────────────┘
           │
           │ HTTP POST /api/analyze
           │
           ▼
┌─────────────────────────────────────┐
│  Backend Processing                 │
│ ┌───────────────────────────────┐  │
│ │ 1. Validate Input             │  │
│ │ 2. Remove Comments            │  │
│ │ 3. Normalize Text (lowercase) │  │
│ └───────────────────────────────┘  │
└──────────┬──────────────────────────┘
           │
           ▼
┌─────────────────────────────────────┐
│  Feature Extraction                 │
│ ┌───────────────────────────────┐  │
│ │ 1. Tokenize with CodeBERT     │  │
│ │ 2. Generate Token Embeddings  │  │
│ │ 3. Apply Attention Pooling    │  │
│ │ 4. Create Feature Vector      │  │
│ └───────────────────────────────┘  │
└──────────┬──────────────────────────┘
           │
           ▼
┌─────────────────────────────────────┐
│  Model Prediction                   │
│ ┌───────────────────────────────┐  │
│ │ ASSBert Classifier            │  │
│ │                               │  │
│ │ Input: Token Sequence (512)   │  │
│ │ ↓                             │  │
│ │ CodeBERT Encoder              │  │
│ │ ↓                             │  │
│ │ Multi-Head Attention Pool     │  │
│ │ ↓                             │  │
│ │ Output: Class + Probabilities │  │
│ └───────────────────────────────┘  │
└──────────┬──────────────────────────┘
           │
           ▼
┌─────────────────────────────────────┐
│  Post-Processing                    │
│ ┌───────────────────────────────┐  │
│ │ 1. Calculate Confidence       │  │
│ │ 2. Extract Top Features       │  │
│ │ 3. Generate Explanation       │  │
│ │ 4. Format Response JSON       │  │
│ └───────────────────────────────┘  │
└──────────┬──────────────────────────┘
           │
           │ HTTP 200 OK + JSON
           │
           ▼
┌─────────────────────────────────────┐
│  Frontend Display                   │
│ ┌───────────────────────────────┐  │
│ │ 1. Parse Response             │  │
│ │ 2. Show Prediction Badge      │  │
│ │ 3. Display Confidence Score   │  │
│ │ 4. List Top Features          │  │
│ │ 5. Show Probability Chart     │  │
│ └───────────────────────────────┘  │
└──────────────────────────────────────┘

```

---

## Class Architecture

```
FRONTEND (React Components)
├── App.jsx
│   ├── Dashboard
│   │   ├── StatCard (x4)
│   │   └── RecentActivity
│   │
│   ├── AnalyzeContract
│   │   ├── CodeInput (textarea)
│   │   ├── TabButtons
│   │   ├── AnalyzeButton
│   │   ├── ResultCard
│   │   │   ├── MetricsDisplay
│   │   │   ├── ProbabilityChart
│   │   │   ├── FeaturesGrid
│   │   │   └── ExplanationBox
│   │   └── Options
│   │       ├── SHAPCheckbox
│   │       └── LlamaCheckbox
│   │
│   ├── ModelInfo
│   │   ├── InfoCard (x3)
│   │   ├── MetricsGrid
│   │   └── ClassificationList
│   │
│   ├── Features
│   │   ├── SearchBox
│   │   ├── FeatureList
│   │   └── FeatureStats
│   │
│   ├── History
│   │   └── HistoryTable
│   │
│   └── Sidebar
│       ├── Logo
│       ├── NavItem (x5)
│       └── SettingsButton

BACKEND (FastAPI)
├── main.py
│   ├── Routes
│   │   ├── POST /api/analyze
│   │   ├── GET /api/model-info
│   │   ├── GET /api/features
│   │   ├── GET /api/stats
│   │   ├── GET /api/history
│   │   └── GET /api/health
│   │
│   ├── Models (Pydantic)
│   │   ├── AnalyzeRequest
│   │   └── AnalyzeResponse
│   │
│   ├── Utilities
│   │   ├── remove_comments()
│   │   ├── preprocess_code()
│   │   ├── get_top_features()
│   │   └── Logging
│   │
│   └── Dependencies
│       ├── ASSBert Model (PyTorch)
│       └── CodeBERT Tokenizer (Transformers)

```

---

## Deployment Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      DOCKER ENVIRONMENT                     │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌─────────────────────┐  ┌──────────────────────────────┐ │
│  │  FRONTEND CONTAINER │  │ BACKEND CONTAINER            │ │
│  │  ┌───────────────┐  │  │ ┌────────────────────────┐   │ │
│  │  │ Node.js       │  │  │ │ Python 3.10            │   │ │
│  │  │ npm packages  │  │  │ │ FastAPI                │   │ │
│  │  │ React build   │  │  │ │ Uvicorn ASGI           │   │ │
│  │  │ nginx server  │  │  │ │ Scikit-learn           │   │ │
│  │  └───────────────┘  │  │ │ Dependencies           │   │ │
│  │  Port: 3000         │  │ │ Models (.joblib)       │   │ │
│  └─────────────────────┘  │ └────────────────────────┘   │ │
│                           │ Port: 8000                    │ │
│                           └──────────────────────────────┘ │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              SHARED VOLUMES                          │  │
│  │ • Model files (.joblib)                             │  │
│  │ • Configuration files                              │  │
│  │ • Logs                                             │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                              │
└─────────────────────┬──────────────────────────────────────┘
                      │
                      │ Exposed Ports
                      │
        ┌─────────────┴─────────────┐
        │                           │
    3000 HTTP               8000 HTTP
   Frontend              Backend API

```

---

## File Organization

```
Source Code Structure:
```
smartcontract-analyzer/
│
├── frontend/src/                    # React Source Code
│   ├── components/                  # Reusable Components
│   │   └── Sidebar/                 # Navigation Sidebar
│   │
│   ├── pages/                       # Page Components
│   │   ├── Dashboard/               # Statistics Page
│   │   ├── AnalyzeContract/         # Main Analysis Page
│   │   ├── ModelInfo/               # Model Details Page
│   │   ├── Features/                # Feature List Page
│   │   └── History/                 # History Page
│   │
│   ├── App.jsx                      # Main App Component
│   ├── index.js                     # React Entry Point
│   └── Global Styles
│
├── backend/                         # Python Source Code
│   └── main.py                      # FastAPI Application
│       ├── Routes                   # API Endpoints
│       ├── Models                   # Pydantic Models
│       ├── Utilities                # Helper Functions
│       └── Dependencies             # ML Models
│
├── Public Assets/                   # Static Files
│   └── index.html                   # HTML Template
│
├── Models/                          # Trained Models
│   └── assbert_best.pth             # ASSBert Checkpoint
│
├── Data/                            # Training Data
│   └── dataset/SC_4label.csv
│
├── Configuration/                   # Config Files
│   ├── setup.bat / setup.sh         # Setup Scripts
│   ├── start-app.bat / start-app.sh # Start Scripts
│   ├── docker-compose.yml           # Docker Config
│   ├── Dockerfile                   # Docker Images
│   └── .env files                   # Environment Vars
│
└── Documentation/                   # Documentation
    ├── README.md                    # Main Docs
    ├── QUICKSTART.md                # Quick Start
    ├── INSTALLATION.md              # Installation
    ├── PROJECT_SUMMARY.md           # Project Summary
    ├── SETUP_COMPLETE.md            # Completion Notes
    └── ARCHITECTURE.md              # This File

```

---

## Technology Stack

```
┌──────────────────────────────────────────────────────────┐
│ FRONTEND STACK                                           │
├──────────────────────────────────────────────────────────┤
│ • React 18.2.0         - UI Framework                   │
│ • React Router v6      - Client-side Routing            │
│ • Axios 1.4.0          - HTTP Client                    │
│ • Lucide React         - Icon Library                   │
│ • CSS3                 - Styling (Custom)               │
│ • Node.js 14+          - Runtime                        │
│ • npm/yarn             - Package Manager                │
└──────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────┐
│ BACKEND STACK                                            │
├──────────────────────────────────────────────────────────┤
│ • FastAPI 0.104        - Web Framework                  │
│ • Uvicorn 0.24         - ASGI Server                    │
│ • Python 3.8+          - Language                       │
│ • PyTorch 2.x          - Deep Learning Framework        │
│ • Transformers 4.x     - Hugging Face Library           │
│ • Pydantic 2.5         - Data Validation               │
│ • NumPy/Pandas         - Data Processing               │
└──────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────┐
│ DEPLOYMENT STACK                                         │
├──────────────────────────────────────────────────────────┤
│ • Docker               - Containerization               │
│ • Docker Compose       - Orchestration                  │
│ • Git                  - Version Control                │
│ • CI/CD Ready          - Integration Ready              │
└──────────────────────────────────────────────────────────┘

```

---

## API Request/Response Cycle

```
CLIENT REQUEST
│
├─ Method: POST
├─ Endpoint: /api/analyze
├─ Headers:
│  └─ Content-Type: application/json
└─ Body:
   └─ {
      "code": "pragma solidity ...",
      "include_shap": true,
      "include_llama": false
    }

PROCESSING PIPELINE
│
├─ 1. Validate Request
│   └─ Check if code is not empty
│
├─ 2. Preprocess
│   ├─ Remove comments (/* */ and //)
│   └─ Convert to lowercase
│
├─ 3. Tokenize
│   ├─ CodeBERT tokenization
│   └─ Generate attention masks
│
├─ 4. Predict
│   ├─ ASSBert inference
│   ├─ Get class prediction
│   └─ Get probabilities + uncertainty
│
├─ 5. Post-Process
│   ├─ Calculate confidence
│   ├─ Extract top 10 features
│   └─ Generate explanation
│
└─ 6. Format Response

SERVER RESPONSE
│
├─ Status: 200 OK
├─ Headers:
│  └─ Content-Type: application/json
└─ Body:
   └─ {
      "prediction": 2,
      "probabilities": [0.08, 0.15, 0.62, 0.15],
      "confidence": 0.62,
      "top_features": ["call", "msg", ...],
      "explanation": "..."
    }

```

---

**System is fully architected and ready for production deployment!** 🚀
