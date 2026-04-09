# Smart Contract Vulnerability Detection System - Update Summary

## Overview

This document summarizes the updates made to ensure consistent dataset, model, and frontend-backend integration.

## 1. Dataset Cleaning and Balancing

### Changes Made:
- Created `scripts/python/prepare_balanced_dataset.py` to clean and balance the dataset
- Removed path-based labels (e.g., `/content/drive/My Drive/SC_Dataset/reentrancy (RE)/`)
- Cleaned smart contract code by removing GitHub URLs, file paths, and unnecessary metadata
- Applied SMOTE to balance the dataset

### Dataset Files:
- **Source**: `dataset/SC_4label.csv` (original 2,217 samples)
- **Output**: `dataset/balanced_SC_dataset.csv` (10,000 samples, balanced)
- **Training Split**: `dataset/SC_train.csv` (8,000 samples)
- **Test Split**: `dataset/SC_test.csv` (2,000 samples)

### Class Distribution (After SMOTE):
| Class | Count | Percentage |
|-------|-------|------------|
| Reentrancy | 2,500 | 25% |
| Integer Overflow | 2,500 | 25% |
| Timestamp Dependency | 2,500 | 25% |
| Dangerous Delegatecall | 2,500 | 25% |

## 2. Configuration Updates (4-Class System)

### Updated Files:
1. `backend/data_preprocessing.py` - VULNERABILITY_CLASSES, NUM_CLASSES
2. `backend/model/infer.py` - CLASS_NAMES, NUM_CLASSES
3. `backend/model/train.py` - CLASS_NAMES, TrainingConfig
4. `backend/model/assbert_model.py` - Default num_classes
5. `backend/model/integrated_training.py` - CLASS_NAMES, config
6. `backend/decision_engine.py` - CLASS_NAMES, risk assessment
7. `backend/active_learning.py` - CLASS_NAMES
8. `backend/main.py` - API documentation, model info
9. `backend/api/routes.py` - Expert label submission
10. `backend/utils/helpers.py` - VULNERABILITY_CLASSES
11. `frontend/src/pages/AnalyzeContract.jsx` - VULNERABILITY_CLASSES

### Class Mapping (Consistent Across All Modules):
```python
VULNERABILITY_CLASSES = {
    0: "Reentrancy",
    1: "Integer Overflow",
    2: "Timestamp Dependency",
    3: "Dangerous Delegatecall"
}
```

## 3. Training Script

### New Training Script:
- `scripts/python/train_balanced_model.py` - Simplified training on balanced dataset

### Usage:
```bash
# Step 1: Prepare balanced dataset (if not done)
python scripts/python/prepare_balanced_dataset.py

# Step 2: Train the model
python scripts/python/train_balanced_model.py
```

### Configuration:
- Dataset: `dataset/balanced_SC_dataset.csv`
- Model output: `models/assbert_vulnerability.pt`
- Epochs: 5
- Batch size: 8
- Learning rate: 2e-5

## 4. Frontend-Backend Integration

### API Endpoint:
- `POST /api/analyze` - Analyze smart contract

### Request Format:
```json
{
    "contract_code": "<solidity code>",
    "semi_supervised": true,
    "active_learning": false
}
```

### Response Format:
```json
{
    "prediction": 0,
    "label": "Reentrancy",
    "confidence": 0.923,
    "probabilities": {
        "Reentrancy": 0.923,
        "Integer Overflow": 0.032,
        "Timestamp Dependency": 0.025,
        "Dangerous Delegatecall": 0.020
    },
    "decision_outcome": "auto_accept",
    "risk_level": "critical",
    "technology_used": "Semi-Supervised Learning"
}
```

### Preprocessing Consistency:
- The same preprocessing is applied in both training and inference
- Preprocessing: Whitespace normalization, line joining
- Tokenization: CodeBERT tokenizer with max_length=512

## 5. Validation

### Validation Script:
- `scripts/python/validate_system.py` - Tests consistency between modules

### Run Validation:
```bash
python scripts/python/validate_system.py
```

### Expected Output:
- Direct predictions match API predictions
- All class mappings are consistent

## 6. Quick Start

### Step 1: Prepare Dataset
```bash
python scripts/python/prepare_balanced_dataset.py
```

### Step 2: Train Model
```bash
python scripts/python/train_balanced_model.py
```

### Step 3: Start Backend
```bash
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8001
```

### Step 4: Start Frontend
```bash
cd frontend
npm install
npm start
```

### Step 5: Test
- Navigate to http://localhost:3000
- Paste a Solidity smart contract
- Click "Analyze Contract"

## 7. Test Contracts

### Reentrancy (Class 0):
```solidity
pragma solidity ^0.4.24;
contract VulnerableBank {
    mapping(address => uint256) public balances;
    function withdraw() public {
        uint256 amount = balances[msg.sender];
        msg.sender.call.value(amount)("");
        balances[msg.sender] = 0;
    }
}
```

### Integer Overflow (Class 1):
```solidity
pragma solidity ^0.4.24;
contract VulnerableToken {
    mapping(address => uint256) public balances;
    function transfer(address to, uint256 amount) public {
        balances[msg.sender] -= amount;
        balances[to] += amount;
    }
}
```

### Timestamp Dependency (Class 2):
```solidity
pragma solidity ^0.4.24;
contract VulnerableLottery {
    function play() public payable {
        if (block.timestamp % 2 == 0) {
            msg.sender.transfer(prize);
        }
    }
}
```

### Dangerous Delegatecall (Class 3):
```solidity
pragma solidity ^0.4.24;
contract VulnerableWallet {
    function executeLibrary(address library, bytes data) public {
        library.delegatecall(data);
    }
}
```

## 8. Notes

### Current State:
- Dataset is balanced and ready (10,000 samples)
- All configurations are updated to 4-class system
- Model needs retraining on the new balanced dataset

### To Do:
1. Train the model: `python scripts/python/train_balanced_model.py`
2. The model will be saved to `models/assbert_vulnerability.pt`
3. Restart the backend to load the new model

### Important:
- The untrained model shows ~25% probability for each class (random)
- After training, expect 90%+ confidence for correct predictions
- Training takes approximately 30-60 minutes on CPU, 5-10 minutes on GPU
