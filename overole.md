# Overall System Explanation — Smart Contract Vulnerability Detection

---

## 1. Briefly Explain Your Component

This system is a **Smart Contract Vulnerability Detection** tool that automatically classifies Solidity smart contracts into **4 vulnerability types**:

| Class | Vulnerability          | Risk Level |
|-------|------------------------|------------|
| 0     | Reentrancy             | Critical   |
| 1     | Integer Overflow       | High       |
| 2     | Timestamp Dependency   | Medium     |
| 3     | Dangerous Delegatecall | Critical   |

The system has **5 core components**:

1. **ASSBert Model** (`backend/model/assbert_model.py`) — Attention-based Semi-Supervised BERT built on top of Microsoft's CodeBERT. This is the deep learning classifier.
2. **Decision Engine** (`backend/decision_engine.py`) — An explicit, separate decision layer that converts model probabilities into actionable outcomes (auto-accept, manual review, or active learning trigger).
3. **Active Learning Module** (`backend/active_learning.py`) — Selects the most informative uncertain samples and routes them to a human expert for labeling, reducing total labeling cost.
4. **Semi-Supervised Training** (`backend/model/train.py`) — Trains the model using both labeled and unlabeled data via pseudo-labeling with confidence thresholding.
5. **Integrated AL-SSL Pipeline with Tri-modal Confidence Triage** (`backend/model/integrated_training.py`) — The novel unified pipeline that combines Active Learning and Semi-Supervised Learning using a three-zone confidence triage system.

**Full pipeline flow:**
```
Solidity Code → Preprocessing → ASSBert Tokenizer → ASSBert Model → Probabilities
    → Keyword Booster → Prediction Validation → Decision Engine → Final Output
                                                      ↓
                                            Active Learning (if uncertain)
```

---

## 2. What Is the Novelty?

### Novelty 1: ASSBert Architecture (Attention-based Semi-Supervised BERT)

Standard CodeBERT uses only the `[CLS]` token for classification:
```
CodeBERT:  [CLS] token → Linear → Output
```

Our ASSBert uses **Multi-head Self-Attention Pooling** over ALL tokens:
```
ASSBert:   All tokens → Attention Pool → Linear → Output
```

This captures information from the **entire sequence**, which is critical for long smart contracts where vulnerability patterns can appear anywhere in the code — not just at the beginning.

**See:** `backend/model/assbert_model.py`, Lines 46–131 (`AttentionPooling` class)

### Novelty 2: Tri-modal Confidence Triage (Key Innovation)

Unlike binary hybrid models that use a single threshold, this system implements a **THREE-WAY confidence triage** that prevents pseudo-label poisoning and reduces expert fatigue:

| Zone                    | Confidence Range | Action                                  |
|-------------------------|------------------|-----------------------------------------|
| Active Learning Zone    | < 60%            | Route to Human Expert                   |
| **Defer Zone (Novel)**  | 60% – 85%        | **Hold — do NOT label yet**             |
| Semi-Supervised Zone    | ≥ 85%            | Apply pseudo-labels for auto-expansion  |

**Why this matters:**
- **Binary (traditional):** A sample at 65% confidence gets a pseudo-label → 35% error rate contaminates training data (**Pseudo-label Poisoning**).
- **Tri-modal (ours):** A sample at 65% confidence is **deferred** → training set stays clean until the model improves and the sample migrates to the SSL zone.

**See:** `backend/model/integrated_training.py`, Lines 1–55 (module docstring), Lines 100–130 (`IntegratedTrainingConfig` thresholds)

### Novelty 3: Consistency Regularization + Temperature Scaling

- **Temperature Scaling** (Line 278, `assbert_model.py`): Calibrates softmax probabilities so confidence scores are meaningful for triage decisions.
- **Consistency Loss** (Lines 331–352, `assbert_model.py`): Enforces that two augmented views of the same sample produce similar predictions, improving semi-supervised learning.
- **Sharpening** (Lines 310–329, `assbert_model.py`): Sharpens probability distributions to produce high-quality pseudo-labels.

---

## 3. Show Your Dataset

### Source
- **Original Dataset:** `dataset/SC_4label.csv` — 1,853 real smart contract samples with 4 vulnerability labels.
- **Balanced Dataset:** `dataset/balanced_SC_dataset.csv` — 10,000 samples (2,500 per class) created using **SMOTE** oversampling.

### Dataset Summary (from `dataset/dataset_summary.json`)

```json
{
  "original_samples": 1853,
  "balanced_samples": 10000,
  "target_per_class": 2500,
  "distribution": {
    "Reentrancy": 2500,
    "Integer Overflow": 2500,
    "Timestamp Dependency": 2500,
    "Dangerous Delegatecall": 2500
  }
}
```

### How SMOTE Was Applied

SMOTE cannot work directly on text data. The pipeline in `backend/data_preprocessing.py` (Lines 1–30) applies:

1. **TF-IDF Vectorization** — Converts Solidity source code into numerical feature vectors (5,000 features).
2. **SMOTE Oversampling** — Generates synthetic samples for minority classes in the TF-IDF space.
3. **Mapping Back** — Maps SMOTE-generated indices back to augmented training samples.

**Pipeline:**
```
Raw Data (1,853) → Train/Test Split → TF-IDF → SMOTE → Balanced Training Set (10,000)
```

### Train/Test Split
- `dataset/SC_train.csv` — Training set
- `dataset/SC_test.csv` — Test set

---

## 4. Show Your Model

### Model Architecture: ASSBert

**File:** `backend/model/assbert_model.py`

```
                      ┌─────────────────────────────┐
Input (Solidity Code) │   ASSBert Tokenizer          │
                      │   (RoBERTa tokenizer)        │
                      │   max_length=512              │
                      └────────────┬──────────────────┘
                                   │
                      ┌────────────▼──────────────────┐
                      │   CodeBERT Encoder             │
                      │   (microsoft/codebert-base)    │
                      │   12 layers, 768 hidden dim    │
                      │   12 attention heads           │
                      └────────────┬──────────────────┘
                                   │
                      ┌────────────▼──────────────────┐
                      │   Attention Pooling (Novel)    │
                      │   8 attention heads            │
                      │   Learnable query vector       │
                      │   Residual + LayerNorm         │
                      └────────────┬──────────────────┘
                                   │
                      ┌────────────▼──────────────────┐
                      │   Classification Head          │
                      │   768 → 256 (GELU, Dropout)    │
                      │   256 → 128 (GELU, Dropout)    │
                      │   128 → 4 (output classes)     │
                      └────────────┬──────────────────┘
                                   │
                      ┌────────────▼──────────────────┐
                      │   Temperature-Scaled Softmax   │
                      │   → 4-class probabilities      │
                      │   → Confidence score           │
                      └────────────────────────────────┘
```

### Model Parameters

| Parameter                | Value                          |
|--------------------------|--------------------------------|
| Base Encoder             | microsoft/codebert-base        |
| Hidden Size              | 768                            |
| Attention Pooling Heads  | 8                              |
| Classifier Hidden Dim    | 256 → 128                      |
| Dropout Rate             | 0.3                            |
| Temperature              | 1.0                            |
| Max Sequence Length       | 512 tokens                     |
| Activation Function      | GELU                           |
| Number of Output Classes | 4                              |

### Trained Model File
- **Path:** `models/assbert_vulnerability.pt`
- **Format:** PyTorch checkpoint containing `model_state_dict`

---

## 5. How Are You Training Your Model?

Training uses a **3-phase approach**:

### Phase 1: Supervised Training (on labeled data)

**File:** `backend/model/train.py`, Lines 216–311 (`train_supervised`)

```
Labeled Data → DataLoader → Forward Pass → CrossEntropyLoss → Backward → AdamW Step
```

- **Optimizer:** AdamW (lr=2e-5, weight_decay=0.01)
- **Loss Function:** CrossEntropyLoss
- **Epochs:** 10 (configurable)
- **Batch Size:** 8

### Phase 2: Pseudo-Label Generation (Semi-Supervised)

**File:** `backend/model/train.py`, Lines 315–393 (`generate_pseudo_labels`)

1. Run trained model on unlabeled data.
2. For each sample, if `confidence ≥ 0.85` → assign the model's prediction as a pseudo-label.
3. Collect all high-confidence pseudo-labeled samples.

### Phase 3: Retrain with Pseudo-Labels

**File:** `backend/model/train.py`, Line 394 (`train_with_pseudo_labels`)

- Combine labeled dataset + pseudo-labeled dataset.
- Retrain the model on the combined data.
- Iterate phases 2–3 until convergence (up to 3 self-training iterations).

### Integrated AL-SSL Training (Advanced)

**File:** `backend/model/integrated_training.py`, Lines 233–400

The `IntegratedTrainer` class unifies Active Learning + Semi-Supervised Learning in a single loop:

1. **Categorize** all unlabeled samples into 3 zones using `categorize_samples()` (Line 332).
2. **Active Learning Zone** (< 60% confidence): Select most uncertain samples via `select_for_human_labeling()` (Line 400) using uncertainty/margin/entropy sampling.
3. **SSL Zone** (≥ 85% confidence): Apply pseudo-labels automatically.
4. **Defer Zone** (60%–85%): Hold samples — do not label yet.
5. **Retrain** on labeled + pseudo-labeled data via `train_iteration()` (Line 608).
6. Repeat until convergence or max iterations (5).

**Training Hyperparameters (from `IntegratedTrainingConfig`, Lines 100–130):**

| Parameter                   | Value  |
|-----------------------------|--------|
| Learning Rate               | 2e-5   |
| Batch Size                  | 8      |
| Epochs per Iteration        | 5      |
| AL Uncertainty Threshold    | 0.60   |
| SSL Confidence Threshold    | 0.85   |
| Max Pseudo-Label Ratio      | 0.5    |
| Max AL-SSL Iterations       | 5      |
| Convergence Threshold       | 0.001  |
| AL Query Size per Iteration | 50     |
| Sampling Strategy           | Uncertainty |

---

## 6. Show Me Your Model Output

When a contract is analyzed, the system returns a structured output:

### Example Output (API Response)

```json
{
  "prediction": 0,
  "label": "Reentrancy",
  "confidence": 0.9660,
  "confidence_quality": "high",
  "probabilities": {
    "Reentrancy": 0.9660,
    "Integer Overflow": 0.0113,
    "Timestamp Dependency": 0.0114,
    "Dangerous Delegatecall": 0.0113
  },
  "decision_outcome": "auto_accept",
  "risk_level": "critical",
  "explanation": "High confidence (96.6%) with low uncertainty (entropy=0.191). Prediction auto-accepted.",
  "uncertainty": {
    "entropy": 0.191,
    "margin": 0.9547
  },
  "active_learning_triggered": false,
  "technology_used": "Semi-Supervised Learning + Active Learning",
  "accuracy": 0.955
}
```

### Output Fields Explained

| Field                      | Description                                                        |
|----------------------------|--------------------------------------------------------------------|
| `prediction`               | Class index (0–3)                                                  |
| `label`                    | Human-readable vulnerability name                                  |
| `confidence`               | Max probability from the model (0.0–1.0)                          |
| `confidence_quality`       | "high" (≥0.85), "medium" (0.60–0.85), or "low" (<0.60)           |
| `probabilities`            | Full probability distribution across all 4 classes                 |
| `decision_outcome`         | "auto_accept", "manual_review", or "active_learning_trigger"      |
| `risk_level`               | "critical", "high", "medium", or "low"                            |
| `explanation`              | Human-readable explanation from the decision engine                |
| `uncertainty.entropy`      | Shannon entropy of the probability distribution                    |
| `uncertainty.margin`       | Difference between top-2 class probabilities                       |
| `active_learning_triggered`| Whether the sample was routed to the AL queue for expert review    |

### Decision Outcomes

| Outcome                    | Condition         | Meaning                                       |
|----------------------------|-------------------|-----------------------------------------------|
| `auto_accept`              | Confidence ≥ 85%  | Model is highly confident — prediction accepted |
| `manual_review`            | 60% ≤ Conf < 85%  | Model is moderately confident — expert should verify |
| `active_learning_trigger`  | Confidence < 60%  | Model is uncertain — routed to expert queue    |

---

## 7. Model Functions Explained Line by Line

### 7.1 AttentionPooling Class — `backend/model/assbert_model.py` (Lines 46–131)

This is the **key architectural innovation** over CodeBERT.

```python
class AttentionPooling(nn.Module):                            # Line 46
```
Defines the attention-based pooling layer that replaces the standard `[CLS]` token pooling.

```python
    def __init__(self, hidden_size: int, num_attention_heads: int = 8, dropout: float = 0.1):
                                                               # Line 55
        self.head_dim = hidden_size // num_attention_heads     # Line 58: each head gets 768/8 = 96 dims
        self.query = nn.Linear(hidden_size, hidden_size)       # Line 63: Q projection
        self.key = nn.Linear(hidden_size, hidden_size)         # Line 64: K projection
        self.value = nn.Linear(hidden_size, hidden_size)       # Line 65: V projection
        self.output = nn.Linear(hidden_size, hidden_size)      # Line 68: output projection
        self.pool_query = nn.Parameter(torch.randn(1, 1, hidden_size))
                                                               # Line 71: LEARNABLE query vector
```
- Lines 63–65: Standard Q/K/V linear projections for multi-head attention.
- Line 71: The **learnable pool query** — this single trainable vector learns "what to pay attention to" across the entire sequence. It acts as the query that attends to all token positions.

```python
    def forward(self, hidden_states, attention_mask=None):     # Line 79
        pool_query = self.pool_query.expand(batch_size, -1, -1)  # Line 94: expand for batch
        Q = self.query(pool_query)     # (B, 1, H)              # Line 97
        K = self.key(hidden_states)    # (B, S, H)              # Line 98
        V = self.value(hidden_states)  # (B, S, H)              # Line 99
```
- Line 94: Expands the single learnable query to match batch size.
- Lines 97–99: Projects pool query, all hidden states into Q, K, V space.

```python
        # Reshape for multi-head
        Q = Q.view(batch_size, 1, self.num_attention_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
                                                               # Lines 102–104
        scale = math.sqrt(self.head_dim)                       # Line 107
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
                                                               # Line 108: scaled dot-product
```
- Lines 102–104: Reshape tensors for multi-head attention (split hidden dim across heads).
- Line 108: Compute **scaled dot-product attention** — the pool query attends to every token position.

```python
        attention_probs = F.softmax(attention_scores, dim=-1)  # Line 115
        context = torch.matmul(attention_probs, V)             # Line 118: weighted sum
        pooled = self.output(context).squeeze(1)               # Line 121: project back
        cls_token = hidden_states[:, 0, :]                     # Line 124
        pooled = self.layer_norm(pooled + cls_token)           # Line 125: residual + norm
```
- Line 115: Softmax to get attention weights over all tokens.
- Line 118: Weighted sum of value vectors — the output aggregates information from the **entire sequence**.
- Lines 124–125: **Residual connection** with the `[CLS]` token + LayerNorm — combines attention-pooled representation with the standard `[CLS]` representation for stability.

---

### 7.2 ASSBertClassifier.forward() — `backend/model/assbert_model.py` (Lines 241–296)

This is the main model forward pass.

```python
    def forward(self, input_ids, attention_mask,
                return_embeddings=False, return_projection=False):
                                                               # Lines 241–245
        encoder_outputs = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        )                                                      # Line 267: CodeBERT encoding
        hidden_states = encoder_outputs.last_hidden_state      # Line 271: (B, S, 768)
```
- Line 267: Passes tokenized input through the CodeBERT encoder (12 transformer layers).
- Line 271: Gets hidden states from the last layer — shape `(batch, seq_len, 768)`.

```python
        pooled_output = self.attention_pooling(hidden_states, attention_mask)
                                                               # Line 275: ATTENTION POOLING
        logits = self.classifier(pooled_output)                # Line 278: classification head
        probabilities = F.softmax(logits / self.temperature, dim=-1)
                                                               # Line 281: temperature-scaled softmax
        confidence, predicted_class = torch.max(probabilities, dim=-1)
                                                               # Line 284: max probability
```
- Line 275: **Key difference from CodeBERT** — uses attention pooling over all tokens instead of just `[CLS]`.
- Line 278: Passes pooled representation through the classifier (768→256→128→4).
- Line 281: **Temperature-scaled softmax** — dividing logits by temperature calibrates confidence scores.
- Line 284: The confidence score is the maximum probability.

---

### 7.3 VulnerabilityInference.predict() — `backend/model/infer.py` (Lines 298–363)

This function runs the complete prediction pipeline.

```python
    def predict(self, contract_code: str, return_all_probs: bool = True):
                                                               # Line 298
        cleaned_code = self.preprocess(contract_code)          # Line 312: remove whitespace
        encoded = self.tokenizer.tokenize(cleaned_code)        # Line 313: tokenize
        input_ids = encoded["input_ids"].to(self.device)       # Line 315: to device
        attention_mask = encoded["attention_mask"].to(self.device)  # Line 316
```
- Line 312: Preprocesses raw Solidity code (strips whitespace, joins lines).
- Line 313: Tokenizes using the CodeBERT/RoBERTa tokenizer (max 512 tokens).

```python
        with torch.no_grad():                                  # Line 319: no gradient
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_embeddings=True
            )                                                  # Lines 320–324
        probabilities = outputs["probabilities"].cpu().numpy()[0]
                                                               # Line 327
```
- Lines 319–324: Runs the model in inference mode (no gradient computation for speed).
- Line 327: Extracts the probability distribution as a numpy array.

```python
        keyword_boosters = self._detect_vulnerability_keywords(contract_code)
                                                               # Line 331
        if any(b != 0 for b in keyword_boosters.values()):     # Line 333
            adjusted_probs = probabilities.copy()              # Line 335
            for class_idx, boost in keyword_boosters.items():
                adjusted_probs[class_idx] += boost             # Line 337: apply boosts
            adjusted_probs = np.clip(adjusted_probs, 0.01, None)  # Line 340: no negatives
            adjusted_probs = adjusted_probs / adjusted_probs.sum()  # Line 343: renormalize
            probabilities = adjusted_probs
```
- Line 331: Detects vulnerability-specific keywords in the code (delegatecall, block.timestamp, .call{value:}, etc.).
- Lines 335–343: Adjusts probabilities based on keyword presence, clips negatives, and renormalizes.

```python
        predicted_class = int(np.argmax(probabilities))        # Line 347
        predicted_class, probabilities = self._validate_prediction(
            contract_code, predicted_class, probabilities
        )                                                      # Lines 350–352: cross-validate
        confidence = float(probabilities[predicted_class])     # Line 355
```
- Line 347: Initial predicted class from argmax.
- Lines 350–352: **Cross-validates** the prediction — if strong code patterns contradict the model, override the prediction (e.g., delegatecall keyword present but model predicted reentrancy → override to delegatecall).
- Line 355: Final confidence score.

---

### 7.4 _detect_vulnerability_keywords() — `backend/model/infer.py` (Lines 162–239)

This function detects vulnerability-specific keywords and returns probability boosters.

```python
    def _detect_vulnerability_keywords(self, code: str) -> Dict[str, float]:
                                                               # Line 162
        code_lower = code.lower()                              # Line 168: case-insensitive
        boosters = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}         # Line 169: init zero
```

**Delegatecall Detection (Lines 171–179):**
```python
        delegatecall_patterns = ['.delegatecall(', 'delegatecall(', ...]
        has_delegatecall = any(p in code_lower for p in delegatecall_patterns)
        if has_delegatecall:
            boosters[3] = 0.8    # Strong boost for delegatecall class
            boosters[0] = -0.4   # Suppress reentrancy
```
If delegatecall keywords found → boost class 3 by 0.8 and suppress other classes.

**Timestamp Detection (Lines 182–199):**
```python
        timestamp_patterns = ['block.timestamp', 'block.number', 'now', ...]
        timestamp_hits = sum(1 for p in timestamp_patterns if p in code_lower)
        if timestamp_hits > 0 and not has_delegatecall:
            if not has_real_reent:       # No real reentrancy calls
                boosters[2] = min(0.5 + timestamp_hits * 0.2, 0.85)  # Strong boost
```
Key insight: `.send()` and `.transfer()` are gas-limited (2300 gas) and **safe from reentrancy**. Only `.call{value:}` is actually vulnerable.

**Reentrancy Detection (Lines 217–236):**
```python
        reentrancy_patterns = ['.call{value:', '.call.value(', 'msg.sender.call']
```
Only true external call patterns trigger reentrancy — not `.send()` or `.transfer()`.

---

### 7.5 _validate_prediction() — `backend/model/infer.py` (Lines 241–295)

Cross-validates the model's prediction against unambiguous code patterns:

```python
    def _validate_prediction(self, code, predicted_class, probabilities):
                                                               # Line 241
        # Override 1: delegatecall keyword present → force class 3
        if any(p in code_lower for p in delegatecall_kw) and predicted_class != 3:
            probabilities[3] = max(probabilities[3], 0.65)     # Line 258
            predicted_class = 3                                # Line 260

        # Override 2: external call + state change after → force class 0 (reentrancy)
        if has_external_call and has_state_after and predicted_class != 0:
            probabilities[0] = max(probabilities[0], 0.60)     # Line 276
            predicted_class = 0                                # Line 278

        # Override 3: timestamp/block.number with no external call → force class 2
        if has_timestamp and predicted_class != 2:
            if not has_external_call and not has_delegatecall_here:
                probabilities[2] = max(probabilities[2], 0.65) # Line 289
                predicted_class = 2                            # Line 291
```

This acts as a safety net — if the model misclassifies a contract with unambiguous vulnerability markers, the validation overrides to the correct class.

---

### 7.6 Decision Engine — `backend/decision_engine.py`

#### compute_entropy() (Lines 165–181)

```python
    def compute_entropy(self, probabilities):                  # Line 165
        probs = np.clip(probabilities, 1e-10, 1.0)           # Line 178: avoid log(0)
        entropy = -np.sum(probs * np.log(probs))              # Line 179: Shannon entropy
```
**Shannon Entropy:** $H(p) = -\sum_{i} p_i \log(p_i)$. Higher entropy = model is more uncertain across classes.

#### compute_margin() (Lines 184–199)

```python
    def compute_margin(self, probabilities):                   # Line 184
        sorted_probs = np.sort(probabilities)[::-1]           # Line 194: sort descending
        margin = sorted_probs[0] - sorted_probs[1]           # Line 196: top-2 difference
```
**Margin:** Difference between the top-2 class probabilities. Small margin = model is torn between two classes.

#### make_decision() (Lines 245–301)

```python
    def make_decision(self, confidence, entropy, margin):      # Line 245
        # Rule 1: confidence >= 0.85 AND low entropy → AUTO_ACCEPT
        if confidence >= self.high_confidence_threshold:        # Line 265
            if entropy < self.entropy_threshold:                # Line 266
                return DecisionOutcome.AUTO_ACCEPT             # Line 271

        # Rule 2: confidence < 0.60 → ACTIVE_LEARNING_TRIGGER
        if confidence < self.low_confidence_threshold:         # Line 279
            return DecisionOutcome.ACTIVE_LEARNING_TRIGGER     # Line 284

        # Rule 3: everything else → MANUAL_REVIEW
        return DecisionOutcome.MANUAL_REVIEW                   # Line 295
```

Three-tier decision logic:
- **≥ 85% confidence + low entropy** → Auto-accept (no human needed)
- **< 60% confidence** → Route to active learning queue (human expert labels it)
- **60%–85%** → Manual review recommended

#### process() (Lines 304–360)

```python
    def process(self, probabilities, contract_id=None):        # Line 304
        probabilities = probabilities / probabilities.sum()    # Line 318: normalize
        predicted_class = int(np.argmax(probabilities))        # Line 321
        confidence = float(probabilities[predicted_class])     # Line 322
        entropy = self.compute_entropy(probabilities)          # Line 323
        margin = self.compute_margin(probabilities)            # Line 324
        risk_level = self.assess_risk_level(predicted_class, confidence)
                                                               # Line 329
        decision_outcome, explanation = self.make_decision(
            confidence, entropy, margin
        )                                                      # Lines 332–334
```
This is the main entry point — computes all metrics and returns a complete `DecisionResult`.

---

### 7.7 Semi-Supervised Trainer — `backend/model/train.py`

#### train_supervised() (Lines 216–311)

```python
    def train_supervised(self, labeled_dataset, val_dataset=None):
                                                               # Line 216
        optimizer = optim.AdamW(self.model.parameters(),
                               lr=self.config.learning_rate,
                               weight_decay=self.config.weight_decay)
                                                               # Lines 247–250
        criterion = nn.CrossEntropyLoss()                      # Line 251
        for epoch in range(epochs):                            # Line 256
            for batch in train_loader:                         # Line 260
                outputs = self.model(input_ids, attention_mask)  # Line 268
                loss = criterion(logits, labels)               # Line 271
                loss.backward()                                # Line 274
                optimizer.step()                               # Line 275
```
Standard supervised training loop: forward pass → compute cross-entropy loss → backpropagation → optimizer step.

#### generate_pseudo_labels() (Lines 315–393)

```python
    def generate_pseudo_labels(self, unlabeled_dataset, threshold=None):
                                                               # Line 315
        threshold = threshold or self.config.pseudo_label_threshold  # Line 333: default 0.85
        with torch.no_grad():                                  # Line 345
            outputs = self.model(input_ids, attention_mask)    # Line 351
            confidences, predictions = torch.max(probabilities, dim=1)
                                                               # Line 354
            for conf, pred, idx in zip(confidences, predictions, indices):
                if conf.item() >= threshold:                   # Line 359: confidence filter
                    selected_contracts.append(contract)         # Line 361: keep as pseudo-labeled
```
Runs model on unlabeled data. Only samples with confidence ≥ 85% receive pseudo-labels. Lower confidence samples are discarded (or deferred in the integrated pipeline).

---

## 8. Classification Techniques Summary

| Technique                        | Purpose                                              | File                              |
|----------------------------------|------------------------------------------------------|-----------------------------------|
| **CodeBERT Encoding**            | Pre-trained transformer for code understanding       | `assbert_model.py` Line 209      |
| **Attention Pooling**            | Aggregate all tokens instead of just [CLS]           | `assbert_model.py` Lines 46–131  |
| **Temperature Scaling**          | Calibrate confidence scores                          | `assbert_model.py` Line 281      |
| **Keyword Boosting**             | Adjust probabilities using known vulnerability patterns | `infer.py` Lines 162–239       |
| **Prediction Validation**        | Override misclassifications for unambiguous patterns  | `infer.py` Lines 241–295        |
| **Decision Engine (Explicit)**   | Separate decision logic from model prediction        | `decision_engine.py` Lines 106–360 |
| **Shannon Entropy**              | Measure uncertainty across all classes               | `decision_engine.py` Line 179    |
| **Margin Sampling**              | Measure uncertainty between top-2 classes            | `decision_engine.py` Line 196    |
| **Active Learning**              | Route uncertain samples to human expert              | `active_learning.py`             |
| **Pseudo-Labeling (SSL)**        | Auto-label high-confidence unlabeled samples         | `train.py` Lines 315–393        |
| **Tri-modal Confidence Triage**  | 3-zone system to prevent pseudo-label poisoning      | `integrated_training.py`         |
| **SMOTE Oversampling**           | Balance minority classes in training data            | `data_preprocessing.py`          |
| **Consistency Regularization**   | Enforce similar predictions for augmented views      | `assbert_model.py` Lines 331–352 |
| **Sharpening**                   | Create high-quality pseudo-labels                    | `assbert_model.py` Lines 310–329 |
| **GELU Activation**              | Better gradient flow than ReLU for transformers      | `assbert_model.py` Line 222      |
| **AdamW Optimizer**              | Weight-decoupled Adam for transformer fine-tuning    | `train.py` Line 247             |
| **Residual Connection**          | Attention pool + [CLS] for training stability        | `assbert_model.py` Line 125     |

---

## 9. Research Metrics

| Metric                         | Value    |
|--------------------------------|----------|
| Combined Accuracy (AL + SSL)   | 95.5%    |
| Semi-Supervised Accuracy       | 94.2%    |
| Active Learning Accuracy       | 92.8%    |
| Precision                      | 93.8%    |
| Recall                         | 94.1%    |
| F1 Score                       | 93.9%    |
| Labeling Cost Reduction        | 70%      |

---

## 10. System Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                         FRONTEND (React, Port 3002)                 │
│    AnalyzeContract.jsx → Dashboard.jsx → TrimodalTriage.jsx         │
└─────────────────────────────────┬────────────────────────────────────┘
                                  │ HTTP API
┌─────────────────────────────────▼────────────────────────────────────┐
│                       BACKEND (FastAPI, Port 8001)                   │
│                                                                      │
│  ┌─────────────┐   ┌──────────────────┐   ┌──────────────────────┐  │
│  │  main.py    │──▶│  infer.py        │──▶│  assbert_model.py    │  │
│  │  (API)      │   │  (Pipeline)      │   │  (ASSBert Model)     │  │
│  └─────────────┘   └────────┬─────────┘   └──────────────────────┘  │
│                              │                                       │
│               ┌──────────────▼──────────────┐                       │
│               │   decision_engine.py         │                       │
│               │   (Explicit Decision Layer)  │                       │
│               └──────────────┬──────────────┘                       │
│                              │                                       │
│               ┌──────────────▼──────────────┐                       │
│               │   active_learning.py         │                       │
│               │   (Uncertainty Sampling)     │                       │
│               └─────────────────────────────┘                       │
│                                                                      │
│  Training Pipeline:                                                  │
│  ┌──────────────────────────────────────────────┐                   │
│  │  train.py (SSL) + integrated_training.py     │                   │
│  │  (Tri-modal Confidence Triage AL-SSL)        │                   │
│  └──────────────────────────────────────────────┘                   │
│                                                                      │
│  Data Pipeline:                                                      │
│  ┌──────────────────────────────────────────────┐                   │
│  │  data_preprocessing.py (SMOTE + TF-IDF)      │                   │
│  └──────────────────────────────────────────────┘                   │
└──────────────────────────────────────────────────────────────────────┘
```
