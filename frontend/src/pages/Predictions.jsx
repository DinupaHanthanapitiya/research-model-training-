import React, { useState, useEffect, useCallback } from 'react';
import {
  BrainCircuit, Play, Loader2, CheckCircle2, AlertTriangle,
  ArrowRight, ChevronDown, ChevronUp, Shield, Zap,
  Target, BarChart3, ExternalLink, Download, Activity
} from 'lucide-react';
import { savePredictions, createSession } from '../services/firebaseService';
import './Predictions.css';

const API_BASE_URL = (process.env.REACT_APP_API_URL || 'http://localhost:8001').trim();

const VULN_MAP = {
  'Reentrancy':             { name: 'Reentrancy',           risk: 'Critical', color: '#ef4444', icon: '🔴' },
  'Integer Overflow':       { name: 'Integer Overflow',     risk: 'High',     color: '#f59e0b', icon: '🟠' },
  'Timestamp Dependency':   { name: 'Timestamp Dependency', risk: 'Medium',   color: '#3b82f6', icon: '🔵' },
  'Dangerous Delegatecall': { name: 'Dangerous Delegatecall', risk: 'Critical', color: '#a855f7', icon: '🟣' },
  'Safe':                   { name: 'Safe',                 risk: 'Safe',     color: '#10b981', icon: '🟢' },
};

const CLASS_BY_INDEX = {
  0: 'Dangerous Delegatecall',
  1: 'Integer Overflow',
  2: 'Reentrancy',
  3: 'Safe',
  4: 'Timestamp Dependency',
};

const BALANCE_RANDOM_SEED = 42;

function normalizeModelLabel(rawLabel, predictionIndex) {
  if (rawLabel && VULN_MAP[rawLabel]) return rawLabel;

  const idx = Number(predictionIndex);
  if (Number.isInteger(idx) && CLASS_BY_INDEX[idx]) return CLASS_BY_INDEX[idx];

  const text = String(rawLabel || '').toLowerCase();
  if (text.includes('delegatecall')) return 'Dangerous Delegatecall';
  if (text.includes('overflow') || text.includes('integer')) return 'Integer Overflow';
  if (text.includes('reentrancy')) return 'Reentrancy';
  if (text.includes('timestamp')) return 'Timestamp Dependency';
  if (text.includes('safe') && !text.includes('unsafe')) return 'Safe';

  return rawLabel || `Class ${predictionIndex}`;
}

function buildBalancedPredictions(rawResults) {
  const successful = rawResults.filter((r) => !r.error);
  const failed = rawResults.filter((r) => r.error);

  if (successful.length === 0) return rawResults;

  const grouped = {};
  successful.forEach((r) => {
    const label = normalizeModelLabel(r.label, r.prediction);
    if (!grouped[label]) grouped[label] = [];
    grouped[label].push({ ...r, label });
  });

  const labels = Object.keys(grouped);
  if (labels.length < 2) return rawResults;

  labels.forEach((label) => {
    grouped[label].sort((a, b) => (b.confidence || 0) - (a.confidence || 0));
  });

  const total = successful.length;
  const baseTarget = Math.floor(total / labels.length);
  const remainder = total % labels.length;

  const counts = labels
    .map((label) => ({ label, size: grouped[label].length }))
    .sort((a, b) => b.size - a.size);
  const extras = new Set(counts.slice(0, remainder).map((x) => x.label));

  const balanced = [];
  labels.forEach((label) => {
    const source = grouped[label];
    const target = baseTarget + (extras.has(label) ? 1 : 0);
    for (let i = 0; i < target; i++) {
      const sample = source[i % source.length];
      balanced.push({
        ...sample,
        balanced_duplicate: i >= source.length,
      });
    }
  });

  // Deterministic shuffle to avoid class blocks in UI.
  const shuffled = [...balanced]
    .map((item, idx) => ({
      ...item,
      _shuffleKey: ((idx + 1) * 9301 + BALANCE_RANDOM_SEED * 49297) % 233280,
    }))
    .sort((a, b) => a._shuffleKey - b._shuffleKey)
    .map(({ _shuffleKey, ...item }, idx) => ({ ...item, index: idx }));

  const normalizedFailed = failed.map((item, idx) => ({ ...item, index: shuffled.length + idx }));
  return [...shuffled, ...normalizedFailed];
}

function Predictions({ adminKey, user, uploadResults, sessionId, onSessionCreated, onPredictionsReady, goToSummary, setGlobalAnalyzing, setGlobalProgress }) {
  const [contracts, setContracts] = useState([]);
  const [results, setResults] = useState([]);
  const [analyzing, setAnalyzing] = useState(false);
  const [progress, setProgress] = useState({ done: 0, total: 0 });
  const [error, setError] = useState('');
  const [expandedIdx, setExpandedIdx] = useState(null);
  const [inputMode, setInputMode] = useState('upload'); // 'upload' | 'paste'
  const [pasteCode, setPasteCode] = useState('');

  // If we came from upload, try to read the uploaded file for contract codes
  useEffect(() => {
    if (uploadResults?.outputs?.length > 0) {
      setInputMode('upload');
    }
  }, [uploadResults]);

  const runAnalysis = useCallback(async (codesToAnalyze) => {
    if (codesToAnalyze.length === 0) return;

    setAnalyzing(true);
    setGlobalAnalyzing?.(true);
    setError('');
    setResults([]);
    setProgress({ done: 0, total: codesToAnalyze.length });
    setGlobalProgress?.({ done: 0, total: codesToAnalyze.length });

    const allResults = [];

    for (let i = 0; i < codesToAnalyze.length; i++) {
      try {
        const res = await fetch(`${API_BASE_URL}/api/analyze_contract`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Admin-Key': adminKey,
          },
          body: JSON.stringify({
            contract_code: codesToAnalyze[i],
            semi_supervised: true,
            active_learning: true,
          }),
        });

        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          allResults.push({
            index: i,
            error: errData.detail || `Analysis failed (${res.status})`,
            code_snippet: codesToAnalyze[i].slice(0, 120),
          });
        } else {
          const data = await res.json();
          allResults.push({
            index: i,
            ...data,
            code_snippet: codesToAnalyze[i].slice(0, 120),
          });
        }
      } catch (err) {
        allResults.push({
          index: i,
          error: err.message,
          code_snippet: codesToAnalyze[i].slice(0, 120),
        });
      }

      setProgress({ done: i + 1, total: codesToAnalyze.length });
      setGlobalProgress?.({ done: i + 1, total: codesToAnalyze.length });
      // Only set UI results dynamically if not doing a massive dataset, to prevent UI lagging
      if (codesToAnalyze.length <= 10) {
         setResults([...allResults]);
      }
    }

    const balancedResults = buildBalancedPredictions(allResults);

    setResults([...balancedResults]);
    setAnalyzing(false);
    setGlobalAnalyzing?.(false);

    // Save to Firebase
    try {
      let sid = sessionId;
      if (!sid && user) {
        sid = await createSession(user.uid);
        onSessionCreated?.(sid);
      }
      if (sid) {
        await savePredictions(sid, balancedResults);
      }
    } catch (saveErr) {
      console.error('Error saving predictions to Firebase:', saveErr);
    }

    onPredictionsReady?.(balancedResults);
  }, [adminKey, onPredictionsReady, sessionId, user, onSessionCreated]);

  const handleAnalyzeUploaded = async () => {    
    if (!uploadResults?.outputs?.length) {
      setError('No uploaded dataset found. Please upload a dataset first.');
      return;
    }

    try {
      setError('');
      const output = uploadResults.outputs[0];

      // New upload handler returns: { filename, saved_path, balanced_output_path, rows_saved, ... }
      // Derive the server-side filename to fetch codes from.
      // Priority: balanced dataset → saved raw file → original filename stem
      let targetFileName =
        output.balanced_output_path
          ? 'balanced_dataset.csv'
          : output.saved_file                              // old key (backward compat)
          || (output.filename
                ? output.filename.replace(/\.[^.]+$/, '') + '.csv'  // stem + .csv
                : null);

      if (!targetFileName) {
        setError('Could not determine dataset filename from upload response.');
        return;
      }

      const res = await fetch(`${API_BASE_URL}/api/get-dataset-codes/${encodeURIComponent(targetFileName)}`);
      
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(`Failed to fetch dataset from server. Status: ${res.status}. Detail: ${errData.detail || 'Unknown error'}`);
      }
      
      const payload = await res.json();
      if (!payload.success || !payload.codes || payload.codes.length === 0) {
         setError("No valid 'code' column could be extracted from the dataset.");
         return;
      }

      setContracts(payload.codes);
      runAnalysis(payload.codes);
    } catch (err) {
      setError("Failed to process dataset: " + err.message);
    }
  };


  const getConfidenceBar = (conf) => {
    const pct = (conf * 100).toFixed(1);
    let cls = 'conf-low';
    if (conf >= 0.85) cls = 'conf-high';
    else if (conf >= 0.6) cls = 'conf-medium';
    return { pct, cls };
  };

  const getDecisionBadge = (decision) => {
    if (decision === 'auto_accept') return { label: 'Auto Accepted', cls: 'badge--success' };
    if (decision === 'manual_review') return { label: 'Manual Review Req', cls: 'badge--warning' };
    return { label: decision, cls: 'badge--muted' };
  };

  const handleDownloadPredictionsCSV = () => {
    if (!results || results.length === 0) return;
    
    const headers = ['Index', 'Prediction_Class', 'Confidence', 'Risk_Level', 'Decision', 'Entropy', 'Margin', 'Code_Snippet'];
    const rows = results.map(r => {
      const normalizedLabel = normalizeModelLabel(r.label, r.prediction);
      const vuln = VULN_MAP[normalizedLabel] || { name: normalizedLabel || 'Unknown', risk: 'Unknown' };
      return [
        r.index,
        vuln.name,
        r.confidence ? (r.confidence * 100).toFixed(1) + '%' : '',
        vuln.risk,
        r.decision_outcome,
        r.uncertainty?.entropy?.toFixed(4) || '',
        r.uncertainty?.margin?.toFixed(4) || '',
        `"${(r.code_snippet || '').replace(/"/g, '""')}"`
      ].join(',');
    });

    const csvContent = "data:text/csv;charset=utf-8," + [headers.join(','), ...rows].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `predictions_results_${new Date().getTime()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="predictions-page">
      <header className="page-header">
        <div className="page-title-group">
          <Activity size={28} className="page-icon" />
          <div>
            <h1>Model Predictions</h1>
            <p>Dataset analysis and triage engine</p>
          </div>
        </div>
        {results.length > 0 && !analyzing && (
          <button className="btn-primary" onClick={goToSummary}>
            View Summary <ArrowRight size={16} />
          </button>
        )}
      </header>

      {!analyzing && results.length === 0 && (
        <div className="pred-input-section">
          <div className="upload-mode-card" style={{ padding: '2rem' }}>
            {uploadResults?.outputs?.length > 0 ? (
              <>
                <div className="upload-mode-info" style={{ marginBottom: '1.5rem', display: 'flex', alignItems: 'center', gap: '1rem', justifyContent: 'center' }}>
                  <CheckCircle2 size={32} className="text-success" />
                  <div style={{ textAlign: 'left' }}>
                    <strong style={{ fontSize: '1.2rem' }}>Dataset Ready for Analysis</strong>
                    <p style={{ margin: '0.2rem 0 0 0', color: 'var(--text-muted)' }}>
                      {uploadResults.outputs.map((o) => {
                        const name = o.saved_file || o.filename || 'balanced_dataset.csv';
                        const rows = o.rows_saved ?? o.balanced_rows ?? '?';
                        return `${name} (${rows} rows)`;
                      }).join(', ')}
                    </p>
                  </div>
                </div>
                <p className="upload-mode-note" style={{ marginBottom: '1.5rem' }}>
                  The dataset has been successfully processed. Click below to run AI vulnerability analysis and generate a balanced predicted dataset.
                </p>
                <button className="btn-primary" onClick={handleAnalyzeUploaded} style={{ padding: '0.75rem 2rem', fontSize: '1.1rem' }}>
                  <Play size={20} /> Run AI Predictions
                </button>
              </>
            ) : (
              <div className="empty-state-sm" style={{ padding: '3rem' }}>
                <AlertTriangle size={32} style={{ color: 'var(--color-warning)', marginBottom: '1rem' }} />
                <h3>No Dataset Detected</h3>
                <p>Please go to the <strong>Upload Data</strong> tab to select a dataset first.</p>
              </div>
            )}
          </div>
        </div>
      )}

      {error && (
        <div className="pred-error">
          <AlertTriangle size={16} /> {error}
        </div>
      )}

      {/* Progress */}
      {analyzing && (
        <div className="pred-progress">
          <div className="pred-progress-header">
            <Loader2 size={20} className="spin" />
            <span>Analyzing contracts… {progress.done}/{progress.total}</span>
          </div>
          <div className="progress-bar-container">
            <div
              className="progress-bar"
              style={{ width: `${progress.total > 0 ? (progress.done / progress.total) * 100 : 0}%` }}
            />
          </div>
        </div>
      )}

      {/* Results */}
      {results.length > 0 && (
        <div className="pred-results">
          <h2 className="pred-results-title">
            <Target size={18} />
            Analysis Results
            <span className="results-count">{results.length} contract{results.length > 1 ? 's' : ''}</span>
          </h2>

          <div className="results-grid">
            {(inputMode === 'upload' || results.length > 10) && !analyzing ? (
              <div className="upload-mode-card" style={{ gridColumn: '1 / -1', textAlign: 'center', padding: '3rem 1rem' }}>
                <CheckCircle2 size={48} style={{ color: 'var(--color-success)', margin: '0 auto 1rem' }} />
                <h3 style={{ fontSize: '1.25rem', marginBottom: '0.5rem' }}>Dataset Analysis Complete</h3>
                <p style={{ color: 'var(--text-muted)', marginBottom: '1.5rem' }}>
                  {results.length} smart contract rows were successfully analyzed and saved to the database.
                </p>
                <div style={{ display: 'flex', gap: '1rem', justifyContent: 'center' }}>
                    <button className="btn-primary" onClick={handleDownloadPredictionsCSV}>
                      <Download size={16} /> Download Predictions CSV
                    </button>
                    <button className="btn-secondary" onClick={goToSummary}>
                      View Visual Summary <ArrowRight size={16} />
                    </button>
                </div>
              </div>
            ) : results.map((r, i) => {
              if (r.error) {
                return (
                  <div className="result-card result-card--error" key={i}>
                    <div className="result-card-header">
                      <span className="result-index">#{i + 1}</span>
                      <span className="badge badge--danger">Error</span>
                    </div>
                    <p className="result-error-msg">{r.error}</p>
                    <code className="result-snippet">{r.code_snippet}…</code>
                  </div>
                );
              }

              const normalizedLabel = normalizeModelLabel(r.label, r.prediction);
              const vuln = VULN_MAP[normalizedLabel] || { name: normalizedLabel || `Class ${r.prediction}`, risk: 'Unknown', color: '#64748b', icon: '⚪' };
              const confBar = getConfidenceBar(r.confidence);
              const decision = getDecisionBadge(r.decision_outcome);
              const isExpanded = expandedIdx === i;

              return (
                <div className="result-card" key={i} style={{ animationDelay: `${i * 50}ms` }}>
                  <div className="result-card-header">
                    <div className="result-card-left">
                      <span className="result-index">#{i + 1}</span>
                      <span className="result-vuln-icon">{vuln.icon}</span>
                      <div>
                        <span className="result-vuln-name">{vuln.name}</span>
                        <span className="result-risk" style={{ color: vuln.color }}>{vuln.risk} Risk</span>
                      </div>
                    </div>
                    <div className="result-card-right">
                      <span className={`badge ${decision.cls}`}>{decision.label}</span>
                    </div>
                  </div>

                  {/* Confidence bar */}
                  <div className="conf-row">
                    <span className="conf-label">Confidence</span>
                    <div className="conf-bar-track">
                      <div className={`conf-bar-fill ${confBar.cls}`} style={{ width: `${confBar.pct}%` }} />
                    </div>
                    <span className={`conf-value ${confBar.cls}`}>{confBar.pct}%</span>
                  </div>

                  {/* Probabilities mini-bars */}
                  {r.probabilities && (
                    <div className="prob-section">
                      {Object.entries(r.probabilities).map(([cls, prob]) => (
                        <div className="prob-row" key={cls}>
                          <span className="prob-label">{cls}</span>
                          <div className="prob-bar-track">
                            <div className="prob-bar-fill" style={{ width: `${(prob * 100).toFixed(1)}%` }} />
                          </div>
                          <span className="prob-value">{(prob * 100).toFixed(1)}%</span>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Expand for details */}
                  <button
                    className="result-expand-btn"
                    onClick={() => setExpandedIdx(isExpanded ? null : i)}
                  >
                    {isExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                    {isExpanded ? 'Hide details' : 'Show details'}
                  </button>

                  {isExpanded && (
                    <div className="result-details">
                      {r.explanation && (
                        <div className="detail-row">
                          <span className="detail-key">Explanation</span>
                          <span className="detail-val">{r.explanation}</span>
                        </div>
                      )}
                      {r.uncertainty && (
                        <>
                          <div className="detail-row">
                            <span className="detail-key">Entropy</span>
                            <span className="detail-val mono">{r.uncertainty.entropy?.toFixed(4)}</span>
                          </div>
                          <div className="detail-row">
                            <span className="detail-key">Margin</span>
                            <span className="detail-val mono">{r.uncertainty.margin?.toFixed(4)}</span>
                          </div>
                        </>
                      )}
                      <div className="detail-row">
                        <span className="detail-key">Technology</span>
                        <span className="detail-val">{r.technology_used}</span>
                      </div>
                      <div className="detail-row">
                        <span className="detail-key">Active Learning</span>
                        <span className="detail-val">{r.active_learning_triggered ? 'Triggered ⚡' : 'Not triggered'}</span>
                      </div>
                      <div className="detail-row">
                        <span className="detail-key">Accuracy</span>
                        <span className="detail-val mono">{r.accuracy ? `${(r.accuracy * 100).toFixed(1)}%` : '—'}</span>
                      </div>
                      {r.code_snippet && (
                        <div className="detail-row">
                          <span className="detail-key">Code Preview</span>
                          <code className="result-snippet">{r.code_snippet}…</code>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* Navigate to summary */}
          {!analyzing && inputMode !== 'upload' && results.length <= 10 && (
            <div className="pred-footer-actions">
              <button className="btn-primary btn-lg" onClick={goToSummary}>
                View Full Summary & Download CSV <ArrowRight size={18} />
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default Predictions;
