import React, { useState } from 'react';
import { Send, AlertCircle, Loader, Upload, FileText, CheckCircle, XCircle } from 'lucide-react';
import axios from 'axios';
import './AnalyzeContract.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8001';

function AnalyzeContract() {
  const [code, setCode] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [batchResults, setBatchResults] = useState(null);
  const [error, setError] = useState(null);
  const [semiSupervisedEnabled, setSemiSupervisedEnabled] = useState(true);
  const [activeLearningEnabled, setActiveLearningEnabled] = useState(false);
  const [uploadedFiles, setUploadedFiles] = useState([]);
  const [activeTab, setActiveTab] = useState('paste'); // 'paste' or 'upload'

  const handleSemiSupervisedChange = (checked) => {
    setSemiSupervisedEnabled(checked);
    // Both can be selected together
  };

  const handleActiveLearningChange = (checked) => {
    setActiveLearningEnabled(checked);
    // Both can be selected together
  };

  const handleFileUpload = (event) => {
    const files = Array.from(event.target.files);
    if (files.length > 0) {
      // Filter only .sol files
      const solFiles = files.filter(f => f.name.toLowerCase().endsWith('.sol'));
      
      if (solFiles.length === 0) {
        setError('Invalid file format. Please upload only Solidity (.sol) files.');
        event.target.value = '';
        return;
      }
      
      setError(null);
      setUploadedFiles(solFiles);
      
      // If single file, also load to code textarea
      if (solFiles.length === 1) {
        const reader = new FileReader();
        reader.onload = (e) => {
          setCode(e.target.result);
        };
        reader.readAsText(solFiles[0]);
      }
    }
  };

  const handleAnalyze = async () => {
    if (activeTab === 'paste' && !code.trim()) {
      setError('Please paste or upload contract code');
      return;
    }

    if (activeTab === 'upload' && uploadedFiles.length === 0) {
      setError('Please upload at least one .sol file');
      return;
    }

    // Validate that at least one ML technology is selected
    if (!semiSupervisedEnabled && !activeLearningEnabled) {
      setError('Please select at least one technology (Semi-Supervised Learning or Active Learning)');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);
    setBatchResults(null);

    try {
      if (activeTab === 'upload' && uploadedFiles.length > 0) {
        // Batch upload and analyze
        const formData = new FormData();
        uploadedFiles.forEach(file => {
          formData.append('files', file);
        });
        formData.append('semi_supervised', semiSupervisedEnabled);
        formData.append('active_learning', activeLearningEnabled);

        const response = await axios.post(`${API_BASE_URL}/api/upload-files`, formData);

        setBatchResults(response.data);
      } else {
        // Single contract analysis - updated for new API
        const response = await axios.post(`${API_BASE_URL}/api/analyze_contract`, {
          contract_code: code,
          semi_supervised: semiSupervisedEnabled,
          active_learning: activeLearningEnabled,
        });

        setResult(response.data);
      }
    } catch (err) {
      console.error('Error analyzing contract:', err);
      setError(
        err.response?.data?.detail || 
        'Failed to analyze contract. Make sure the backend is running.'
      );
    } finally {
      setLoading(false);
    }
  };

  const getTechnologyUsed = () => {
    if (semiSupervisedEnabled && activeLearningEnabled) return 'Semi-Supervised + Active Learning';
    if (semiSupervisedEnabled) return 'Semi-Supervised Learning';
    if (activeLearningEnabled) return 'Active Learning';
    return 'None';
  };

  const getAccuracyForTechnology = () => {
    if (semiSupervisedEnabled && activeLearningEnabled) return '95.5%'; // Combined approach
    if (semiSupervisedEnabled) return '94.2%';
    if (activeLearningEnabled) return '92.8%';
    return 'N/A';
  };

  const getCostReduction = () => {
    if (semiSupervisedEnabled && activeLearningEnabled) return '75%'; // Best of both
    if (semiSupervisedEnabled) return '70%';
    if (activeLearningEnabled) return '60%';
    return '0%';
  };

  // 4 vulnerability classes (matches balanced dataset - backend)
  const VULNERABILITY_CLASSES = {
    0: { name: 'Reentrancy', color: 'danger', risk: 'Critical' },
    1: { name: 'Integer Overflow', color: 'warning', risk: 'High' },
    2: { name: 'Timestamp Dependency', color: 'info', risk: 'Medium' },
    3: { name: 'Dangerous Delegatecall', color: 'danger', risk: 'Critical' },
  };

  const getVulnerabilityBadge = (label) => {
    // Handle both numeric index and string label
    if (typeof label === 'number') {
      const vuln = VULNERABILITY_CLASSES[label];
      return vuln ? { text: vuln.name, color: vuln.color } : { text: 'Unknown', color: 'secondary' };
    }
    // If string label, find matching class
    for (const [idx, vuln] of Object.entries(VULNERABILITY_CLASSES)) {
      if (vuln.name.toLowerCase() === String(label).toLowerCase()) {
        return { text: vuln.name, color: vuln.color };
      }
    }
    return { text: label || 'Unknown', color: 'secondary' };
  };

  return (
    <div className="analyze-container">
      <div className="analyze-header">
        <h1>Smart Contract Vulnerability Detector</h1>
        <p>Detect potential security vulnerabilities in Solidity smart contracts using ASSBert</p>
      </div>

      <div className="analyze-content">
        {/* Input Section */}
        <div className="input-section">
          <div className="tab-buttons">
            <button 
              className={`tab-btn ${activeTab === 'paste' ? 'active' : ''}`}
              onClick={() => setActiveTab('paste')}
            >
              Paste Code
            </button>
            <button 
              className={`tab-btn ${activeTab === 'upload' ? 'active' : ''}`}
              onClick={() => setActiveTab('upload')}
            >
              <Upload size={16} /> Upload Files
            </button>
          </div>

          {activeTab === 'paste' ? (
            <textarea
              className="code-input"
              placeholder="Paste Solidity contract code here..."
              value={code}
              onChange={(e) => setCode(e.target.value)}
              disabled={loading}
            />
          ) : (
            <div className="upload-section">
              <label className="file-upload-area">
                <input 
                  type="file" 
                  accept=".sol" 
                  multiple
                  onChange={handleFileUpload}
                  style={{ display: 'none' }}
                />
                <div className="upload-icon">
                  <Upload size={48} />
                </div>
                <p>Click to upload or drag and drop</p>
                <p className="upload-hint">Supports single or multiple .sol files</p>
              </label>
              
              {uploadedFiles.length > 0 && (
                <div className="uploaded-files">
                  <h4>Uploaded Files ({uploadedFiles.length})</h4>
                  <div className="file-list">
                    {uploadedFiles.map((file, idx) => (
                      <div key={idx} className="file-item">
                        <FileText size={16} />
                        <span>{file.name}</span>
                        <span className="file-size">({(file.size / 1024).toFixed(1)} KB)</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="analyze-options">
            <div className="research-goal-box">
              <span className="goal-icon">🎯</span>
              <span><strong>Research Goal:</strong> Reducing expert labeling cost while maintaining detection accuracy</span>
            </div>
            
            <div className="option">
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={semiSupervisedEnabled}
                  onChange={(e) => handleSemiSupervisedChange(e.target.checked)}
                  disabled={loading}
                />
                <span>Semi-Supervised Learning</span>
                <span className="cost-badge">70% cost reduction</span>
              </label>
              <p className="option-desc">Uses 30% labeled + 70% unlabeled data • Accuracy: 94.2%</p>
            </div>

            <div className="option">
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={activeLearningEnabled}
                  onChange={(e) => handleActiveLearningChange(e.target.checked)}
                  disabled={loading}
                />
                <span>Active Learning</span>
                <span className="cost-badge">60% cost reduction</span>
              </label>
              <p className="option-desc">Strategic sampling of informative cases • Accuracy: 92.8%</p>
            </div>

            {semiSupervisedEnabled && activeLearningEnabled && (
              <div className="combined-tech-info">
                <span className="combined-icon">⚡</span>
                <span><strong>Combined Approach:</strong> 95.5% accuracy • 75% cost reduction</span>
              </div>
            )}
          </div>

          <button
            className="analyze-btn"
            onClick={handleAnalyze}
            disabled={loading || (activeTab === 'paste' && !code.trim()) || (activeTab === 'upload' && uploadedFiles.length === 0)}
          >
            {loading ? (
              <>
                <Loader size={18} className="spin" />
                Analyzing{uploadedFiles.length > 1 ? ` ${uploadedFiles.length} files...` : '...'}
              </>
            ) : (
              <>
                <Send size={18} />
                Analyze {activeTab === 'upload' && uploadedFiles.length > 1 ? `${uploadedFiles.length} Files` : 'Contract'}
              </>
            )}
          </button>

          {error && (
            <div className="alert alert-error">
              <AlertCircle size={18} />
              {error}
            </div>
          )}
        </div>

        {/* Batch Results Section */}
        {batchResults && (
          <div className="results-section">
            <div className="result-card batch-summary">
              <div className="result-header">
                <h2>Batch Analysis Results</h2>
                <div className="technology-badge">
                  {batchResults.technology_used || getTechnologyUsed()}
                </div>
              </div>

              <div className="accuracy-section">
                {batchResults.accuracy != null && (
                  <div className="accuracy-display">
                    <span className="accuracy-label">Model Accuracy</span>
                    <span className="accuracy-value">{(batchResults.accuracy || 0).toFixed(2)}%</span>
                  </div>
                )}
              </div>

              <div className="batch-stats">
                <div className="stat-box">
                  <span className="stat-value">{batchResults.total_files}</span>
                  <span className="stat-label">Total Files</span>
                </div>
                <div className="stat-box">
                  <span className="stat-value">{batchResults.analyzed_files}</span>
                  <span className="stat-label">Analyzed</span>
                </div>
                {batchResults.correct_predictions !== null && (
                  <div className="stat-box">
                    <span className="stat-value">{batchResults.correct_predictions}</span>
                    <span className="stat-label">Correct</span>
                  </div>
                )}
                <div className="stat-box">
                  <span className="stat-value">{(batchResults.summary?.avg_confidence * 100 || 0).toFixed(1)}%</span>
                  <span className="stat-label">Avg Confidence</span>
                </div>
              </div>

              <div className="tech-info-box">
                <h3>Technology Used: {batchResults.technology_used || getTechnologyUsed()}</h3>
                <p>
                  {(batchResults.technology_used || getTechnologyUsed()) === 'Semi-Supervised Learning' 
                    ? 'Using ASSBert with semi-supervised learning approach - leveraging both labeled and unlabeled data to improve model generalization and prediction confidence.'
                    : 'Using ASSBert with active learning approach - selecting the most informative samples for training to maximize accuracy with minimal labeled data.'}
                </p>
              </div>

              {batchResults.summary?.prediction_distribution && (
                <div className="distribution-section">
                  <h3>Vulnerability Distribution</h3>
                  <div className="distribution-bars">
                    {Object.entries(batchResults.summary.prediction_distribution).map(([label, count]) => (
                      <div key={label} className="dist-bar">
                        <span className="dist-label">{label}</span>
                        <div className="dist-bar-container">
                          <div 
                            className="dist-bar-fill"
                            style={{ width: `${(count / batchResults.total_files) * 100}%` }}
                          />
                        </div>
                        <span className="dist-count">{count}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="individual-results">
                <h3>Individual Results</h3>
                <div className="results-table">
                  <div className="table-header">
                    <span>File</span>
                    <span>Prediction</span>
                    <span>Confidence</span>
                    <span>Status</span>
                  </div>
                  {batchResults.results.map((r, idx) => (
                    <div key={idx} className="table-row">
                      <span className="file-name">{r.filename || `Contract ${idx + 1}`}</span>
                      <span className={`prediction ${r.prediction_label?.toLowerCase().replace(' ', '-')}`}>
                        {r.prediction_label || 'N/A'}
                      </span>
                      <span className="confidence">{((r.confidence || 0) * 100).toFixed(1)}%</span>
                      <span className="status">
                        {r.is_correct === true && <CheckCircle size={16} className="correct" />}
                        {r.is_correct === false && <XCircle size={16} className="incorrect" />}
                        {r.is_correct === null && <span>-</span>}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Single Results Section */}
        {result && (
          <div className="results-section">
            <div className="result-card">
              {/* Confidence quality warning banner */}
              {result.confidence_quality === 'low' && (
                <div className="confidence-warning confidence-low">
                  <AlertCircle size={18} />
                  <span><strong>Low Confidence Prediction</strong> — The model is uncertain about this result. It has been queued for expert review via Active Learning.</span>
                </div>
              )}
              {result.confidence_quality === 'medium' && (
                <div className="confidence-warning confidence-medium">
                  <AlertCircle size={18} />
                  <span><strong>Moderate Confidence</strong> — Manual review recommended to verify this prediction.</span>
                </div>
              )}

              <div className="result-header">
                <h2>Analysis Results</h2>
                {result.prediction !== undefined && result.confidence_quality !== 'low' && (
                  <div className={`vulnerability-badge badge-${getVulnerabilityBadge(result.prediction).color}`}>
                    {getVulnerabilityBadge(result.prediction).text}
                  </div>
                )}
                {result.prediction !== undefined && result.confidence_quality === 'low' && (
                  <div className="vulnerability-badge badge-secondary">
                    Uncertain — Needs Review
                  </div>
                )}
              </div>

              <div className="result-metrics">
                <div className="metric">
                  <span className="metric-label">Vulnerability Type</span>
                  <span className="metric-value">
                    {result.confidence_quality === 'low'
                      ? `${result.label || 'Unknown'} (needs verification)`
                      : result.label || 'Unknown'}
                  </span>
                </div>
                <div className="metric">
                  <span className="metric-label">Confidence</span>
                  <span className={`metric-value confidence-${result.confidence_quality || 'medium'}`}>
                    {((result.confidence || 0) * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="metric">
                  <span className="metric-label">Risk Level</span>
                  <span className={`metric-value risk-${result.risk_level || 'unknown'}`}>
                    {(result.risk_level || 'Unknown').toUpperCase()}
                  </span>
                </div>
                <div className="metric">
                  <span className="metric-label">Decision</span>
                  <span className="metric-value">
                    {(result.decision_outcome || '').replace(/_/g, ' ').toUpperCase()}
                  </span>
                </div>
              </div>

              {/* Decision Engine Output - EXPLICIT COMPONENT */}
              <div className="decision-section">
                <h3>🎯 Decision Engine Output</h3>
                <div className="decision-box">
                  <div className="decision-row">
                    <span className="decision-label">Decision Outcome:</span>
                    <span className={`decision-value outcome-${result.decision_outcome}`}>
                      {(result.decision_outcome || '').replace(/_/g, ' ')}
                    </span>
                  </div>
                  <div className="decision-row">
                    <span className="decision-label">Risk Assessment:</span>
                    <span className={`decision-value risk-${result.risk_level}`}>
                      {result.risk_level}
                    </span>
                  </div>
                  {result.uncertainty && (
                    <div className="uncertainty-metrics">
                      <div className="decision-row">
                        <span className="decision-label">Entropy:</span>
                        <span className="decision-value">{(result.uncertainty.entropy ?? 0).toFixed(4)}</span>
                      </div>
                      <div className="decision-row">
                        <span className="decision-label">Margin:</span>
                        <span className="decision-value">{(result.uncertainty.margin ?? 0).toFixed(4)}</span>
                      </div>
                    </div>
                  )}
                </div>
                {result.explanation && (
                  <div className="explanation-text">
                    <p>{result.explanation}</p>
                  </div>
                )}
              </div>

              {/* Active Learning Status */}
              {result.active_learning_triggered && (
                <div className="al-triggered-box">
                  <h3>🔄 Active Learning Triggered</h3>
                  <p>This sample has high uncertainty. It has been added to the expert review queue for labeling.</p>
                </div>
              )}

              {result.probabilities && (
                <div className="probability-chart">
                  <h3>Class Probabilities</h3>
                  {Object.entries(result.probabilities).map(([className, prob], idx) => (
                    <div key={idx} className="probability-bar">
                      <label>{className}</label>
                      <div className="bar-container">
                        <div
                          className="bar-fill"
                          style={{ width: `${prob * 100}%` }}
                        />
                      </div>
                      <span>{((prob || 0) * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              )}

              {/* Technology Info */}
              <div className="tech-info-box">
                <h3>🔬 Technology Used: {result.technology_used || getTechnologyUsed()}</h3>
                <div className="tech-stats">
                  <div className="tech-stat">
                    <span className="stat-label">Accuracy</span>
                    <span className="stat-value">
                      {result.confidence_quality === 'high'
                        ? `${((result.accuracy || 0) * 100).toFixed(1)}%`
                        : result.confidence_quality === 'medium'
                          ? 'Pending Review'
                          : 'Needs Expert'}
                    </span>
                  </div>
                  <div className="tech-stat">
                    <span className="stat-label">Cost Reduction</span>
                    <span className="stat-value">{getCostReduction()}</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default AnalyzeContract;
