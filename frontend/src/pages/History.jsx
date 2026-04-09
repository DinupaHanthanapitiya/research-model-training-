import React, { useState, useEffect } from 'react';
import { Trash2, Eye } from 'lucide-react';
import axios from 'axios';
import './PageStyle.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8001';

const VULNERABILITY_COLORS = {
  'reentrancy': 'danger',
  'integer overflow': 'warning',
  'timestamp dependency': 'info',
  'dangerous delegatecall': 'danger',
};

const getBadgeColor = (prediction) => {
  if (!prediction) return 'unknown';
  return VULNERABILITY_COLORS[prediction.toLowerCase()] || 'unknown';
};

function History() {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [selectedAnalysis, setSelectedAnalysis] = useState(null);

  useEffect(() => {
    let active = true;
    const doFetch = async () => {
      try {
        const response = await axios.get(`${API_BASE_URL}/api/history`);
        if (!active) return;
        const analyses = [...(response.data.analyses || [])].reverse();
        setHistory(analyses);
        setError(null);
      } catch (err) {
        if (!active) return;
        console.error('Error fetching history:', err);
        setError('Could not load history. Is the backend running?');
      } finally {
        if (active) setLoading(false);
      }
    };
    doFetch();
    const interval = setInterval(doFetch, 5000);
    return () => { active = false; clearInterval(interval); };
  }, []);

  if (loading) {
    return <div className="page-container"><p style={{color:'#94a3b8'}}>Loading history...</p></div>;
  }

  return (
    <div className="page-container">
      <h1>Analysis History</h1>
      <p className="subtitle">Previous contract analyses{history.length > 0 ? ` (${history.length} total)` : ''}</p>

      {error && <p style={{color:'#f87171', marginBottom:'1rem'}}>{error}</p>}

      {history.length === 0 ? (
        <div className="empty-state">
          <h2>No analyses yet</h2>
          <p>Start by analyzing a smart contract to build your history.</p>
        </div>
      ) : (
        <div className="history-table">
          <table>
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Prediction</th>
                <th>Confidence</th>
                <th>Code Length</th>
                <th>Explanation</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {history.map((item, idx) => (
                <tr key={idx}>
                  <td className="date">
                    {new Date(item.timestamp).toLocaleString()}
                  </td>
                  <td>
                    <span className={`badge badge-${getBadgeColor(item.prediction)}`}>
                      {item.prediction || 'Unknown'}
                    </span>
                  </td>
                  <td className="confidence">
                    {item.confidence ? (item.confidence * 100).toFixed(1) : 'N/A'}%
                  </td>
                  <td className="code-length">
                    {item.code_length || 'N/A'}
                  </td>
                  <td className="explanation">
                    <span title={item.explanation || ''}>
                      {item.explanation ? item.explanation.substring(0, 40) + '...' : 'N/A'}
                    </span>
                  </td>
                  <td className="actions">
                    <button 
                      className="action-btn"
                      onClick={() => setSelectedAnalysis(item)}
                      title="View details"
                    >
                      <Eye size={16} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {selectedAnalysis && (
        <div className="modal-overlay" onClick={() => setSelectedAnalysis(null)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <h2>Analysis Details</h2>
            <div className="modal-body">
              <p><strong>Timestamp:</strong> {new Date(selectedAnalysis.timestamp).toLocaleString()}</p>
              <p><strong>Prediction:</strong> {selectedAnalysis.prediction}</p>
              <p><strong>Confidence:</strong> {(selectedAnalysis.confidence * 100).toFixed(1)}%</p>
              <p><strong>Code Length:</strong> {selectedAnalysis.code_length}</p>
              <p><strong>Explanation:</strong></p>
              <p className="explanation-text">{selectedAnalysis.explanation}</p>
              {selectedAnalysis.top_features && (
                <>
                  <p><strong>Top Features:</strong></p>
                  <p className="features-text">{selectedAnalysis.top_features.join(', ')}</p>
                </>
              )}
              {selectedAnalysis.probabilities && (
                <>
                  <p><strong>Probabilities:</strong></p>
                  <ul className="probabilities-list">
                    {Object.entries(selectedAnalysis.probabilities).map(([key, val]) => (
                      <li key={key}>{key}: {(val * 100).toFixed(1)}%</li>
                    ))}
                  </ul>
                </>
              )}
            </div>
            <button className="close-btn" onClick={() => setSelectedAnalysis(null)}>Close</button>
          </div>
        </div>
      )}

      <style>{`
        .modal-overlay {
          position: fixed;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          background: rgba(0, 0, 0, 0.8);
          display: flex;
          align-items: center;
          justify-content: center;
          z-index: 1000;
        }
        .modal-content {
          background: #1e1e1e;
          color: #e0e0e0;
          padding: 2rem;
          border-radius: 8px;
          max-width: 600px;
          max-height: 80vh;
          overflow-y: auto;
          box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
          border: 1px solid #333;
        }
        .modal-content h2 {
          color: #4CAF50;
          margin-bottom: 1rem;
        }
        .modal-body {
          margin: 1rem 0;
        }
        .modal-body p {
          margin: 0.5rem 0;
          word-break: break-word;
        }
        .modal-body strong {
          color: #4CAF50;
        }
        .explanation-text {
          background: #2a2a2a;
          padding: 1rem;
          border-radius: 4px;
          margin: 0.5rem 0 !important;
          color: #e0e0e0;
          border: 1px solid #333;
        }
        .features-text {
          background: #2a2a2a;
          padding: 0.5rem;
          border-radius: 4px;
          font-size: 0.9em;
          margin: 0.5rem 0 !important;
          color: #e0e0e0;
          border: 1px solid #333;
        }
        .probabilities-list {
          list-style: none;
          padding: 0.5rem 0;
          margin: 0.5rem 0;
        }
        .probabilities-list li {
          padding: 0.3rem 0;
          background: #2a2a2a;
          padding: 0.5rem;
          margin: 0.3rem 0;
          border-radius: 4px;
          color: #e0e0e0;
          border: 1px solid #333;
        }
        .close-btn {
          background: #333;
          color: white;
          padding: 0.5rem 1rem;
          border: none;
          border-radius: 4px;
          cursor: pointer;
          margin-top: 1rem;
        }
        .close-btn:hover {
          background: #555;
        }
      `}</style>
    </div>
  );
}

export default History;
