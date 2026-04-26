import React, { useMemo, useState } from 'react';
import {
  FileBarChart, Download, PieChart, TrendingUp, Shield,
  AlertTriangle, CheckCircle2, Users, Bot, PauseCircle,
  BarChart3, Activity, Layers, ArrowLeft,
} from 'lucide-react';
import './Summary.css';

const VULN_MAP = {
  'Reentrancy':             { name: 'Reentrancy',             risk: 'Critical', color: '#ef4444' },
  'Integer Overflow':       { name: 'Integer Overflow',        risk: 'High',     color: '#f59e0b' },
  'Timestamp Dependency':   { name: 'Timestamp Dependency',    risk: 'Medium',   color: '#3b82f6' },
  'Dangerous Delegatecall': { name: 'Dangerous Delegatecall',  risk: 'Critical', color: '#a855f7' },
  'Safe':                   { name: 'Safe',                    risk: 'Safe',     color: '#10b981' },
};

const CLASS_BY_INDEX = {
  0: 'Dangerous Delegatecall',
  1: 'Integer Overflow',
  2: 'Reentrancy',
  3: 'Safe',
  4: 'Timestamp Dependency',
};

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

function Summary({ adminKey, predictionResults, uploadResults }) {
  const [downloading, setDownloading] = useState(false);

  const results = predictionResults || [];
  const successResults = useMemo(() => results.filter((r) => !r.error), [results]);
  const errorResults = useMemo(() => results.filter((r) => r.error), [results]);

  // Aggregated stats
  const stats = useMemo(() => {
    if (successResults.length === 0) return null;

    const totalConf = successResults.reduce((sum, r) => sum + (r.confidence || 0), 0);
    const avgConf = totalConf / successResults.length;

    // Distribution by class
    const classDist = {};
    successResults.forEach((r) => {
      const label = normalizeModelLabel(r.label, r.prediction);
      classDist[label] = (classDist[label] || 0) + 1;
    });

    // Decision outcome distribution
    const decisionDist = {};
    successResults.forEach((r) => {
      const outcome = r.decision_outcome || 'unknown';
      decisionDist[outcome] = (decisionDist[outcome] || 0) + 1;
    });

    // Risk level distribution
    const riskDist = {};
    successResults.forEach((r) => {
      const risk = r.risk_level || 'unknown';
      riskDist[risk] = (riskDist[risk] || 0) + 1;
    });

    // Tri-modal zone distribution
    let alCount = 0, deferCount = 0, sslCount = 0;
    successResults.forEach((r) => {
      if (r.confidence < 0.60) alCount++;
      else if (r.confidence < 0.85) deferCount++;
      else sslCount++;
    });

    // Confidence range distribution
    const confRanges = { '0-30%': 0, '30-60%': 0, '60-85%': 0, '85-100%': 0 };
    successResults.forEach((r) => {
      const c = r.confidence || 0;
      if (c < 0.3) confRanges['0-30%']++;
      else if (c < 0.6) confRanges['30-60%']++;
      else if (c < 0.85) confRanges['60-85%']++;
      else confRanges['85-100%']++;
    });

    return {
      total: successResults.length,
      errors: errorResults.length,
      avgConfidence: avgConf,
      classDist,
      decisionDist,
      riskDist,
      trimodal: { al: alCount, defer: deferCount, ssl: sslCount },
      confRanges,
    };
  }, [successResults, errorResults]);

  // CSV generation & download
  const generateCSV = () => {
    if (successResults.length === 0) return;

    setDownloading(true);

    const headers = [
      'Index',
      'Vulnerability',
      'Class_Index',
      'Confidence',
      'Confidence_Quality',
      'Decision_Outcome',
      'Risk_Level',
      'Explanation',
      'Entropy',
      'Margin',
      'Active_Learning_Triggered',
      'Technology_Used',
      'Accuracy',
      'Prob_Reentrancy',
      'Prob_Integer_Overflow',
      'Prob_Safe',
      'Prob_Timestamp_Dependency',
      'Prob_Dangerous_Delegatecall',
    ];

    const rows = successResults.map((r, i) => {
      const probs = r.probabilities || {};
      const label = normalizeModelLabel(r.label, r.prediction);
      return [
        i + 1,
        `"${(label || '').replace(/"/g, '""')}"`,
        r.prediction,
        r.confidence?.toFixed(6) || '',
        r.confidence_quality || '',
        r.decision_outcome || '',
        r.risk_level || '',
        `"${(r.explanation || '').replace(/"/g, '""')}"`,
        r.uncertainty?.entropy?.toFixed(6) || '',
        r.uncertainty?.margin?.toFixed(6) || '',
        r.active_learning_triggered ? 'TRUE' : 'FALSE',
        `"${(r.technology_used || '').replace(/"/g, '""')}"`,
        r.accuracy?.toFixed(4) || '',
        probs['Reentrancy']?.toFixed(6) || '',
        probs['Integer Overflow']?.toFixed(6) || '',
        probs['Safe']?.toFixed(6) || '',
        probs['Timestamp Dependency']?.toFixed(6) || '',
        probs['Dangerous Delegatecall']?.toFixed(6) || '',
      ].join(',');
    });

    const csv = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `vulnerability_predictions_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);

    setTimeout(() => setDownloading(false), 1200);
  };

  if (results.length === 0) {
    return (
      <div className="summary-page">
        <header className="summary-header">
          <h1 className="page-title">Summary</h1>
          <p className="page-subtitle">Run predictions first to see the summary</p>
        </header>
        <div className="summary-empty">
          <FileBarChart size={48} />
          <h2>No Predictions Yet</h2>
          <p>Navigate to the <strong>Predictions</strong> page to analyze contracts first.</p>
        </div>
      </div>
    );
  }

  const maxClassCount = stats ? Math.max(...Object.values(stats.classDist), 1) : 1;

  return (
    <div className="summary-page">
      <header className="summary-header">
        <div>
          <h1 className="page-title">Analysis Summary</h1>
          <p className="page-subtitle">
            {stats?.total} contract{stats?.total !== 1 ? 's' : ''} analyzed
            {uploadResults?.outputs?.length > 0 &&
              ` · from ${uploadResults.outputs.map((o) => o.source_file || o.filename).join(', ')}`}
          </p>
        </div>
        <button
          className="btn-download"
          onClick={generateCSV}
          disabled={downloading || successResults.length === 0}
        >
          {downloading ? (
            <>
              <CheckCircle2 size={16} /> Downloaded!
            </>
          ) : (
            <>
              <Download size={16} /> Download CSV
            </>
          )}
        </button>
      </header>

      {/* Overview Stats Row */}
      <div className="summary-overview-row">
        <div className="overview-stat">
          <Activity size={20} />
          <div>
            <span className="overview-stat-value">{stats?.total || 0}</span>
            <span className="overview-stat-label">Analyzed</span>
          </div>
        </div>
        <div className="overview-stat">
          <TrendingUp size={20} />
          <div>
            <span className="overview-stat-value">{stats ? `${(stats.avgConfidence * 100).toFixed(1)}%` : '—'}</span>
            <span className="overview-stat-label">Avg Confidence</span>
          </div>
        </div>
        <div className="overview-stat">
          <CheckCircle2 size={20} />
          <div>
            <span className="overview-stat-value">{stats?.decisionDist?.auto_accept || 0}</span>
            <span className="overview-stat-label">Auto Accepted</span>
          </div>
        </div>
        <div className="overview-stat">
          <AlertTriangle size={20} />
          <div>
            <span className="overview-stat-value">{stats?.errors || 0}</span>
            <span className="overview-stat-label">Errors</span>
          </div>
        </div>
      </div>

      {/* Two-column layout */}
      <div className="summary-grid">
        {/* Vulnerability Distribution */}
        <div className="summary-card">
          <h3 className="summary-card-title"><PieChart size={16} /> Vulnerability Distribution</h3>
          <div className="dist-bars">
            {stats && Object.entries(stats.classDist).map(([cls, count]) => {
              const pct = ((count / stats.total) * 100).toFixed(1);
              const vulnEntry = Object.values(VULN_MAP).find((v) => v.name === cls);
              const barColor = vulnEntry?.color || '#64748b';
              return (
                <div className="dist-bar-row" key={cls}>
                  <div className="dist-bar-header">
                    <span className="dist-bar-label">
                      <span className="dist-dot" style={{ background: barColor }} />
                      {cls}
                    </span>
                    <span className="dist-bar-count">{count} ({pct}%)</span>
                  </div>
                  <div className="dist-bar-track">
                    <div
                      className="dist-bar-fill"
                      style={{ width: `${(count / maxClassCount) * 100}%`, background: barColor }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Tri-modal Zone Distribution */}
        <div className="summary-card">
          <h3 className="summary-card-title"><Layers size={16} /> Tri-modal Triage Zones</h3>
          {stats && (
            <div className="trimodal-summary">
              <TrimodalRow
                icon={<Users size={18} />}
                label="Active Learning"
                sub="< 60% confidence"
                count={stats.trimodal.al}
                total={stats.total}
                cls="al"
              />
              <TrimodalRow
                icon={<PauseCircle size={18} />}
                label="Deferred"
                sub="60 – 85% confidence"
                count={stats.trimodal.defer}
                total={stats.total}
                cls="defer"
              />
              <TrimodalRow
                icon={<Bot size={18} />}
                label="Semi-Supervised"
                sub="≥ 85% confidence"
                count={stats.trimodal.ssl}
                total={stats.total}
                cls="ssl"
              />
            </div>
          )}
        </div>

        {/* Decision Outcome */}
        <div className="summary-card">
          <h3 className="summary-card-title"><Shield size={16} /> Decision Outcomes</h3>
          {stats && (
            <div className="decision-summary">
              {Object.entries(stats.decisionDist).map(([outcome, count]) => {
                const pct = ((count / stats.total) * 100).toFixed(1);
                const outcomeLabel = outcome.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
                let badgeCls = 'badge--neutral';
                if (outcome === 'auto_accept') badgeCls = 'badge--success';
                if (outcome === 'manual_review') badgeCls = 'badge--warning';
                if (outcome === 'active_learning_trigger') badgeCls = 'badge--danger';

                return (
                  <div className="decision-row" key={outcome}>
                    <span className={`badge ${badgeCls}`}>{outcomeLabel}</span>
                    <div className="decision-bar-track">
                      <div className="decision-bar-fill" style={{ width: `${pct}%` }} />
                    </div>
                    <span className="decision-count">{count} ({pct}%)</span>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Confidence Distribution */}
        <div className="summary-card">
          <h3 className="summary-card-title"><BarChart3 size={16} /> Confidence Ranges</h3>
          {stats && (
            <div className="conf-dist">
              {Object.entries(stats.confRanges).map(([range, count]) => {
                const pct = stats.total > 0 ? ((count / stats.total) * 100).toFixed(1) : '0.0';
                return (
                  <div className="conf-dist-row" key={range}>
                    <span className="conf-dist-range">{range}</span>
                    <div className="conf-dist-bar-track">
                      <div
                        className="conf-dist-bar-fill"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <span className="conf-dist-count">{count}</span>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Risk Distribution */}
        <div className="summary-card">
          <h3 className="summary-card-title"><AlertTriangle size={16} /> Risk Level Breakdown</h3>
          {stats && (
            <div className="risk-summary">
              {Object.entries(stats.riskDist).map(([risk, count]) => {
                let riskColor = '#64748b';
                if (risk === 'critical') riskColor = '#ef4444';
                else if (risk === 'high') riskColor = '#f59e0b';
                else if (risk === 'medium') riskColor = '#3b82f6';
                else if (risk === 'low') riskColor = '#10b981';

                return (
                  <div className="risk-row" key={risk}>
                    <span className="risk-dot" style={{ background: riskColor }} />
                    <span className="risk-label">{risk.charAt(0).toUpperCase() + risk.slice(1)}</span>
                    <span className="risk-count">{count}</span>
                  </div>
                );
              })}
            </div>
          )}
        </div>

      </div>

      {/* Full results table */}
      <section className="summary-table-section">
        <h3 className="summary-card-title"><FileBarChart size={16} /> Detailed Results</h3>
        <div className="table-scroll">
          <table className="summary-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Vulnerability</th>
                <th>Confidence</th>
                <th>Decision</th>
                <th>Risk</th>
                <th>Entropy</th>
                <th>Margin</th>
                <th>AL Triggered</th>
              </tr>
            </thead>
            <tbody>
              {successResults.map((r, i) => {
                let confCls = 'conf-high';
                if (r.confidence < 0.60) confCls = 'conf-low';
                else if (r.confidence < 0.85) confCls = 'conf-med';

                let decBadge = 'badge--neutral';
                if (r.decision_outcome === 'auto_accept') decBadge = 'badge--success';
                if (r.decision_outcome === 'manual_review') decBadge = 'badge--warning';
                if (r.decision_outcome === 'active_learning_trigger') decBadge = 'badge--danger';

                return (
                  <tr key={i}>
                    <td className="cell-mono">{i + 1}</td>
                    <td>{normalizeModelLabel(r.label, r.prediction)}</td>
                    <td className={`cell-mono ${confCls}`}>{(r.confidence * 100).toFixed(1)}%</td>
                    <td>
                      <span className={`badge ${decBadge}`}>
                        {(r.decision_outcome || '').replace(/_/g, ' ')}
                      </span>
                    </td>
                    <td>{r.risk_level || '—'}</td>
                    <td className="cell-mono">{r.uncertainty?.entropy?.toFixed(3) || '—'}</td>
                    <td className="cell-mono">{r.uncertainty?.margin?.toFixed(3) || '—'}</td>
                    <td>{r.active_learning_triggered ? '⚡ Yes' : 'No'}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* CSV download bar */}
      <div className="csv-download-bar">
        <div className="csv-download-info">
          <Download size={20} />
          <div>
            <strong>Ready to export</strong>
            <p>{successResults.length} balanced predictions · Post-model balancing · Full probability data included</p>
          </div>
        </div>
        <button
          className="btn-download btn-download--lg"
          onClick={generateCSV}
          disabled={downloading}
        >
          {downloading ? (
            <><CheckCircle2 size={18} /> Downloaded!</>
          ) : (
            <><Download size={18} /> Download as CSV</>
          )}
        </button>
      </div>
    </div>
  );
}

/* Sub-component */
function TrimodalRow({ icon, label, sub, count, total, cls }) {
  const pct = total > 0 ? ((count / total) * 100).toFixed(1) : '0.0';
  return (
    <div className={`trimodal-summary-row trimodal-row--${cls}`}>
      <div className="trimodal-row-icon">{icon}</div>
      <div className="trimodal-row-info">
        <span className="trimodal-row-label">{label}</span>
        <span className="trimodal-row-sub">{sub}</span>
      </div>
      <div className="trimodal-row-stats">
        <span className="trimodal-row-count">{count}</span>
        <span className="trimodal-row-pct">{pct}%</span>
      </div>
    </div>
  );
}

export default Summary;
