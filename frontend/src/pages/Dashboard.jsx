import React, { useState, useEffect, useCallback } from 'react';
import {
  Activity, TrendingUp, AlertCircle, CheckCircle,
  Triangle, Users, Bot, PauseCircle, RefreshCw,
  Shield, Cpu, Database,
} from 'lucide-react';
import {
  getDashboardStats,
  getRecentPredictions,
  getRecentSessions,
  tsToString,
} from '../services/firebaseService';
import './Dashboard.css';

const API_BASE_URL = (process.env.REACT_APP_API_URL || 'http://localhost:8001').trim();

function Dashboard({ user }) {
  const [stats, setStats] = useState({
    totalAnalyses: 0,
    vulnerabilitiesFound: 0,
    avgConfidence: 0,
    modelAccuracy: 0.955,
  });
  const [trimodal, setTrimodal] = useState({ al: 0, defer: 0, ssl: 0 });
  const [recentPredictions, setRecentPredictions] = useState([]);
  const [modelInfo, setModelInfo] = useState(null);
  const [loading, setLoading] = useState(true);

  const fetchData = useCallback(async () => {
    try {
      // 1. Dashboard stats from Firestore
      const dbStats = await getDashboardStats();

      // 2. Recent predictions from Firestore
      const predictions = await getRecentPredictions(20);

      // Compute stats from Firestore predictions
      let vulnCount = 0;
      let confSum = 0;
      let alCount = 0, deferCount = 0, sslCount = 0;

      predictions.forEach((p) => {
        if (p.error) return;
        if (p.confidence) confSum += p.confidence;
        if (p.label) vulnCount++;
        // Tri-modal zone
        const conf = p.confidence || 0;
        if (conf < 0.60) alCount++;
        else if (conf < 0.85) deferCount++;
        else sslCount++;
      });

      const successPreds = predictions.filter((p) => !p.error);

      setStats({
        totalAnalyses: dbStats.totalPredictions || successPreds.length,
        vulnerabilitiesFound: vulnCount,
        avgConfidence: successPreds.length > 0 ? confSum / successPreds.length : 0,
        modelAccuracy: 0.955,
      });

      setTrimodal({ al: alCount, defer: deferCount, ssl: sslCount });
      setRecentPredictions(predictions.slice(0, 6));

      // 3. Model info from backend API (read-only, no admin key needed)
      try {
        const res = await fetch(`${API_BASE_URL}/api/model-info`);
        if (res.ok) setModelInfo(await res.json());
      } catch {
        // backend may be offline — that's fine
      }
    } catch (err) {
      console.error('Dashboard fetch error:', err);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchData();
    const id = setInterval(fetchData, 10000);
    return () => clearInterval(id);
  }, [fetchData]);

  const getZoneInfo = (confidence) => {
    if (confidence < 0.60) return { zone: 'AL Zone', cls: 'zone-al', Icon: Users };
    if (confidence < 0.85) return { zone: 'Defer', cls: 'zone-defer', Icon: PauseCircle };
    return { zone: 'SSL Zone', cls: 'zone-ssl', Icon: Bot };
  };

  return (
    <div className="dash-page">
      {/* Header */}
      <header className="dash-header">
        <div>
          <h1 className="dash-title">Dashboard</h1>
          <p className="dash-subtitle">Tri-modal Confidence Triage · ASSBert System</p>
        </div>
        <div className="dash-header-actions">
          <span className="dash-model-badge">
            <span className="pulse-dot" />
            ASSBert Active
          </span>
          <button className="dash-refresh-btn" onClick={fetchData} title="Refresh">
            <RefreshCw size={16} />
          </button>
        </div>
      </header>

      {loading ? (
        <div className="dash-loader">
          <div className="spinner" />
          <p>Loading dashboard…</p>
        </div>
      ) : (
        <>
          {/* Stat Cards */}
          <div className="dash-stats-grid">
            <StatCard icon={<Activity />} label="Total Analyses" value={stats.totalAnalyses} accent="blue" sub="From Firestore" />
            <StatCard icon={<AlertCircle />} label="Vulnerabilities" value={stats.vulnerabilitiesFound} accent="red"
              sub={stats.totalAnalyses > 0 ? `${((stats.vulnerabilitiesFound / stats.totalAnalyses) * 100).toFixed(1)}% of total` : '—'} />
            <StatCard icon={<TrendingUp />} label="Avg Confidence" value={`${(stats.avgConfidence * 100).toFixed(1)}%`} accent="green" sub="Model confidence" />
            <StatCard icon={<CheckCircle />} label="Model Accuracy" value={`${(stats.modelAccuracy * 100).toFixed(1)}%`} accent="purple" sub="Combined AL + SSL" />
          </div>

          {/* Trimodal Zone Row */}
          <section className="dash-section">
            <h2 className="dash-section-title"><Triangle size={18} /> Tri-modal Zone Distribution</h2>
            <div className="trimodal-grid">
              <ZoneCard cls="al" icon={<Users size={26} />} value={trimodal.al} label="Active Learning" range="< 60% confidence" />
              <ZoneCard cls="defer" icon={<PauseCircle size={26} />} value={trimodal.defer} label="Deferred" range="60 – 85% confidence" />
              <ZoneCard cls="ssl" icon={<Bot size={26} />} value={trimodal.ssl} label="Semi-Supervised" range="≥ 85% confidence" />
            </div>
          </section>

          {/* Model overview */}
          {modelInfo && (
            <section className="dash-section">
              <h2 className="dash-section-title"><Cpu size={18} /> System Overview</h2>
              <div className="model-overview-grid">
                <div className="model-overview-card">
                  <Shield size={20} className="overview-icon" />
                  <div>
                    <span className="overview-label">Architecture</span>
                    <span className="overview-value">{modelInfo.algorithm || 'ASSBert'}</span>
                  </div>
                </div>
                <div className="model-overview-card">
                  <Database size={20} className="overview-icon" />
                  <div>
                    <span className="overview-label">Device</span>
                    <span className="overview-value">{(modelInfo.device || 'cpu').toUpperCase()}</span>
                  </div>
                </div>
                <div className="model-overview-card">
                  <TrendingUp size={20} className="overview-icon" />
                  <div>
                    <span className="overview-label">F1 Score</span>
                    <span className="overview-value">{modelInfo.f1_score ? `${(modelInfo.f1_score * 100).toFixed(1)}%` : '—'}</span>
                  </div>
                </div>
                <div className="model-overview-card">
                  <Activity size={20} className="overview-icon" />
                  <div>
                    <span className="overview-label">Labeling Saved</span>
                    <span className="overview-value">{modelInfo.research_metrics?.labeling_cost_reduction || '70%'}</span>
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* Recent Activity from Firestore */}
          <section className="dash-section">
            <h2 className="dash-section-title"><Activity size={18} /> Recent Predictions</h2>
            {recentPredictions.length > 0 ? (
              <div className="activity-list">
                {recentPredictions.map((item, i) => {
                  if (item.error) return null;
                  const zi = getZoneInfo(item.confidence || 0);
                  const ZIcon = zi.Icon;
                  return (
                    <div className="activity-card" key={item.id || i} style={{ animationDelay: `${i * 60}ms` }}>
                      <div className="activity-top">
                        <span className="activity-type">{item.label || `Class ${item.prediction}`}</span>
                        <div className="activity-badges">
                          <span className={`zone-badge ${zi.cls}`}><ZIcon size={12} /> {zi.zone}</span>
                          <span className="activity-conf">{((item.confidence || 0) * 100).toFixed(1)}%</span>
                        </div>
                      </div>
                      {item.explanation && <p className="activity-desc">{item.explanation}</p>}
                      <span className="activity-time">{tsToString(item.createdAt)}</span>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="empty-state">
                <Database size={32} />
                <p>No predictions stored yet — upload a dataset to get started.</p>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}

/* ----- Sub-components ----- */

function StatCard({ icon, label, value, accent, sub }) {
  return (
    <div className={`stat-card stat-card--${accent}`}>
      <div className={`stat-icon-ring stat-ring--${accent}`}>{icon}</div>
      <div className="stat-body">
        <span className="stat-label">{label}</span>
        <span className="stat-value">{value}</span>
        <span className="stat-sub">{sub}</span>
      </div>
    </div>
  );
}

function ZoneCard({ cls, icon, value, label, range }) {
  return (
    <div className={`trimodal-card trimodal--${cls}`}>
      <div className="trimodal-icon">{icon}</div>
      <span className="trimodal-value">{value}</span>
      <span className="trimodal-label">{label}</span>
      <span className="trimodal-range">{range}</span>
    </div>
  );
}

export default Dashboard;
