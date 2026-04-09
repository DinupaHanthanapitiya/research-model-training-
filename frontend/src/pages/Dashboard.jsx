import React, { useState, useEffect } from 'react';
import { Activity, TrendingUp, AlertCircle, CheckCircle, Triangle, Users, Bot, PauseCircle } from 'lucide-react';
import axios from 'axios';
import './Dashboard.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8001';

function Dashboard() {
  const [stats, setStats] = useState({
    totalAnalyses: 0,
    vulnerabilitiesFound: 0,
    avgConfidence: 0,
    modelAccuracy: 0.942
  });
  const [trimodalStats, setTrimodalStats] = useState({
    alZone: 0,
    deferZone: 0,
    sslZone: 0
  });
  const [history, setHistory] = useState([]);

  useEffect(() => {
    let active = true;

    const fetchAll = async () => {
      try {
        const [historyRes, metricsRes] = await Promise.all([
          axios.get(`${API_BASE_URL}/api/history`),
          axios.get(`${API_BASE_URL}/api/integrated_training/metrics`).catch(() => null)
        ]);
        if (!active) return;

        const analyses = historyRes.data.analyses || [];

        // Stats
        let vulnerabilitiesCount = 0;
        let totalConfidence = 0;
        analyses.forEach(a => {
          if (a.confidence) totalConfidence += a.confidence;
          const pred = (a.prediction || '').toLowerCase();
          if (pred.includes('delegatecall') || pred.includes('overflow') || pred.includes('reentrancy') || pred.includes('timestamp') || pred.includes('access')) {
            vulnerabilitiesCount++;
          }
        });
        setStats({
          totalAnalyses: analyses.length,
          vulnerabilitiesFound: vulnerabilitiesCount,
          avgConfidence: analyses.length > 0 ? totalConfidence / analyses.length : 0,
          modelAccuracy: 0.942
        });

        // Recent activity (newest first, limit 5)
        setHistory([...analyses].reverse().slice(0, 5));

        // Trimodal
        if (metricsRes?.data?.training_status) {
          setTrimodalStats({
            alZone: metricsRes.data.training_status.labeled_samples || 0,
            deferZone: metricsRes.data.training_status.unlabeled_remaining || 0,
            sslZone: metricsRes.data.training_status.pseudo_labeled_samples || 0
          });
        }
      } catch (err) {
        console.error('Dashboard fetch error:', err);
      }
    };

    fetchAll();
    const interval = setInterval(fetchAll, 5000);
    return () => { active = false; clearInterval(interval); };
  }, []);

  const getConfidenceZone = (confidence) => {
    if (confidence < 0.60) return { zone: 'AL Zone', class: 'zone-al', icon: Users };
    if (confidence < 0.85) return { zone: 'Defer', class: 'zone-defer', icon: PauseCircle };
    return { zone: 'SSL Zone', class: 'zone-ssl', icon: Bot };
  };

  return (
    <div className="dashboard-container">
      <div className="dashboard-header">
        <h1>Dashboard</h1>
        <div className="model-indicator">
          <span className="model-dot"></span>
          <span>ASSBert Active</span>
        </div>
      </div>
      <p className="subtitle">Tri-modal Confidence Triage Overview</p>

      {/* Main Stats */}
      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-icon icon-blue">
            <Activity size={24} />
          </div>
          <div className="stat-content">
            <h3>Total Analyses</h3>
            <p className="stat-value">{stats.totalAnalyses}</p>
            <span className="stat-trend">Live updated</span>
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-icon icon-red">
            <AlertCircle size={24} />
          </div>
          <div className="stat-content">
            <h3>Vulnerabilities Found</h3>
            <p className="stat-value">{stats.vulnerabilitiesFound}</p>
            <span className="stat-trend">{stats.totalAnalyses > 0 ? `${((stats.vulnerabilitiesFound/stats.totalAnalyses)*100).toFixed(1)}% of contracts` : 'N/A'}</span>
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-icon icon-green">
            <TrendingUp size={24} />
          </div>
          <div className="stat-content">
            <h3>Average Confidence</h3>
            <p className="stat-value">{(stats.avgConfidence * 100).toFixed(1)}%</p>
            <span className="stat-trend">Model confidence</span>
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-icon icon-purple">
            <CheckCircle size={24} />
          </div>
          <div className="stat-content">
            <h3>Model Accuracy</h3>
            <p className="stat-value">{(stats.modelAccuracy * 100).toFixed(1)}%</p>
            <span className="stat-trend">ASSBert v1.0</span>
          </div>
        </div>
      </div>

      {/* Tri-modal Zone Stats */}
      <div className="trimodal-section">
        <h2>
          <Triangle size={20} />
          Tri-modal Zone Distribution
        </h2>
        <div className="zone-stats-grid">
          <div className="zone-stat-card al-zone">
            <Users size={28} />
            <div className="zone-stat-content">
              <span className="zone-stat-value">{trimodalStats.alZone}</span>
              <span className="zone-stat-label">Active Learning</span>
              <span className="zone-stat-range">&lt; 60% confidence</span>
            </div>
          </div>
          
          <div className="zone-stat-card defer-zone">
            <PauseCircle size={28} />
            <div className="zone-stat-content">
              <span className="zone-stat-value">{trimodalStats.deferZone}</span>
              <span className="zone-stat-label">Deferred</span>
              <span className="zone-stat-range">60-85% confidence</span>
            </div>
          </div>
          
          <div className="zone-stat-card ssl-zone">
            <Bot size={28} />
            <div className="zone-stat-content">
              <span className="zone-stat-value">{trimodalStats.sslZone}</span>
              <span className="zone-stat-label">Semi-Supervised</span>
              <span className="zone-stat-range">≥ 85% confidence</span>
            </div>
          </div>
        </div>
      </div>

      {/* Recent Activity */}
      <div className="recent-section">
        <h2>Recent Activity</h2>
        {history.length > 0 ? (
          <div className="activity-list">
            {history.map((activity, idx) => {
              const zoneInfo = getConfidenceZone(activity.confidence);
              const ZoneIcon = zoneInfo.icon;
              return (
                <div key={idx} className="activity-card">
                  <div className="activity-header">
                    <span className="activity-type">{activity.prediction}</span>
                    <div className="activity-meta">
                      <span className={`zone-badge ${zoneInfo.class}`}>
                        <ZoneIcon size={12} />
                        {zoneInfo.zone}
                      </span>
                      <span className="activity-confidence">{(activity.confidence * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                  <p className="activity-time">{new Date(activity.timestamp).toLocaleString()}</p>
                  {activity.explanation && <p className="activity-desc">{activity.explanation}</p>}
                </div>
              );
            })}
          </div>
        ) : (
          <div className="activity-card">
            <p className="no-data">No recent analyses yet. Start by analyzing a contract!</p>
          </div>
        )}
      </div>
    </div>
  );
}

export default Dashboard;
