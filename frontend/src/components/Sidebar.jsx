import React, { useState, useEffect } from 'react';
import { Lock, BarChart3, LineChart, Zap, Clock, Settings, Triangle, Brain } from 'lucide-react';
import axios from 'axios';
import './Sidebar.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8001';

function Sidebar({ currentPage, onPageChange }) {
  const [isOnline, setIsOnline] = useState(false);

  const menuItems = [
    { id: 'dashboard', label: 'Dashboard', sublabel: 'Overview & stats', icon: BarChart3 },
    { id: 'analyze', label: 'Analyze Contract', sublabel: 'Detect vulnerabilities', icon: Lock },
    { id: 'trimodal', label: 'Tri-modal Triage', sublabel: 'AL-SSL Pipeline', icon: Triangle },
    { id: 'model-info', label: 'ASSBert Model', sublabel: 'Model architecture', icon: Brain },
    { id: 'features', label: 'Architecture', sublabel: 'Model components', icon: LineChart },
    { id: 'history', label: 'History', sublabel: 'Previous analyses', icon: Clock },
  ];

  // Check backend health status
  useEffect(() => {
    const checkBackendStatus = async () => {
      try {
        await axios.get(`${API_BASE_URL}/health`, { timeout: 2000 });
        setIsOnline(true);
      } catch (error) {
        setIsOnline(false);
      }
    };

    checkBackendStatus();
    const interval = setInterval(checkBackendStatus, 10000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="sidebar">
      <div className="sidebar-header">
        <div className="logo">
          <div>
            <h1>ASSBert</h1>
            <p>Tri-modal Analyzer</p>
          </div>
        </div>
        <div className={isOnline ? "online-badge" : "offline-badge"}>
          <span className={isOnline ? "online-dot" : "offline-dot"}></span>
          {isOnline ? 'ONLINE' : 'OFFLINE'}
        </div>
      </div>

      <div className="model-badge">
        <span className="badge-label">Active Model</span>
        <span className="badge-value">ASSBert v1.0</span>
      </div>

      <nav className="sidebar-nav">
        {menuItems.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              className={`nav-item ${currentPage === item.id ? 'active' : ''}`}
              onClick={() => onPageChange(item.id)}
            >
              <Icon size={20} />
              <div className="nav-text">
                <span className="nav-label">{item.label}</span>
                <span className="nav-sublabel">{item.sublabel}</span>
              </div>
            </button>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <div className="tech-badges">
          <span className="tech-badge ssl">SSL</span>
          <span className="tech-badge al">AL</span>
          <span className="tech-badge defer">DEFER</span>
        </div>
        <button className="settings-btn">
          <Settings size={18} />
          Settings
        </button>
      </div>
    </div>
  );
}

export default Sidebar;
