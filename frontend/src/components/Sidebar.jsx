import React, { useState } from 'react';
import {
  LayoutDashboard,
  Upload,
  BrainCircuit,
  FileBarChart,
  LogOut,
  ChevronLeft,
  ChevronRight,
  Shield,
  User,
} from 'lucide-react';
import './Sidebar.css';

const NAV_ITEMS = [
  { key: 'dashboard',   label: 'Dashboard',    icon: LayoutDashboard },
  { key: 'upload',      label: 'Upload Data',  icon: Upload },
  { key: 'predictions', label: 'Predictions',  icon: BrainCircuit },
  { key: 'summary',     label: 'Summary',      icon: FileBarChart },
];

function Sidebar({ currentPage, onPageChange, onLogout, userEmail }) {
  const [collapsed, setCollapsed] = useState(false);

  return (
    <aside className={`sidebar ${collapsed ? 'sidebar--collapsed' : ''}`}>
      {/* Brand */}
      <div className="sidebar-brand">
        <div className="sidebar-logo">
          <Shield size={collapsed ? 22 : 24} />
        </div>
        {!collapsed && (
          <div className="sidebar-brand-text">
            <span className="sidebar-title">ASSBert</span>
            <span className="sidebar-subtitle">Admin Panel</span>
          </div>
        )}
      </div>

      {/* Navigation */}
      <nav className="sidebar-nav">
        {NAV_ITEMS.map(({ key, label, icon: Icon }) => (
          <button
            key={key}
            className={`sidebar-link ${currentPage === key ? 'sidebar-link--active' : ''}`}
            onClick={() => onPageChange(key)}
            title={label}
          >
            <Icon size={20} />
            {!collapsed && <span>{label}</span>}
            {currentPage === key && <div className="sidebar-active-indicator" />}
          </button>
        ))}
      </nav>

      {/* Footer */}
      <div className="sidebar-footer">
        {/* Admin badge */}
        {userEmail && !collapsed && (
          <div className="sidebar-user-badge">
            <User size={14} />
            <span className="sidebar-user-email">{userEmail}</span>
          </div>
        )}

        <button
          className="sidebar-link sidebar-link--danger"
          onClick={onLogout}
          title="Sign Out"
        >
          <LogOut size={20} />
          {!collapsed && <span>Sign Out</span>}
        </button>

        <button
          className="sidebar-collapse-btn"
          onClick={() => setCollapsed((c) => !c)}
          title={collapsed ? 'Expand' : 'Collapse'}
        >
          {collapsed ? <ChevronRight size={18} /> : <ChevronLeft size={18} />}
        </button>
      </div>
    </aside>
  );
}

export default Sidebar;
