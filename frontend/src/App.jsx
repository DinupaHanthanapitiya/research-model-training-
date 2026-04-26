import React, { useState, useCallback, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Dashboard from './pages/Dashboard';
import DatasetUpload from './pages/DatasetUpload';
import Predictions from './pages/Predictions';
import Summary from './pages/Summary';
import { Shield, AlertCircle, Loader2 } from 'lucide-react';
import { loginAdmin, logoutAdmin, onAuthChange, createAdmin } from './firebase';
import './App.css';

function App() {
  // Auth state
  const [user, setUser] = useState(null);         // Firebase user object
  const [authLoading, setAuthLoading] = useState(true);  // waiting for auth check
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [loginError, setLoginError] = useState('');
  const [loginLoading, setLoginLoading] = useState(false);

  // Navigation
  const [currentPage, setCurrentPage] = useState('dashboard');

  // Shared data between pages
  const [uploadResults, setUploadResults] = useState(null);
  const [predictionResults, setPredictionResults] = useState(null);
  const [currentSessionId, setCurrentSessionId] = useState(null);
  
  // Background processing states
  const [globalAnalyzing, setGlobalAnalyzing] = useState(false);
  const [globalProgress, setGlobalProgress] = useState({ done: 0, total: 0 });

  // Listen for auth state changes (persists across refreshes)
  useEffect(() => {
    const unsubscribe = onAuthChange((firebaseUser) => {
      setUser(firebaseUser);
      setAuthLoading(false);
    });
    return () => unsubscribe();
  }, []);

  // Firebase Auth login
  const handleLogin = useCallback(async (e) => {
    e.preventDefault();
    if (!username.trim() || !password.trim()) {
      setLoginError('Please enter both username and password.');
      return;
    }

    setLoginLoading(true);
    setLoginError('');

    // Firebase Auth requires email, so we emulate one behind the scenes
    // so the user can just type "sysadmin"
    const formattedEmail = username.trim().includes('@') 
      ? username.trim() 
      : `${username.trim()}@assbert.admin`;

    try {
      await loginAdmin(formattedEmail, password.trim());
      // onAuthChange will update `user`
    } catch (err) {
      const code = err.code || '';
      if (code.includes('user-not-found') || code.includes('invalid-credential')) {
        // If the system admin account does not exist yet (first-time run), automatically create it
        if (username.trim().toLowerCase() === 'sysadmin') {
          try {
            await createAdmin(formattedEmail, password.trim());
          } catch (createErr) {
            setLoginError('System admin creation failed: ' + createErr.message);
          }
        } else {
          setLoginError('Invalid username or password.');
        }
      } else if (code.includes('wrong-password')) {
        setLoginError('Invalid password. Please try again.');
      } else if (code.includes('too-many-requests')) {
        setLoginError('Too many attempts. Please try again later.');
      } else {
        setLoginError(err.message || 'Login failed.');
      }
    } finally {
      setLoginLoading(false);
    }
  }, [username, password]);

  // Logout
  const handleLogout = useCallback(async () => {
    await logoutAdmin();
    setUser(null);
    setCurrentPage('dashboard');
    setUploadResults(null);
    setPredictionResults(null);
    setCurrentSessionId(null);
  }, []);

  // ─── Loading state while Firebase checks auth ───
  if (authLoading) {
    return (
      <div className="login-screen">
        <div className="login-card" style={{ textAlign: 'center' }}>
          <Loader2 size={36} className="spin" style={{ color: 'var(--accent-primary-light)', margin: '0 auto 1rem' }} />
          <p style={{ color: 'var(--text-muted)' }}>Checking authentication…</p>
        </div>
      </div>
    );
  }

  // ─── Login Gate ───
  if (!user) {
    return (
      <div className="login-screen">
        <form className="login-card" onSubmit={handleLogin}>
          <div className="login-brand">
            <div className="login-logo-icon">
              <Shield size={32} />
            </div>
            <h1>Admin Access</h1>
            <p>Smart Contract Vulnerability Detection System</p>
          </div>

          {loginError && (
            <div className="login-error">
              <AlertCircle size={16} />
              {loginError}
            </div>
          )}

          <div className="login-field">
            <label htmlFor="admin-username">Username</label>
            <input
              id="admin-username"
              type="text"
              placeholder="sysadmin"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoFocus
            />
          </div>

          <div className="login-field">
            <label htmlFor="admin-password">Password</label>
            <input
              id="admin-password"
              type="password"
              placeholder="Enter your password…"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </div>

          <button
            className="login-btn"
            type="submit"
            disabled={loginLoading}
          >
            {loginLoading ? 'Signing in…' : 'Sign In'}
          </button>

          <p className="login-hint">
            Only authorized system admins can access this dashboard.
            If this is the first deployment, the sysadmin account will be created automatically.
          </p>
        </form>
      </div>
    );
  }

  // ─── Authenticated Shell ───
  return (
    <div className="app-container">
      <Sidebar
        currentPage={currentPage}
        onPageChange={setCurrentPage}
        onLogout={handleLogout}
        userEmail={user.email?.replace('@assbert.admin', '')}
      />
      <div className="main-content">
        <div style={{ display: currentPage === 'dashboard' ? 'block' : 'none' }}>
           <Dashboard user={user} />
        </div>
        
        <div style={{ display: currentPage === 'upload' ? 'block' : 'none' }}>
           <DatasetUpload
            user={user}
            onUploadComplete={(result, sessionId) => {
              setUploadResults(result);
              setCurrentSessionId(sessionId);
              setCurrentPage('predictions');
            }}
          />
        </div>
        
        <div style={{ display: currentPage === 'predictions' ? 'block' : 'none' }}>
           <Predictions
            user={user}
            uploadResults={uploadResults}
            sessionId={currentSessionId}
            onSessionCreated={(id) => setCurrentSessionId(id)}
            onPredictionsReady={(results) => {
              setPredictionResults(results);
            }}
            goToSummary={() => setCurrentPage('summary')}
            setGlobalAnalyzing={setGlobalAnalyzing}
            setGlobalProgress={setGlobalProgress}
          />
        </div>

        <div style={{ display: currentPage === 'summary' ? 'block' : 'none' }}>
           <Summary
            user={user}
            predictionResults={predictionResults}
            uploadResults={uploadResults}
            sessionId={currentSessionId}
          />
        </div>
      </div>
      
      {/* Global Background Progress Indicator */}
      {globalAnalyzing && currentPage !== 'predictions' && (
        <div style={{
          position: 'fixed',
          bottom: '24px',
          right: '24px',
          background: 'var(--bg-card)',
          border: '1px solid var(--border-light)',
          padding: '16px 24px',
          borderRadius: '12px',
          boxShadow: '0 8px 32px rgba(0,0,0,0.4)',
          display: 'flex',
          flexDirection: 'column',
          gap: '8px',
          zIndex: 9999,
          maxWidth: '300px'
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <Loader2 size={18} className="spin" style={{ color: 'var(--accent-primary)' }} />
            <span style={{ fontWeight: 600, fontSize: '0.9rem' }}>Background Processing...</span>
          </div>
          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
             Analyzing dataset chunk {globalProgress.done}/{globalProgress.total}
          </div>
          <div style={{ width: '100%', height: '4px', background: 'var(--bg-darker)', borderRadius: '4px', overflow: 'hidden', marginTop: '4px' }}>
             <div style={{ width: `${(globalProgress.done / Math.max(1, globalProgress.total)) * 100}%`, height: '100%', background: 'var(--accent-primary)', transition: 'width 0.2s' }} />
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
