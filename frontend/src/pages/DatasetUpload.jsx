import React, { useState, useCallback, useRef } from 'react';
import {
  Upload, FileSpreadsheet, CheckCircle2, AlertCircle,
  Loader2, X, ArrowRight, Info, Download
} from 'lucide-react';
import { createSession, saveUploadRecord, updateSession } from '../services/firebaseService';
import './DatasetUpload.css';

const API_BASE_URL = (process.env.REACT_APP_API_URL || 'http://localhost:8001').trim();

function DatasetUpload({ user, onUploadComplete }) {
  const [files, setFiles] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [sessionId, setSessionId] = useState(null);
  const fileInputRef = useRef(null);

  // Drag & Drop
  const handleDragOver = useCallback((e) => {
    e.preventDefault();
    e.currentTarget.classList.add('dropzone--active');
  }, []);

  const handleDragLeave = useCallback((e) => {
    e.preventDefault();
    e.currentTarget.classList.remove('dropzone--active');
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    e.currentTarget.classList.remove('dropzone--active');
    const droppedFiles = Array.from(e.dataTransfer.files).filter(
      (f) => f.name.endsWith('.csv') || f.name.endsWith('.dataset')
    );
    if (droppedFiles.length === 0) {
      setError('Only CSV or .dataset files are allowed.');
      return;
    }
    setFiles((prev) => [...prev, ...droppedFiles]);
    setError('');
  }, []);

  const handleFileSelect = (e) => {
    const selected = Array.from(e.target.files);
    setFiles((prev) => [...prev, ...selected]);
    setError('');
  };

  const removeFile = (idx) => {
    setFiles((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleUpload = async () => {
    if (files.length === 0) {
      setError('Please add at least one dataset file.');
      return;
    }
    setUploading(true);
    setError('');
    setUploadProgress(0);

    try {
      // 1. Create a session in Firestore
      const newSessionId = await createSession(user.uid);
      setSessionId(newSessionId);

      // 2. Upload files to backend for processing
      const formData = new FormData();
      files.forEach((f) => formData.append('files', f));

      const progressInterval = setInterval(() => {
        setUploadProgress((p) => Math.min(p + 8, 90));
      }, 300);

      const res = await fetch(`${API_BASE_URL}/api/upload-files`, {
        method: 'POST',
        headers: { 'X-Admin-Key': process.env.REACT_APP_ADMIN_KEY || 'admin' },
        body: formData,
      });

      clearInterval(progressInterval);
      setUploadProgress(95);

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Upload failed (${res.status})`);
      }

      const data = await res.json();

      // 3. Save upload record to Firestore
      const uploadId = await saveUploadRecord({
        sessionId: newSessionId,
        adminUid: user.uid,
        adminEmail: user.email,
        filesProcessed: data.files_processed,
        message: data.message,
        outputs: data.outputs || [],
      });

      // 4. Link upload to session
      await updateSession(newSessionId, {
        uploadId,
        status: 'uploaded',
      });

      setUploadProgress(100);
      setResult(data);
    } catch (err) {
      setError(err.message || 'Upload failed. Make sure the backend is running.');
    } finally {
      setUploading(false);
    }
  };

  const formatSize = (bytes) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  // After successful upload
  if (result) {
    return (
      <div className="upload-page">
        <header className="upload-header">
          <h1 className="page-title">Upload Complete</h1>
          <p className="page-subtitle">Your datasets have been processed</p>
        </header>

        <div className="upload-success-card">
          <div className="success-icon-ring">
            <CheckCircle2 size={40} />
          </div>
          <h2>{result.files_processed} file{result.files_processed > 1 ? 's' : ''} processed</h2>
          <p className="success-message">{result.message}</p>
          <p className="success-firebase-note">✓ Upload record saved to Firebase</p>

          <div className="upload-results-list">
            {(result.outputs || []).map((out, i) => (
              <div className="upload-result-item" key={i}>
                <FileSpreadsheet size={20} />
                <div className="result-item-info">
                  <span className="result-filename">{out.source_file || out.filename}</span>
                  <span className="result-detail">{out.rows_saved} rows saved → {out.saved_file || out.filename}</span>
                </div>
                <div className="result-balance-info">
                  <a 
                    href={`${API_BASE_URL}/api/download-balanced/${encodeURIComponent(out.saved_file || out.filename)}`}
                    download
                    className="badge badge--info"
                    style={{ cursor: 'pointer', textDecoration: 'none', display: 'inline-flex', alignItems: 'center', gap: '4px', marginLeft: 'auto' }}
                  >
                    <Download size={12} /> Download CSV
                  </a>
                </div>
              </div>
            ))}
          </div>

          <button className="btn-primary" onClick={() => onUploadComplete(result, sessionId)}>
            Continue to Predictions <ArrowRight size={16} />
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="upload-page">
      <header className="upload-header">
        <h1 className="page-title">Upload Dataset</h1>
        <p className="page-subtitle">
          Upload labeled or unlabeled CSV datasets for prediction processing
        </p>
      </header>

      {/* Info banner */}
      <div className="info-banner">
        <Info size={18} />
        <div>
          <strong>Accepted formats:</strong> CSV files with <code>code</code> and <code>label</code> columns, or <code>.dataset</code> files.
          Uploaded datasets are processed and stored without upload-time balancing.
          All upload records are saved to <strong>Firebase Firestore</strong>.
        </div>
      </div>

      {/* Dropzone */}
      <div
        className="dropzone"
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,.dataset"
          multiple
          hidden
          onChange={handleFileSelect}
        />
        <div className="dropzone-icon">
          <Upload size={32} />
        </div>
        <p className="dropzone-text">
          Drag & drop your dataset files here, or <span className="dropzone-link">browse</span>
        </p>
        <p className="dropzone-hint">CSV or .dataset · Max 50 MB per file</p>
      </div>

      {/* File list */}
      {files.length > 0 && (
        <div className="file-list">
          {files.map((f, i) => (
            <div className="file-item" key={i}>
              <FileSpreadsheet size={18} className="file-icon" />
              <div className="file-info">
                <span className="file-name">{f.name}</span>
                <span className="file-size">{formatSize(f.size)}</span>
              </div>
              <button className="file-remove" onClick={() => removeFile(i)} title="Remove">
                <X size={16} />
              </button>
            </div>
          ))}
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="upload-error">
          <AlertCircle size={16} /> {error}
        </div>
      )}

      {/* Upload progress */}
      {uploading && (
        <div className="progress-bar-container">
          <div className="progress-bar" style={{ width: `${uploadProgress}%` }} />
          <span className="progress-label">{uploadProgress}%</span>
        </div>
      )}

      {/* Upload button */}
      <button
        className="btn-primary upload-btn"
        disabled={files.length === 0 || uploading}
        onClick={handleUpload}
      >
        {uploading ? (
          <>
            <Loader2 size={18} className="spin" /> Uploading & Processing…
          </>
        ) : (
          <>
            <Upload size={18} /> Upload & Process
          </>
        )}
      </button>
    </div>
  );
}

export default DatasetUpload;
