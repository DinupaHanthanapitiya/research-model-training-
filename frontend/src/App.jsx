import React, { useState } from 'react';
import Sidebar from './components/Sidebar';
import Dashboard from './pages/Dashboard';
import AnalyzeContract from './pages/AnalyzeContract';
import ModelInfo from './pages/ModelInfo';
import TrimodalTriage from './pages/TrimodalTriage';
import Features from './pages/Features';
import History from './pages/History';
import './App.css';

function App() {
  const [currentPage, setCurrentPage] = useState('analyze');

  const renderPage = () => {
    switch (currentPage) {
      case 'dashboard':
        return <Dashboard />;
      case 'analyze':
        return <AnalyzeContract />;
      case 'trimodal':
        return <TrimodalTriage />;
      case 'model-info':
        return <ModelInfo />;
      case 'features':
        return <Features />;
      case 'history':
        return <History />;
      default:
        return <AnalyzeContract />;
    }
  };

  return (
    <div className="app-container">
      <Sidebar currentPage={currentPage} onPageChange={setCurrentPage} />
      <div className="main-content">
        {renderPage()}
      </div>
    </div>
  );
}

export default App;
