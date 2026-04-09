import React from 'react';
import { Layers, Target, Cpu, Zap, Brain, Activity } from 'lucide-react';
import './PageStyle.css';

function Features() {
  const components = [
    {
      name: 'Base Encoder',
      description: 'RoBERTa-based transformer (microsoft/codebert-base)',
      specs: ['768 hidden dimensions', '12 attention layers', '12 attention heads'],
      icon: Layers
    },
    {
      name: 'Multi-head Attention Pooling',
      description: 'Aggregates information from entire sequence using attention mechanism',
      specs: ['8 attention heads', 'Query/Key/Value projections', 'Weighted token aggregation'],
      icon: Target
    },
    {
      name: 'Classification Head',
      description: 'Two-layer MLP with dropout for vulnerability prediction',
      specs: ['768 → 256 → 4 neurons', '0.3 dropout rate', 'ReLU activation'],
      icon: Cpu
    },
    {
      name: 'Temperature Scaling',
      description: 'Calibrated softmax for accurate confidence estimation',
      specs: ['Learnable temperature parameter', 'Better tri-modal routing', 'Calibrated probabilities'],
      icon: Zap
    },
    {
      name: 'Consistency Regularization',
      description: 'Semi-supervised learning component for unlabeled data',
      specs: ['KL divergence loss', 'Augmentation invariance', 'Pseudo-label filtering'],
      icon: Brain
    },
    {
      name: 'Active Learning Module',
      description: 'Uncertainty sampling for efficient labeling',
      specs: ['Entropy-based selection', 'Margin sampling', 'Query-by-committee'],
      icon: Activity
    }
  ];

  return (
    <div className="page-container">
      <h1>ASSBert Architecture</h1>
      <p className="subtitle">Attention-based Semi-Supervised BERT components</p>

      <div className="features-container">
        <div className="feature-grid">
          {components.map((component, idx) => {
            const Icon = component.icon;
            return (
              <div key={idx} className="feature-card">
                <div className="feature-header">
                  <Icon size={24} />
                  <h3>{component.name}</h3>
                </div>
                <p className="feature-description">{component.description}</p>
                <ul className="feature-specs">
                  {component.specs.map((spec, i) => (
                    <li key={i}>{spec}</li>
                  ))}
                </ul>
              </div>
            );
          })}
        </div>
      </div>

      <div className="feature-stats">
        <p><strong>Total Parameters:</strong> ~125M</p>
        <p><strong>Max Sequence Length:</strong> 512 tokens</p>
        <p><strong>Vulnerability Classes:</strong> 4</p>
      </div>
    </div>
  );
}

export default Features;
