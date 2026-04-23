
import React from 'react';
import '../styles/home.css';
import { Link } from 'react-router-dom';

function Home() {
  return (
    <div className="home-page">
      {/* Hero Section */}
      <div className="home-hero">
        <div className="">
          <div className="hero-box">
            <span className="hero-badge">⚛️ Ignite Quantum Lab</span>
            <h1 className="gradient-text">QVision</h1>
            <p className="hero-description">
              Welcome to the Ignite Quantum Lab — where Quantum Machine Learning meets Classical Neural Networks.
              Compare their performance side-by-side across three real-world challenges.
            </p>
            <div className="hero-buttons">
              <Link to="/arena" className="btn btn-primary btn-large">
                ⚔️ Battle Arena
              </Link>
              <Link to="/catdog-predict" className="btn btn-large btn-catdog">
                🐾 Cat vs Dog
              </Link>
              <Link to="/face-register" className="btn btn-large btn-face">
                👤 Face Recognition
              </Link>
            </div>
          </div>
        </div>
      </div>

      {/* Feature Cards - What's Inside */}
      <div className="features-section">
        <h2 className="section-title"> What's Inside the Lab</h2>
        <div className="features-grid">
          
          {/* Battle Arena Card */}
          <div className="feature-card">
            <div className="feature-icon">⚛️ vs 💻</div>
            <h3>Battle Arena</h3>
            <div className="feature-badge quantum-badge">Quantum vs Classical</div>
            <p className="feature-description">
              Draw a digit (0-9) on the canvas and watch <strong>Hybrid QCNN</strong> and 
              <strong> Classical CNN</strong> compete in real-time. See which model identifies 
              your digit faster and more accurately.
            </p>
            <div className="feature-details">
              <span className="detail-tag">🎨 Draw digits</span>
              <span className="detail-tag">⚡ Real-time comparison</span>
              <span className="detail-tag">📊 Confidence scores</span>
            </div>
            <Link to="/arena" className="feature-link">Enter Arena →</Link>
          </div>

          {/* Cat vs Dog Card */}
          <div className="feature-card">
            <div className="feature-icon">🐱 vs 🐶</div>
            <h3>Cat vs Dog Classifier</h3>
            <div className="feature-badge catdog-badge">Image Classification</div>
            <p className="feature-description">
              Upload any photo of a cat or dog. Both models will analyze it simultaneously 
              and tell you which pet it is — with confidence scores and inference times.
            </p>
            <div className="feature-details">
              <span className="detail-tag">📸 Upload images</span>
              <span className="detail-tag">🔄 Side-by-side results</span>
              <span className="detail-tag">📈 Training page available</span>
            </div>
            <Link to="/catdog-predict" className="feature-link">Try Classifier →</Link>
          </div>

          {/* Face Recognition Card */}
          <div className="feature-card">
            <div className="feature-icon">👤🔍</div>
            <h3>Face Recognition</h3>
            <div className="feature-badge face-badge">Identity Verification</div>
            <p className="feature-description">
              Upload a photo or use your camera to identify registered individuals. 
              Compare how QCNN and CNN perform on face recognition tasks with per-person 
              confidence scoring.
            </p>
            <div className="feature-details">
              <span className="detail-tag">📷 Camera capture</span>
              <span className="detail-tag">🖼️ Image upload</span>
              <span className="detail-tag">👥 Person scores</span>
            </div>
            <Link to="/face-register" className="feature-link">Start Recognition →</Link>
          </div>
        </div>
      </div>

      {/* How It Works Section */}
      <div className="how-it-works">
        <h2 className="section-title"> How It Works</h2>
        <div className="workflow">
          <div className="workflow-step">
            <div className="step-number">1</div>
            <div className="step-icon">🎯</div>
            <h4>Choose Your Challenge</h4>
            <p>Digits, Pets, or Faces — pick what you want to test</p>
          </div>
          <div className="workflow-arrow">→</div>
          <div className="workflow-step">
            <div className="step-number">2</div>
            <div className="step-icon">📤</div>
            <h4>Provide Input</h4>
            <p>Draw, upload, or use camera for real-time input</p>
          </div>
          <div className="workflow-arrow">→</div>
          <div className="workflow-step">
            <div className="step-number">3</div>
            <div className="step-icon">⚛️💻</div>
            <h4>Both Models Analyze</h4>
            <p>QCNN and CNN process your input simultaneously</p>
          </div>
          <div className="workflow-arrow">→</div>
          <div className="workflow-step">
            <div className="step-number">4</div>
            <div className="step-icon">📊</div>
            <h4>Compare Results</h4>
            <p>See predictions, confidence scores, and speed winners</p>
          </div>
        </div>
      </div>

      {/* Model Comparison Section */}
      <div className="models-info">
        <h2 className="section-title"> The Competitors</h2>
        <div className="models-grid">
          <div className="model-card quantum">
            <div className="model-icon">⚛️</div>
            <h3>Hybrid QCNN</h3>
            <p className="model-desc">Quantum-Classical hybrid neural network leveraging quantum circuits for enhanced feature extraction</p>
            <div className="model-stats">
              <span>✨ Quantum advantage</span>
              <span>🔬 Variational circuits</span>
              <span>⚡ Lower parameter count</span>
            </div>
          </div>
          <div className="model-card classical">
            <div className="model-icon">💻</div>
            <h3>Classical CNN</h3>
            <p className="model-desc">Traditional convolutional neural network — proven architecture for computer vision tasks</p>
            <div className="model-stats">
              <span>🏛️ Well-established</span>
              <span>📈 High accuracy</span>
              <span>⚡ Optimized inference</span>
            </div>
          </div>
        </div>
      </div>

      {/* Quick Start Guide */}
      <div className="quick-start">
        <h2 className="section-title"> Quick Start Guide</h2>
        <div className="tips-container">
          
          <div className="tip-card">
            <span className="tip-icon">🐱🐶</span>
            <h4>Cat/Dog Training</h4>
            <p>Visit the <strong>Cat/Dog Training</strong> page first to train models for best results</p>
          </div>
          <div className="tip-card">
            <span className="tip-icon">👤</span>
            <h4>Face Registration</h4>
            <p>Register faces first via the <strong>Face Register</strong> page before recognition</p>
          </div>
          <div className="tip-card">
            <span className="tip-icon">🎨</span>
            <h4>Best Drawing</h4>
            <p>Draw thick, centered digits in white for best MNIST recognition</p>
          </div>
        </div>
      </div>

  
    </div>
  );
}

export default Home;