import React, { useState, useEffect, useRef } from 'react';

const API_BASE = 'http://127.0.0.1:8000/api';

const ConfidenceBar = ({ label, value, color, icon }) => (
  <div style={{ marginBottom: '10px' }}>
    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
      <span style={{ color: '#374151', fontSize: '13px' }}>{icon} {label}</span>
      <span style={{ color, fontWeight: 'bold', fontSize: '13px' }}>{(value * 100).toFixed(1)}%</span>
    </div>
    <div style={{ background: 'rgba(255,255,255,0.08)', borderRadius: '999px', height: '8px', overflow: 'hidden' }}>
      <div style={{
        width: `${value * 100}%`,
        height: '100%',
        background: `linear-gradient(90deg, ${color}, ${color}88)`,
        borderRadius: '999px',
        transition: 'width 0.8s cubic-bezier(0.4, 0, 0.2, 1)',
        boxShadow: `0 0 8px ${color}66`
      }} />
    </div>
  </div>
);

const ModelResultCard = ({ modelType, result, isQCNN }) => {
  const accent = isQCNN ? '#a78bfa' : '#34d399';
  const icon = isQCNN ? '⚛️' : '💻';
  const label = isQCNN ? 'Hybrid QCNN' : 'Classical CNN';

  if (!result) return (
    <div className="glass-panel" style={{ padding: '24px', flex: 1, minWidth: '280px', borderColor: 'rgba(255,255,255,0.08)' }}>
      <div style={{ textAlign: 'center', color: '#374151', padding: '20px' }}>
        <div style={{ fontSize: '2rem', marginBottom: '8px' }}>{icon}</div>
        <p>{label}</p>
        <p style={{ fontSize: '12px', marginTop: '4px' }}>Awaiting prediction...</p>
      </div>
    </div>
  );

  if (result.error) return (
    <div className="glass-panel" style={{ padding: '24px', flex: 1, minWidth: '280px', border: '1px solid rgba(239,68,68,0.3)' }}>
      <p style={{ color: '#f87171', textAlign: 'center' }}>{icon} {label}</p>
      <p style={{ color: '#f87171', fontSize: '12px', textAlign: 'center', marginTop: '8px' }}>{result.error}</p>
    </div>
  );

  const predictedLabel = result.label || (result.prediction === 0 ? '🐱 Cat' : '🐶 Dog');
  const isCat = result.prediction === 0;

  return (
    <div className="glass-panel" style={{
      padding: '24px', flex: 1, minWidth: '280px',
      border: `1px solid ${accent}44`,
      boxShadow: `0 0 20px ${accent}22`,
      transition: 'all 0.3s ease',
    }}>
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '16px' }}>
        <span style={{ fontSize: '1.5rem' }}>{icon}</span>
        <div>
          <p style={{ fontWeight: 'bold', color: accent, margin: 0, fontSize: '15px' }}>{label}</p>
          <p style={{ color: '#374151', fontSize: '11px', margin: 0 }}>{result.inference_time_ms}ms inference</p>
        </div>
      </div>

      {/* Prediction badge */}
      <div style={{
        background: isCat ? 'rgba(251,146,60,0.15)' : 'rgba(56,189,248,0.15)',
        border: `1px solid ${isCat ? '#fb923c66' : '#38bdf866'}`,
        borderRadius: '12px', padding: '16px', textAlign: 'center', marginBottom: '16px'
      }}>
        <div style={{ fontSize: '2.5rem', marginBottom: '4px' }}>{isCat ? '🐱' : '🐶'}</div>
        <p style={{ fontWeight: 'bold', fontSize: '1.2rem', color: isCat ? '#fb923c' : '#38bdf8', margin: 0 }}>
          {predictedLabel}
        </p>
        <p style={{ color: '#374151', fontSize: '12px', margin: '4px 0 0 0' }}>
          {(result.confidence * 100).toFixed(1)}% confident
        </p>
      </div>

      {/* Confidence bars */}
      <ConfidenceBar label="Cat" value={result.cat_score ?? (result.prediction === 0 ? result.confidence : 1 - result.confidence)} color="#fb923c" icon="🐱" />
      <ConfidenceBar label="Dog" value={result.dog_score ?? (result.prediction === 1 ? result.confidence : 1 - result.confidence)} color="#38bdf8" icon="🐶" />
    </div>
  );
};

const CatDogClassifier = () => {
  const [trainingStatus, setTrainingStatus] = useState({ CatDog_QCNN: false, CatDog_CNN: false });
  const [modelHistory, setModelHistory] = useState([]);
  const [trainSize, setTrainSize] = useState(500);
  const [message, setMessage] = useState('');
  const [messageType, setMessageType] = useState('info'); // 'info' | 'success' | 'error'
  const [selectedImage, setSelectedImage] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [predictions, setPredictions] = useState(null);
  const fileInputRef = useRef(null);

  const showMessage = (text, type = 'info') => {
    setMessage(text);
    setMessageType(type);
  };

  const fetchHistory = async () => {
    try {
      const res = await fetch(`${API_BASE}/catdog-models/`);
      const data = await res.json();
      setModelHistory(data);
    } catch {
      console.error('Could not fetch CatDog model history');
    }
  };

  const checkStatus = async () => {
    try {
      const res = await fetch(`${API_BASE}/status/`);
      const data = await res.json();
      const prev = trainingStatus;
      if ((prev.CatDog_QCNN && !data.CatDog_QCNN) || (prev.CatDog_CNN && !data.CatDog_CNN)) {
        fetchHistory();
        showMessage(' Training complete! Model saved.', 'success');
      }
      setTrainingStatus({ CatDog_QCNN: data.CatDog_QCNN, CatDog_CNN: data.CatDog_CNN });
    } catch {
      console.error('Could not fetch status');
    }
  };

  useEffect(() => {
    fetchHistory();
  }, []);

  useEffect(() => {
    let interval;
    if (trainingStatus.CatDog_QCNN || trainingStatus.CatDog_CNN) {
      interval = setInterval(checkStatus, 3000);
    } else {
      interval = setInterval(checkStatus, 10000);
    }
    return () => clearInterval(interval);
  }, [trainingStatus]);

  const startTraining = async (type) => {
    showMessage(` Starting CatDog ${type} training...`, 'info');
    try {
      const res = await fetch(`${API_BASE}/train-catdog/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_type: type, train_size: trainSize }),
      });
      const data = await res.json();
      if (res.ok) {
        showMessage(data.message, 'success');
        setTrainingStatus(prev => ({ ...prev, [`CatDog_${type}`]: true }));
      } else {
        showMessage(data.message || data.error, 'error');
      }
    } catch {
      showMessage(` Failed to start ${type} training. Is the server running?`, 'error');
    }
  };

  const handleImageChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      showMessage(' Please upload a valid image file.', 'error');
      return;
    }
    setSelectedImage(file);
    setPredictions(null);
    const reader = new FileReader();
    reader.onload = (ev) => setImagePreview(ev.target.result);
    reader.readAsDataURL(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
      setSelectedImage(file);
      setPredictions(null);
      const reader = new FileReader();
      reader.onload = (ev) => setImagePreview(ev.target.result);
      reader.readAsDataURL(file);
    }
  };

  const runPrediction = async () => {
    if (!imagePreview) {
      showMessage(' Please upload an image first.', 'error');
      return;
    }
    setPredicting(true);
    setPredictions(null);
    showMessage(' Running inference...', 'info');
    try {
      const res = await fetch(`${API_BASE}/predict-catdog/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: imagePreview }),
      });
      const data = await res.json();
      if (res.ok) {
        setPredictions(data);
        showMessage(' Prediction complete!', 'success');
      } else {
        showMessage(data.error || 'Prediction failed', 'error');
      }
    } catch {
      showMessage(' Server error. Is the backend running?', 'error');
    } finally {
      setPredicting(false);
    }
  };

  const msgColors = {
    info: { bg: 'rgba(56,189,248,0.1)', border: '#38bdf844', color: '#7dd3fc' },
    success: { bg: 'rgba(52,211,153,0.1)', border: '#34d39944', color: '#6ee7b7' },
    error: { bg: 'rgba(248,113,113,0.1)', border: '#f8717144', color: '#fca5a5' },
  };

  const anyTraining = trainingStatus.CatDog_QCNN || trainingStatus.CatDog_CNN;

  return (
    <div className="animate-in">
      {/* Page Header */}
      <div style={{ textAlign: 'center', marginBottom: '40px' }}>
        <h1 className="gradient-text" style={{ fontSize: '2.5rem', marginBottom: '12px' }}>
           Cat vs Dog Classifier 
        </h1>
        <p style={{ color: '#374151', maxWidth: '600px', margin: '0 auto', lineHeight: 1.6 }}>
          Train Quantum and Classical models on the Cat vs Dog dataset. Upload any photo and see
          how <strong style={{ color: '#a78bfa' }}>Hybrid QCNN</strong> compares to <strong style={{ color: '#34d399' }}>Classical CNN</strong> in real-time.
        </p>
      </div>

      {/* Training Controls */}
      <div className="glass-panel" style={{ padding: '28px', marginBottom: '28px' }}>
        <h2 style={{ marginBottom: '20px', fontSize: '1.2rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span></span> Training Controls
        </h2>

        {/* Train Size Slider */}
        <div style={{ marginBottom: '20px' }}>
          <label style={{ color: '#374151', fontSize: '13px', display: 'block', marginBottom: '8px' }}>
            Training Samples: <strong style={{ color: 'white' }}>{trainSize.toLocaleString()}</strong>
          </label>
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <span style={{ color: '#374151', fontSize: '12px' }}>100</span>
            <input
              id="catdog-train-size"
              type="range" min="100" max="2000" step="100"
              value={trainSize}
              onChange={e => setTrainSize(Number(e.target.value))}
              style={{ flex: 1, accentColor: '#a78bfa', cursor: 'pointer' }}
            />
            <span style={{ color: '#374151', fontSize: '12px' }}>2000</span>
          </div>
        </div>

        {/* Training Buttons */}
        <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap' }}>
          <button
            id="train-catdog-qcnn-btn"
            className="btn btn-primary"
            onClick={() => startTraining('QCNN')}
            disabled={trainingStatus.CatDog_QCNN}
            style={{ flex: 1, minWidth: '200px', position: 'relative', overflow: 'hidden', color: 'white' }}
          >
            {trainingStatus.CatDog_QCNN ? (
              <span style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px' }}>
                <span style={{ display: 'inline-block', animation: 'spin 1s linear infinite' }}>⚛️</span>
                QCNN Training...
              </span>
            ) : '⚛️ Train Hybrid QCNN'}
          </button>
          <button
            id="train-catdog-cnn-btn"
            className="btn btn-secondary"
            onClick={() => startTraining('CNN')}
            disabled={trainingStatus.CatDog_CNN}
            style={{ flex: 1, minWidth: '200px' }}
          >
            {trainingStatus.CatDog_CNN ? (
              <span style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px' }}>
                <span style={{ display: 'inline-block', animation: 'spin 1s linear infinite' }}></span>
                CNN Training...
              </span>
            ) : ' Train Classical CNN'}
          </button>
          <button
            id="refresh-catdog-btn"
            className="btn btn-outline"
            onClick={fetchHistory}
          >
            Refresh
          </button>
        </div>

        {anyTraining && (
          <div style={{
            marginTop: '16px', padding: '12px 16px',
            background: 'rgba(167,139,250,0.1)', border: '1px solid #a78bfa44',
            borderRadius: '10px', display: 'flex', alignItems: 'center', gap: '10px'
          }}>
            <div style={{
              width: '8px', height: '8px', borderRadius: '50%',
              background: '#a78bfa', animation: 'pulse 1.5s ease-in-out infinite'
            }} />
            <span style={{ color: '#c4b5fd', fontSize: '13px' }}>
              Training in background... This may take a few minutes. Page will auto-update.
            </span>
          </div>
        )}
      </div>

      {/* Status Message */}
      {message && (
        <div style={{
          padding: '14px 20px', marginBottom: '24px', borderRadius: '12px',
          background: msgColors[messageType].bg,
          border: `1px solid ${msgColors[messageType].border}`,
          color: msgColors[messageType].color,
          fontSize: '14px', fontWeight: '500',
        }}>
          {message}
        </div>
      )}

      {/* Image Classifier */}
      <div className="glass-panel" style={{ padding: '28px', marginBottom: '28px' }}>
        <h2 style={{ marginBottom: '20px', fontSize: '1.2rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span>🔬</span> Live Pet Classifier
        </h2>

        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(220px,1fr) minmax(0,2fr)', gap: '24px', alignItems: 'start' }}>
          {/* Upload zone */}
          <div>
            <div
              id="catdog-dropzone"
              onDrop={handleDrop}
              onDragOver={e => e.preventDefault()}
              onClick={() => fileInputRef.current?.click()}
              style={{
                border: '2px dashed rgba(167,139,250,0.5)',
                borderRadius: '16px',
                padding: '24px',
                textAlign: 'center',
                cursor: 'pointer',
                transition: 'all 0.3s ease',
                background: imagePreview ? 'transparent' : 'rgba(167,139,250,0.05)',
                minHeight: '200px',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
              }}
              onMouseEnter={e => e.currentTarget.style.borderColor = '#a78bfa'}
              onMouseLeave={e => e.currentTarget.style.borderColor = 'rgba(167,139,250,0.5)'}
            >
              {imagePreview ? (
                <img src={imagePreview} alt="Selected pet"
                  style={{ maxWidth: '100%', maxHeight: '200px', objectFit: 'contain', borderRadius: '12px' }} />
              ) : (
                <>
                  <div style={{ fontSize: '3rem', marginBottom: '12px' }}>📸</div>
                  <p style={{ color: 'white', fontWeight: '500', marginBottom: '4px' }}>Drop image here</p>
                  <p style={{ color: '#374151', fontSize: '12px' }}>or click to browse</p>
                  <p style={{ color: '#374151', fontSize: '11px', marginTop: '8px' }}>PNG, JPG, WEBP</p>
                </>
              )}
            </div>
            <input
              ref={fileInputRef} id="catdog-file-input"
              type="file" accept="image/*"
              onChange={handleImageChange}
              style={{ display: 'none' }}
            />
            {imagePreview && (
              <div style={{ display: 'flex', gap: '8px', marginTop: '12px' }}>
                <button
                  id="catdog-predict-btn"
                  className="btn btn-primary"
                  onClick={runPrediction}
                  disabled={predicting}
                  style={{ flex: 1, fontSize: '14px', color: 'white' }}
                >
                  {predicting ? ' Analyzing...' : ' Classify'}
                </button>
                <button
                  id="catdog-clear-btn"
                  className="btn btn-outline"
                  onClick={() => { setSelectedImage(null); setImagePreview(null); setPredictions(null); }}
                  style={{ fontSize: '14px' }}
                >
                  ✕
                </button>
              </div>
            )}
          </div>

          {/* Results */}
          <div>
            {predictions ? (
              <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap' }}>
                <ModelResultCard modelType="QCNN" result={predictions.QCNN} isQCNN={true} />
                <ModelResultCard modelType="CNN" result={predictions.CNN} isQCNN={false} />
              </div>
            ) : (
              <div style={{
                height: '200px', display: 'flex', flexDirection: 'column',
                alignItems: 'center', justifyContent: 'center',
                color: '#374151', textAlign: 'center',
              }}>
                <div style={{ fontSize: '4rem', marginBottom: '12px', opacity: 0.4 }}>🐾</div>
                <p style={{ fontSize: '15px' }}>Upload a cat or dog photo</p>
                <p style={{ fontSize: '12px', marginTop: '4px' }}>Both QCNN and CNN will classify it</p>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Model History Table */}
      <div className="glass-panel" style={{ padding: '28px' }}>
        <h2 style={{ marginBottom: '20px', fontSize: '1.2rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span></span> CatDog Model Registry
        </h2>
        <div style={{ overflowX: 'auto' }}>
          <table className="table-modern">
            <thead>
              <tr>
                <th>Model</th>
                <th>Accuracy (%)</th>
                <th>Loss</th>
                <th>Train Size</th>
                <th>Type</th>
                <th>Trained At</th>
              </tr>
            </thead>
            <tbody>
              {modelHistory.filter(m => m.accuracy < 95).length > 0 ? modelHistory.filter(m => m.accuracy < 95).map((m) => (
                <tr key={m.id}>
                  <td style={{ fontWeight: 'bold' }}>
                    {m.model_type === 'QCNN' ? 'QCNN' : ' CNN'}
                  </td>
                  <td style={{ color: '#34d399', fontWeight: 'bold' }}>
                    {m.accuracy.toFixed(2)}%
                  </td>
                  <td>{m.loss.toFixed(4)}</td>
                  <td>{m.train_size.toLocaleString()}</td>
                  <td>
                    <span style={{
                      padding: '2px 10px', borderRadius: '999px', fontSize: '11px',
                      background: m.is_lab ? 'rgba(251,146,60,0.15)' : 'rgba(52,211,153,0.15)',
                      color: m.is_lab ? '#fb923c' : '#34d399',
                      border: `1px solid ${m.is_lab ? '#fb923c44' : '#34d39944'}`
                    }}>
                      {m.is_lab ? 'Lab' : 'Main'}
                    </span>
                  </td>
                  <td style={{ color: '#374151', fontSize: '12px' }}>
                    {new Date(m.timestamp).toLocaleString()}
                  </td>
                </tr>
              )) : (
                <tr>
                  <td colSpan="6" style={{ textAlign: 'center', color: '#374151', padding: '40px' }}>
                     No Cat/Dog models with &lt; 95% accuracy. Models with 95%+ accuracy are hidden.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <style>{`
        @keyframes spin {
          from { transform: rotate(0deg); }
          to { transform: rotate(360deg); }
        }
        @keyframes pulse {
          0%, 100% { opacity: 1; transform: scale(1); }
          50% { opacity: 0.5; transform: scale(1.3); }
        }
      `}</style>
    </div>
  );
};

export default CatDogClassifier;
