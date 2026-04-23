import React, { useState, useRef, useCallback } from 'react';

const API_BASE = 'http://127.0.0.1:8000/api';

// ─── Confidence Bar ─────────────────────────────────────────────────────────────
const ConfidenceBar = ({ label, value, color, icon, isWinner }) => (
  <div style={{ marginBottom: '12px' }}>
    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '5px', alignItems: 'center' }}>
      <span style={{ color: '#374151', fontSize: '13px', display: 'flex', alignItems: 'center', gap: '5px' }}>
        {icon} {label}
        {isWinner && <span style={{ fontSize: '10px', background: `${color}22`, color, padding: '1px 6px', borderRadius: '999px', fontWeight: '700' }}>WINNER</span>}
      </span>
      <span style={{ color, fontWeight: 'bold', fontSize: '14px' }}>{(value * 100).toFixed(1)}%</span>
    </div>
    <div style={{ background: 'rgba(99,102,241,0.07)', borderRadius: '999px', height: '10px', overflow: 'hidden' }}>
      <div style={{
        width: `${value * 100}%`,
        height: '100%',
        background: `linear-gradient(90deg, ${color}, ${color}99)`,
        borderRadius: '999px',
        transition: 'width 1s cubic-bezier(0.4,0,0.2,1)',
        boxShadow: `0 0 10px ${color}55`,
      }} />
    </div>
  </div>
);

// ─── Model Result Card ──────────────────────────────────────────────────────────
const PredictionCard = ({ result, isQCNN }) => {
  const accent = isQCNN ? '#a78bfa' : '#34d399';
  const icon   = isQCNN ? '⚛️' : '💻';
  const label  = isQCNN ? 'Hybrid QCNN' : 'Classical CNN';

  if (!result) return (
    <div className="glass-panel" style={{ padding: '28px', flex: 1, textAlign: 'center' }}>
      <div style={{ fontSize: '2.5rem', marginBottom: '10px', opacity: 0.4 }}>{icon}</div>
      <p style={{ color: accent, fontWeight: '600', margin: '0 0 4px' }}>{label}</p>
      <p style={{ color: '#374151', fontSize: '12px', margin: 0 }}>Awaiting image...</p>
    </div>
  );

  if (result.error) return (
    <div className="glass-panel" style={{ padding: '28px', flex: 1, border: '1px solid #f8717133' }}>
      <p style={{ color: '#f87171', fontWeight: '600', textAlign: 'center', margin: '0 0 8px' }}>{icon} {label}</p>
      <p style={{ color: '#fca5a5', fontSize: '13px', textAlign: 'center', margin: 0, lineHeight: 1.5 }}>
        {result.error}
      </p>
      {result.error.includes('not trained') && (
        <p style={{ color: '#374151', fontSize: '11px', textAlign: 'center', marginTop: '10px' }}>
          Go to <strong>Cat/Dog Training</strong> page to train the model first.
        </p>
      )}
    </div>
  );

  const isCat = result.prediction === 0;
  const catScore = result.cat_score ?? (isCat ? result.confidence : 1 - result.confidence);
  const dogScore = result.dog_score ?? (!isCat ? result.confidence : 1 - result.confidence);
  const predictedLabel = result.label || (isCat ? '🐱 Cat' : '🐶 Dog');

  return (
    <div className="glass-panel" style={{
      padding: '24px', flex: 1,
      border: `1px solid ${accent}44`,
      boxShadow: `0 0 30px ${accent}18`,
      transition: 'all 0.3s ease',
      animation: 'slideInUp 0.5s ease',
    }}>
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '18px' }}>
        <span style={{ fontSize: '1.8rem' }}>{icon}</span>
        <div>
          <p style={{ fontWeight: '700', color: accent, margin: 0, fontSize: '16px' }}>{label}</p>
          <p style={{ color: '#374151', fontSize: '11px', margin: 0 }}>
            ⚡ {result.inference_time_ms}ms inference
          </p>
        </div>
      </div>

      {/* Prediction badge */}
      <div style={{
        background: isCat ? 'rgba(251,146,60,0.12)' : 'rgba(56,189,248,0.12)',
        border: `2px solid ${isCat ? '#fb923c55' : '#38bdf855'}`,
        borderRadius: '14px', padding: '20px', textAlign: 'center', marginBottom: '18px',
      }}>
        <div style={{ fontSize: '3.5rem', marginBottom: '6px', animation: 'bounceIn 0.6s ease' }}>
          {isCat ? '🐱' : '🐶'}
        </div>
        <p style={{
          fontWeight: '800', fontSize: '1.3rem',
          color: isCat ? '#fb923c' : '#38bdf8',
          margin: '0 0 4px',
        }}>
          {predictedLabel}
        </p>
        <p style={{ color: '#374151', fontSize: '13px', margin: 0 }}>
          <strong style={{ color: 'var(--text-light)' }}>{(result.confidence * 100).toFixed(1)}%</strong> confidence
        </p>
      </div>

      {/* Score bars */}
      <ConfidenceBar label="Cat" value={catScore} color="#fb923c" icon="🐱" isWinner={isCat} />
      <ConfidenceBar label="Dog" value={dogScore} color="#38bdf8" icon="🐶" isWinner={!isCat} />
    </div>
  );
};

// ─── Comparison Badge ───────────────────────────────────────────────────────────
const ComparisonPanel = ({ predictions }) => {
  if (!predictions || predictions.QCNN?.error || predictions.CNN?.error) return null;
  const agree = predictions.QCNN?.prediction === predictions.CNN?.prediction;
  const qFaster = (predictions.QCNN?.inference_time_ms ?? Infinity) < (predictions.CNN?.inference_time_ms ?? Infinity);

  return (
    <div style={{
      marginBottom: '20px', padding: '16px 20px', borderRadius: '14px',
      background: agree ? 'rgba(52,211,153,0.08)' : 'rgba(251,146,60,0.08)',
      border: `1px solid ${agree ? '#34d39933' : '#fb923c33'}`,
      display: 'flex', alignItems: 'center', gap: '16px', flexWrap: 'wrap',
    }}>
      <div style={{ fontSize: '1.8rem' }}>{agree ? '🤝' : '⚔️'}</div>
      <div style={{ flex: 1 }}>
        <p style={{ margin: 0, fontWeight: '700', color: agree ? '#34d399' : '#fb923c', fontSize: '15px' }}>
          {agree ? 'Both models agree!' : 'Models disagree — interesting case!'}
        </p>
        <p style={{ margin: '3px 0 0', fontSize: '12px', color: '#374151' }}>
          {qFaster
            ? `⚛️ QCNN was faster (${predictions.QCNN?.inference_time_ms}ms vs ${predictions.CNN?.inference_time_ms}ms)`
            : `💻 CNN was faster (${predictions.CNN?.inference_time_ms}ms vs ${predictions.QCNN?.inference_time_ms}ms)`}
        </p>
      </div>
    </div>
  );
};

// ─── Main Component ─────────────────────────────────────────────────────────────
const CatDogPrediction = () => {
  const [imagePreview, setImagePreview] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [predictions, setPredictions] = useState(null);
  const [message, setMessage] = useState('');
  const [messageType, setMessageType] = useState('info');
  const [isDragging, setIsDragging] = useState(false);
  const [recentPredictions, setRecentPredictions] = useState([]);
  const fileInputRef = useRef(null);


  const showMessage = (text, type = 'info') => { setMessage(text); setMessageType(type); };

  const loadImage = useCallback((file) => {
    if (!file || !file.type.startsWith('image/')) {
      showMessage('❌ Please provide a valid image file (PNG, JPG, WEBP).', 'error');
      return;
    }
    setPredictions(null);
    const reader = new FileReader();
    reader.onload = (ev) => setImagePreview(ev.target.result);
    reader.readAsDataURL(file);
    showMessage('✅ Image loaded! Click "Classify" to analyze.', 'success');
  }, []);

  const handleFileChange = (e) => loadImage(e.target.files[0]);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setIsDragging(false);
    loadImage(e.dataTransfer.files[0]);
  }, [loadImage]);

  const handleDragOver = (e) => { e.preventDefault(); setIsDragging(true); };
  const handleDragLeave = () => setIsDragging(false);

  const runPrediction = async () => {
    if (!imagePreview) {
      showMessage('⚠️ Please upload an image first.', 'error');
      return;
    }
    setPredicting(true);
    setPredictions(null);
    showMessage('🔍 Running inference on both models...', 'info');
    try {
      const res = await fetch(`${API_BASE}/predict-catdog/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: imagePreview }),
      });
      const data = await res.json();
      if (res.ok) {
        setPredictions(data);
        showMessage('✅ Prediction complete!', 'success');
        // Store in recent history (last 5, client-side)
        setRecentPredictions(prev => [
          {
            thumb: imagePreview,
            qcnn: data.QCNN,
            cnn: data.CNN,
            ts: new Date().toLocaleTimeString(),
          },
          ...prev.slice(0, 4),
        ]);
      } else {
        showMessage(data.error || '❌ Prediction request failed.', 'error');
      }
    } catch {
      showMessage('❌ Cannot connect to server. Is the Django backend running on port 8000?', 'error');
    } finally {
      setPredicting(false);
    }
  };

  const clearAll = () => {
    setImagePreview(null);
    setPredictions(null);
    setMessage('');
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const msgStyle = {
    info:    { bg: 'rgba(99,102,241,0.07)',  border: '#6366f133', color: '#4f46e5' },
    success: { bg: 'rgba(16,185,129,0.07)',  border: '#10b98133', color: '#059669' },
    error:   { bg: 'rgba(239,68,68,0.07)',   border: '#ef444433', color: '#dc2626' },
  };

  return (
    <div className="animate-in">
      {/* ── Header ── */}
      <div style={{ textAlign: 'center', marginBottom: '36px' }}>
        <h1 className="gradient-text" style={{ fontSize: '2.4rem', marginBottom: '10px' }}>
          🔍 Cat vs Dog — Live Prediction
        </h1>
        <p style={{ color: '#374151', maxWidth: '620px', margin: '0 auto', lineHeight: 1.7 }}>
          Upload any photo of a cat or dog and watch{' '}
          <strong style={{ color: '#a78bfa' }}>Hybrid QCNN</strong> and{' '}
          <strong style={{ color: '#34d399' }}>Classical CNN</strong> classify it in real-time.
          Train models first via the <strong style={{ color: '#fb923c' }}>Cat/Dog Training</strong> page.
        </p>
      </div>

      {/* ── Upload + Results ── */}
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(260px,360px) 1fr', gap: '24px', marginBottom: '24px', alignItems: 'start' }}>
        {/* Left: Upload panel */}
        <div>
          <div className="glass-panel" style={{ padding: '20px' }}>
            <h2 style={{ fontSize: '1.05rem', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '6px' }}>
              📸 Image Input
            </h2>

            {/* Drop zone */}
            <div
              id="catdog-predict-dropzone"
              onDrop={handleDrop}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onClick={() => fileInputRef.current?.click()}
              style={{
                border: `2px dashed ${isDragging ? '#6366f1' : 'rgba(99,102,241,0.35)'}`,
                borderRadius: '14px',
                padding: '20px',
                textAlign: 'center',
                cursor: 'pointer',
                transition: 'all 0.3s ease',
                background: isDragging ? 'rgba(99,102,241,0.08)' : 'rgba(99,102,241,0.03)',
                minHeight: '220px',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                transform: isDragging ? 'scale(1.01)' : 'scale(1)',
              }}
            >
              {imagePreview ? (
                <img
                  src={imagePreview}
                  alt="Pet to classify"
                  style={{ maxWidth: '100%', maxHeight: '220px', objectFit: 'contain', borderRadius: '10px' }}
                />
              ) : (
                <>
                  <div style={{ fontSize: '3.5rem', marginBottom: '10px' }}>📸</div>
                  <p style={{ color: '#1e1b4b', fontWeight: '600', margin: '0 0 4px', fontSize: '15px' }}>
                    Drop image here
                  </p>
                  <p style={{ color: '#374151', fontSize: '12px', margin: 0 }}>or click to browse</p>
                  <p style={{ color: '#374151', fontSize: '11px', marginTop: '10px' }}>
                    PNG · JPG · WEBP · GIF
                  </p>
                </>
              )}
            </div>

            {/* Hidden file inputs */}
            <input ref={fileInputRef} id="catdog-predict-file-input"
              type="file" accept="image/*" onChange={handleFileChange} style={{ display: 'none' }} />


            {/* Action buttons */}
            <div style={{ marginTop: '14px', display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              {imagePreview ? (
                <>
                  <button
                    id="catdog-classify-btn"
                    className="btn btn-primary"
                    onClick={runPrediction}
                    disabled={predicting}
                    style={{ flex: 1, background: 'linear-gradient(135deg,#7c3aed,#a78bfa)', fontSize: '14px', color: 'white' }}
                  >
                    {predicting
                      ? <span style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                          <span style={{ display: 'inline-block', width: '16px', height: '16px', border: '2px solid #fff4', borderTopColor: '#fff', borderRadius: '50%', animation: 'spin 0.7s linear infinite' }} />
                          Analyzing...
                        </span>
                      : '🔍 Classify Image'}
                  </button>
                  <button
                    id="catdog-clear-predict-btn"
                    className="btn btn-outline"
                    onClick={clearAll}
                    style={{ fontSize: '14px' }}
                  >
                    ✕ Clear
                  </button>
                </>
              ) : (
                <>
                  <button
                    className="btn btn-outline"
                    onClick={() => fileInputRef.current?.click()}
                    style={{ flex: 1, fontSize: '13px' }}
                  >
                    📁 Browse Files
                  </button>

                </>
              )}
            </div>

            {/* Tips */}
            <div style={{
              marginTop: '14px', padding: '12px', borderRadius: '10px',
              background: 'rgba(99,102,241,0.05)', border: '1px solid rgba(99,102,241,0.10)',
            }}>
              <p style={{ margin: 0, fontSize: '11px', color: '#374151', lineHeight: 1.8 }}>
                💡 <strong style={{ color: '#d97706' }}>Tips for best results:</strong><br />
                · Use clear, unobstructed pet photos<br />
                · Avoid very dark or blurry images<br />
                · Models trained on CIFAR-10 64×64 crops
              </p>
            </div>
          </div>
        </div>

        {/* Right: Results panel */}
        <div>
          {/* Status message */}
          {message && (
            <div style={{
              padding: '12px 16px', marginBottom: '16px', borderRadius: '12px',
              background: msgStyle[messageType]?.bg,
              border: `1px solid ${msgStyle[messageType]?.border}`,
              color: msgStyle[messageType]?.color,
              fontSize: '14px', fontWeight: '500',
            }}>
              {message}
            </div>
          )}

          {/* Comparison summary */}
          <ComparisonPanel predictions={predictions} />

          {/* Result cards */}
          <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap' }}>
            <PredictionCard result={predictions?.QCNN} isQCNN={true} />
            <PredictionCard result={predictions?.CNN}  isQCNN={false} />
          </div>

          {/* No image placeholder */}
          {!predictions && !predicting && (
            <div className="glass-panel" style={{
              padding: '60px 20px', textAlign: 'center',
              color: '#374151',
              display: predictions ? 'none' : 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              minHeight: '260px',
            }}>
              <div style={{ fontSize: '5rem', marginBottom: '14px', opacity: 0.25 }}>🐾</div>
              <p style={{ margin: 0, fontSize: '16px', fontWeight: '500' }}>
                Upload a photo to see predictions
              </p>
              <p style={{ margin: '6px 0 0', fontSize: '13px' }}>
                Both models will analyze your image simultaneously
              </p>
            </div>
          )}
        </div>
      </div>

      {/* ── Recent Predictions ── */}
      {recentPredictions.length > 0 && (
        <div className="glass-panel" style={{ padding: '24px' }}>
          <h2 style={{ fontSize: '1.05rem', marginBottom: '18px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            🕐 Recent Predictions
          </h2>
          <div style={{ display: 'flex', gap: '12px', overflowX: 'auto', paddingBottom: '4px' }}>
            {recentPredictions.map((item, idx) => {
              const isCatQ = item.qcnn?.prediction === 0;
              const isCatC = item.cnn?.prediction === 0;
              const agree = item.qcnn?.prediction === item.cnn?.prediction;
              return (
                <div
                  key={idx}
                  onClick={() => { setImagePreview(item.thumb); setPredictions({ QCNN: item.qcnn, CNN: item.cnn }); }}
                  style={{
                    flexShrink: 0, cursor: 'pointer', textAlign: 'center',
                    background: 'rgba(99,102,241,0.05)',
                    border: '1px solid rgba(99,102,241,0.12)',
                    borderRadius: '12px', padding: '10px',
                    transition: 'all 0.2s ease', minWidth: '110px',
                  }}
                  onMouseEnter={e => { e.currentTarget.style.background = 'rgba(99,102,241,0.10)'; e.currentTarget.style.transform = 'translateY(-2px)'; }}
                  onMouseLeave={e => { e.currentTarget.style.background = 'rgba(99,102,241,0.05)'; e.currentTarget.style.transform = 'translateY(0)'; }}
                >
                  <img src={item.thumb} alt="" style={{ width: '70px', height: '70px', objectFit: 'cover', borderRadius: '8px', display: 'block', margin: '0 auto 6px' }} />
                  <p style={{ margin: 0, fontSize: '13px' }}>{isCatQ ? '🐱' : '🐶'} / {isCatC ? '🐱' : '🐶'}</p>
                  <p style={{ margin: '2px 0 0', fontSize: '10px', color: agree ? '#34d399' : '#fb923c' }}>
                    {agree ? '✅ Agree' : '⚔️ Split'}
                  </p>
                  <p style={{ margin: '2px 0 0', fontSize: '10px', color: '#374151' }}>{item.ts}</p>
                </div>
              );
            })}
          </div>
        </div>
      )}

      <style>{`
        @keyframes spin {
          from { transform: rotate(0deg); }
          to   { transform: rotate(360deg); }
        }
        @keyframes slideInUp {
          from { opacity: 0; transform: translateY(20px); }
          to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes bounceIn {
          0%   { transform: scale(0.5); opacity: 0; }
          70%  { transform: scale(1.1); }
          100% { transform: scale(1);   opacity: 1; }
        }
        @media (max-width: 768px) {
          .predict-grid { grid-template-columns: 1fr !important; }
        }
      `}</style>
    </div>
  );
};

export default CatDogPrediction;
