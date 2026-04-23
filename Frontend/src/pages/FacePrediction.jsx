import React, { useState, useRef, useEffect } from 'react';
import * as faceapi from '@vladmandic/face-api';

const API = 'http://127.0.0.1:8000/api';

const FacePrediction = () => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const fileInputRef = useRef(null);

  const [modelsLoaded, setModelsLoaded] = useState(false);
  const [cameraActive, setCameraActive] = useState(false);
  const [detecting, setDetecting] = useState(false);
  const [previewImg, setPreviewImg] = useState(null);
  const [predictions, setPredictions] = useState(null);
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState('');
  const detectionInterval = useRef(null);

  // ── Load face-api models ────────────────────────────
  useEffect(() => {
    const load = async () => {
      try {
        await faceapi.nets.tinyFaceDetector.loadFromUri('/models');
        await faceapi.nets.faceLandmark68TinyNet.loadFromUri('/models');
        setModelsLoaded(true);
      } catch (e) {
        console.error('face-api load error:', e);
        setModelsLoaded(true);
      }
    };
    load();
  }, []);

  // ── Camera ──────────────────────────────────────────
  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: 'user' },
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setCameraActive(true);
        startDetection();
      }
    } catch {
      setStatus('❌ Camera access denied');
    }
  };

  const stopCamera = () => {
    if (videoRef.current?.srcObject) {
      videoRef.current.srcObject.getTracks().forEach(t => t.stop());
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
    if (detectionInterval.current) {
      clearInterval(detectionInterval.current);
      detectionInterval.current = null;
    }
  };

  const startDetection = () => {
    if (detectionInterval.current) clearInterval(detectionInterval.current);
    detectionInterval.current = setInterval(async () => {
      if (!videoRef.current || !canvasRef.current) return;
      const video = videoRef.current;
      const canvas = canvasRef.current;
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      try {
        const dets = await faceapi.detectAllFaces(
          video,
          new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.4 })
        ).withFaceLandmarks(true);
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        dets.forEach(d => {
          const { x, y, width, height } = d.detection.box;
          ctx.strokeStyle = '#8b5cf6';
          ctx.lineWidth = 3;
          ctx.strokeRect(x, y, width, height);
          ctx.fillStyle = 'rgba(139, 92, 246, 0.08)';
          ctx.fillRect(x, y, width, height);
        });
        setDetecting(dets.length > 0);
      } catch { /* */ }
    }, 200);
  };

  // ── Capture & Predict ───────────────────────────────
  const captureAndPredict = async () => {
    if (!videoRef.current) return;
    const video = videoRef.current;
    const tmp = document.createElement('canvas');

    try {
      const dets = await faceapi.detectAllFaces(
        video,
        new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.3 })
      );
      if (dets.length > 0) {
        const { x, y, width, height } = dets[0].box;
        const pad = Math.max(width, height) * 0.35;
        const sx = Math.max(0, x - pad);
        const sy = Math.max(0, y - pad);
        const sw = Math.min(video.videoWidth - sx, width + 2 * pad);
        const sh = Math.min(video.videoHeight - sy, height + 2 * pad);
        tmp.width = sw;
        tmp.height = sh;
        tmp.getContext('2d').drawImage(video, sx, sy, sw, sh, 0, 0, sw, sh);
      } else {
        tmp.width = video.videoWidth;
        tmp.height = video.videoHeight;
        tmp.getContext('2d').drawImage(video, 0, 0);
      }
    } catch {
      tmp.width = video.videoWidth;
      tmp.height = video.videoHeight;
      tmp.getContext('2d').drawImage(video, 0, 0);
    }

    const dataUrl = tmp.toDataURL('image/jpeg', 0.92);
    setPreviewImg(dataUrl);
    predict(dataUrl);
  };

  // ── Upload predict ──────────────────────────────────
  const handleUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      setPreviewImg(ev.target.result);
      predict(ev.target.result);
    };
    reader.readAsDataURL(file);
  };

  // ── Send to backend ─────────────────────────────────
  const predict = async (imageData) => {
    setLoading(true);
    setPredictions(null);
    setStatus('🔍 Analyzing face...');
    try {
      const res = await fetch(`${API}/predict-face/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: imageData }),
      });
      const data = await res.json();
      if (res.ok) {
        setPredictions(data);
        setStatus('');
      } else {
        setStatus(`❌ ${data.error}`);
      }
    } catch (e) {
      setStatus(`❌ ${e.message}`);
    }
    setLoading(false);
  };

  const reset = () => {
    setPreviewImg(null);
    setPredictions(null);
    setStatus('');
  };

  // ── Helper to render a model result card ────────────
  const ResultCard = ({ type, data }) => {
    const isQCNN = type === 'QCNN';
    const gradient = isQCNN
      ? 'linear-gradient(135deg, #6366f1, #8b5cf6)'
      : 'linear-gradient(135deg, #10b981, #34d399)';

    if (data?.error) {
      return (
        <div style={{ ...st.card, borderColor: '#fbbf24' }}>
          <div style={{ ...st.cardHeader, background: '#fef3c7' }}>
            <span style={{ fontWeight: 700 }}>{isQCNN ? '⚛️ Quantum CNN' : '🧠 Classical CNN'}</span>
          </div>
          <div style={st.cardBody}>
            <p style={{ color: '#b45309', textAlign: 'center' }}>⚠️ {data.error}</p>
          </div>
        </div>
      );
    }

    if (!data) return null;

    const sortedScores = Object.entries(data.person_scores || {}).sort((a, b) => b[1] - a[1]);

    return (
      <div style={{ ...st.card, borderColor: isQCNN ? '#6366f1' : '#10b981' }}>
        <div style={{ ...st.cardHeader, background: gradient, color: 'white' }}>
          <span style={{ fontWeight: 700 }}>{isQCNN ? '⚛️ Quantum CNN' : '🧠 Classical CNN'}</span>
          <span style={{ fontSize: '0.82rem', opacity: 0.9 }}>{data.inference_time_ms}ms</span>
        </div>
        <div style={st.cardBody}>
          {/* Predicted Name */}
          <div style={st.predName}>
            <span style={{ fontSize: 40 }}>👤</span>
            <div>
              <div style={{ fontSize: '1.4rem', fontWeight: 800, color: '#1e1b4b' }}>
                {data.predicted_name}
              </div>
              <div style={{ fontSize: '0.85rem', color: '#6b7280' }}>
                Confidence: <strong style={{ color: data.confidence > 70 ? '#10b981' : data.confidence > 40 ? '#f59e0b' : '#ef4444' }}>
                  {data.confidence}%
                </strong>
              </div>
            </div>
          </div>

          {/* Per-person scores */}
          <div style={{ marginTop: 16 }}>
            <h4 style={{ margin: '0 0 8px', fontSize: '0.85rem', color: '#6b7280', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              All Scores
            </h4>
            {sortedScores.map(([personName, score], i) => (
              <div key={personName} style={{ marginBottom: 6 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 2, fontSize: '0.9rem' }}>
                  <span style={{ fontWeight: i === 0 ? 700 : 400 }}>{personName}</span>
                  <span style={{ fontWeight: 600, color: i === 0 ? '#6366f1' : '#6b7280' }}>{score}%</span>
                </div>
                <div style={{ width: '100%', height: 6, borderRadius: 3, background: '#e5e7eb', overflow: 'hidden' }}>
                  <div style={{
                    height: '100%',
                    width: `${score}%`,
                    borderRadius: 3,
                    background: i === 0 ? gradient : '#d1d5db',
                    transition: 'width 0.6s ease',
                  }} />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  };

  return (
    <div style={{ maxWidth: 1100, margin: '0 auto' }}>
      <h1 className="gradient-text" style={{ fontSize: '2rem', textAlign: 'center', marginBottom: 8 }}>
        🔍 Face Recognition — Prediction
      </h1>
      <p style={{ textAlign: 'center', color: '#6b7280', marginBottom: 24 }}>
        Upload a photo or use camera to identify faces · Compare QCNN vs CNN
      </p>

      {status && (
        <div style={{
          padding: '10px 16px',
          borderRadius: 10,
          background: loading ? 'rgba(99,102,241,0.08)' : 'rgba(239,68,68,0.08)',
          border: `1px solid ${loading ? 'rgba(99,102,241,0.15)' : 'rgba(239,68,68,0.15)'}`,
          marginBottom: 20,
          textAlign: 'center',
          fontWeight: 500,
        }}>
          {loading && <span className="spinner" />} {status}
        </div>
      )}

      {/* ─── Input Section ───────────────────────────── */}
      {!previewImg && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 24 }}>
          {/* Camera */}
          <div className="glass-panel" style={{ padding: 24, borderRadius: 16 }}>
            <h3 style={{ margin: '0 0 16px', fontWeight: 700 }}>📷 Camera Capture</h3>
            <div style={{
              position: 'relative',
              borderRadius: 12,
              overflow: 'hidden',
              background: '#f3f4f6',
              minHeight: 240,
              border: '2px dashed rgba(99,102,241,0.2)',
            }}>
              <video
                ref={videoRef}
                style={{ width: '100%', borderRadius: 12, display: cameraActive ? 'block' : 'none', transform: 'scaleX(-1)' }}
                muted
                playsInline
              />
              <canvas
                ref={canvasRef}
                style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', pointerEvents: 'none', transform: 'scaleX(-1)' }}
              />
              {!cameraActive && (
                <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', padding: 50, color: '#9ca3af', gap: 8 }}>
                  <span style={{ fontSize: 48 }}>📷</span>
                  <p>Start camera for live prediction</p>
                </div>
              )}
              {cameraActive && detecting && (
                <div style={{
                  position: 'absolute',
                  top: 8,
                  right: 8,
                  background: 'rgba(16,185,129,0.9)',
                  color: 'white',
                  padding: '4px 12px',
                  borderRadius: 20,
                  fontSize: '0.82rem',
                  fontWeight: 600,
                }}>🟢 Face Detected</div>
              )}
            </div>
            <div style={{ display: 'flex', gap: 8, marginTop: 12 }}>
              {!cameraActive ? (
                <button className="btn btn-primary" onClick={startCamera} id="pred-start-camera" style={{ color: 'white' }}>
                  📷 Start Camera
                </button>
              ) : (
                <>
                  <button className="btn btn-primary" onClick={captureAndPredict} id="pred-capture" style={{ color: 'white' }}>
                    🔍 Capture & Predict
                  </button>
                  <button className="btn btn-outline" onClick={stopCamera} id="pred-stop-camera">
                    ⏹ Stop
                  </button>
                </>
              )}
            </div>
          </div>

          {/* Upload */}
          <div className="glass-panel" style={{ padding: 24, borderRadius: 16 }}>
            <h3 style={{ margin: '0 0 16px', fontWeight: 700 }}>📁 Upload Image</h3>
            <div
              onClick={() => fileInputRef.current?.click()}
              style={{
                borderRadius: 12,
                border: '2px dashed rgba(139,92,246,0.3)',
                background: 'rgba(139,92,246,0.04)',
                padding: 60,
                textAlign: 'center',
                cursor: 'pointer',
                transition: 'all 0.3s',
                minHeight: 240,
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                gap: 12,
              }}
              onDragOver={e => { e.preventDefault(); e.currentTarget.style.borderColor = '#8b5cf6'; }}
              onDragLeave={e => { e.currentTarget.style.borderColor = 'rgba(139,92,246,0.3)'; }}
              onDrop={e => {
                e.preventDefault();
                const file = e.dataTransfer.files?.[0];
                if (file) {
                  const reader = new FileReader();
                  reader.onload = ev => { setPreviewImg(ev.target.result); predict(ev.target.result); };
                  reader.readAsDataURL(file);
                }
              }}
              id="upload-drop-zone"
            >
              <span style={{ fontSize: 56 }}>🖼️</span>
              <p style={{ color: '#6b7280', fontSize: '1rem', margin: 0, fontWeight: 500 }}>
                Click or drag & drop a face image
              </p>
              <p style={{ color: '#9ca3af', fontSize: '0.85rem', margin: 0 }}>
                JPG, PNG, WebP supported
              </p>
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleUpload}
              style={{ display: 'none' }}
            />
          </div>
        </div>
      )}

      {/* ─── Results Section ─────────────────────────── */}
      {previewImg && (
        <div>
          {/* Preview + Reset */}
          <div style={{ textAlign: 'center', marginBottom: 24 }}>
            <div style={{ display: 'inline-block', position: 'relative' }}>
              <img
                src={previewImg}
                alt="Input face"
                style={{
                  maxWidth: 280,
                  maxHeight: 280,
                  borderRadius: 16,
                  border: '3px solid rgba(99,102,241,0.2)',
                  boxShadow: '0 8px 32px rgba(99,102,241,0.15)',
                }}
              />
            </div>
            <div style={{ marginTop: 12 }}>
              <button className="btn btn-outline" onClick={reset} id="reset-btn">
                ← Try Another Face
              </button>
            </div>
          </div>

          {/* Model Comparison */}
          {predictions && (
            <div>
              <h2 style={{ textAlign: 'center', marginBottom: 20, color: '#1e1b4b' }}>
                ⚔️ Model Comparison
              </h2>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 24 }}>
                <ResultCard type="QCNN" data={predictions.QCNN} />
                <ResultCard type="CNN" data={predictions.CNN} />
              </div>

              {/* Comparison Summary */}
              {predictions.QCNN && !predictions.QCNN.error && predictions.CNN && !predictions.CNN.error && (
                <div className="glass-panel" style={{ padding: 20, borderRadius: 16, marginTop: 24 }}>
                  <h3 style={{ margin: '0 0 12px', textAlign: 'center' }}>📊 Head-to-Head</h3>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 16, textAlign: 'center' }}>
                    <div>
                      <div style={{ fontSize: '0.8rem', color: '#6b7280', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        Agreement
                      </div>
                      <div style={{
                        fontSize: '1.5rem',
                        fontWeight: 800,
                        color: predictions.QCNN.predicted_name === predictions.CNN.predicted_name ? '#10b981' : '#ef4444'
                      }}>
                        {predictions.QCNN.predicted_name === predictions.CNN.predicted_name ? '✅ Same' : '⚡ Different'}
                      </div>
                    </div>
                    <div>
                      <div style={{ fontSize: '0.8rem', color: '#6b7280', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        Higher Confidence
                      </div>
                      <div style={{ fontSize: '1.5rem', fontWeight: 800 }}>
                        {predictions.QCNN.confidence > predictions.CNN.confidence ? (
                          <span style={{ color: '#6366f1' }}>⚛️ QCNN</span>
                        ) : predictions.CNN.confidence > predictions.QCNN.confidence ? (
                          <span style={{ color: '#10b981' }}>🧠 CNN</span>
                        ) : (
                          <span style={{ color: '#6b7280' }}>🤝 Tied</span>
                        )}
                      </div>
                    </div>
                    <div>
                      <div style={{ fontSize: '0.8rem', color: '#6b7280', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        Speed Winner
                      </div>
                      <div style={{ fontSize: '1.5rem', fontWeight: 800 }}>
                        {predictions.QCNN.inference_time_ms < predictions.CNN.inference_time_ms ? (
                          <span style={{ color: '#6366f1' }}>⚛️ QCNN</span>
                        ) : (
                          <span style={{ color: '#10b981' }}>🧠 CNN</span>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {loading && (
            <div style={{ textAlign: 'center', padding: 40 }}>
              <div style={{
                display: 'inline-block',
                width: 48,
                height: 48,
                border: '4px solid #e5e7eb',
                borderTopColor: '#6366f1',
                borderRadius: '50%',
                animation: 'spin 0.8s linear infinite',
              }} />
              <p style={{ marginTop: 12, color: '#6b7280', fontWeight: 500 }}>Analyzing face with both models...</p>
              <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

/* ── Styles ──────────────────────────────────────── */
const st = {
  card: {
    borderRadius: 16,
    border: '2px solid',
    overflow: 'hidden',
    background: 'white',
    boxShadow: '0 4px 24px rgba(0,0,0,0.06)',
  },
  cardHeader: {
    padding: '12px 20px',
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  cardBody: {
    padding: 20,
  },
  predName: {
    display: 'flex',
    alignItems: 'center',
    gap: 16,
    padding: 16,
    borderRadius: 12,
    background: 'rgba(99,102,241,0.04)',
    border: '1px solid rgba(99,102,241,0.1)',
  },
};

export default FacePrediction;
