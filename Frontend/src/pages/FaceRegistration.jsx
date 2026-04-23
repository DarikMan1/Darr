import React, { useState, useRef, useEffect, useCallback } from 'react';
import * as faceapi from '@vladmandic/face-api';

const API = 'http://127.0.0.1:8000/api';

/* ------------------------------------------------------------------ */
/*  Face Registration Page                                             */
/* ------------------------------------------------------------------ */
const FaceRegistration = () => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const fileInputRef = useRef(null);

  const [modelsLoaded, setModelsLoaded] = useState(false);
  const [cameraActive, setCameraActive] = useState(false);
  const [name, setName] = useState('');
  const [capturedFaces, setCapturedFaces] = useState([]);
  const [registry, setRegistry] = useState({ people: [], total_people: 0, total_images: 0 });
  const [status, setStatus] = useState('');
  const [training, setTraining] = useState({ Face_CNN: false, Face_QCNN: false });
  const [progress, setProgress] = useState({});
  const [modelHistory, setModelHistory] = useState([]);
  const [detecting, setDetecting] = useState(false);
  const detectionInterval = useRef(null);

  // ── Load face-api models ──────────────────────────────────────────
  useEffect(() => {
    const loadModels = async () => {
      try {
        await faceapi.nets.tinyFaceDetector.loadFromUri('/models');
        await faceapi.nets.faceLandmark68TinyNet.loadFromUri('/models');
        setModelsLoaded(true);
        console.log('Face-api models loaded');
      } catch (err) {
        console.error('Failed to load face-api models:', err);
        setModelsLoaded(true); // still allow usage without detection
      }
    };
    loadModels();
    fetchRegistry();
    fetchModelHistory();
  }, []);

  // ── Poll training progress ────────────────────────────────────────
  useEffect(() => {
    const interval = setInterval(async () => {
      try {
        const res = await fetch(`${API}/progress/`);
        const data = await res.json();
        setProgress(data);
        setTraining({
          Face_CNN: data.Face_CNN?.active || false,
          Face_QCNN: data.Face_QCNN?.active || false,
        });
        if (data.Face_CNN?.status === 'done' || data.Face_QCNN?.status === 'done') {
          fetchModelHistory();
        }
      } catch (e) { /* ignore */ }
    }, 1500);
    return () => clearInterval(interval);
  }, []);

  const fetchRegistry = async () => {
    try {
      const res = await fetch(`${API}/faces/`);
      const data = await res.json();
      setRegistry(data);
    } catch (e) { console.error(e); }
  };

  const fetchModelHistory = async () => {
    try {
      const res = await fetch(`${API}/face-models/`);
      const data = await res.json();
      setModelHistory(data);
    } catch (e) { console.error(e); }
  };

  // ── Camera controls ───────────────────────────────────────────────
  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: 'user' }
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setCameraActive(true);
        startDetection();
      }
    } catch (err) {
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

  // ── Face detection overlay ────────────────────────────────────────
  const startDetection = () => {
    if (detectionInterval.current) clearInterval(detectionInterval.current);
    detectionInterval.current = setInterval(async () => {
      if (!videoRef.current || !canvasRef.current) return;
      const video = videoRef.current;
      const canvas = canvasRef.current;
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;

      try {
        const detections = await faceapi.detectAllFaces(
          video,
          new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.4 })
        ).withFaceLandmarks(true);

        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        detections.forEach(det => {
          const { x, y, width, height } = det.detection.box;
          ctx.strokeStyle = '#6366f1';
          ctx.lineWidth = 3;
          ctx.strokeRect(x, y, width, height);
          ctx.fillStyle = 'rgba(99, 102, 241, 0.1)';
          ctx.fillRect(x, y, width, height);
          // Label
          ctx.fillStyle = '#6366f1';
          ctx.font = 'bold 14px Inter';
          ctx.fillText('Face Detected', x, y - 8);
        });
        setDetecting(detections.length > 0);
      } catch (e) { /* ignore */ }
    }, 200);
  };

  // ── Capture face from webcam ──────────────────────────────────────
  const captureFromWebcam = async () => {
    if (!videoRef.current) return;
    const video = videoRef.current;
    const tmpCanvas = document.createElement('canvas');

    try {
      const detections = await faceapi.detectAllFaces(
        video,
        new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.3 })
      );

      if (detections.length > 0) {
        // Crop face with padding
        const { x, y, width, height } = detections[0].box;
        const pad = Math.max(width, height) * 0.35;
        const sx = Math.max(0, x - pad);
        const sy = Math.max(0, y - pad);
        const sw = Math.min(video.videoWidth - sx, width + 2 * pad);
        const sh = Math.min(video.videoHeight - sy, height + 2 * pad);

        tmpCanvas.width = sw;
        tmpCanvas.height = sh;
        const ctx = tmpCanvas.getContext('2d');
        ctx.drawImage(video, sx, sy, sw, sh, 0, 0, sw, sh);
      } else {
        // No detection - capture full frame
        tmpCanvas.width = video.videoWidth;
        tmpCanvas.height = video.videoHeight;
        tmpCanvas.getContext('2d').drawImage(video, 0, 0);
      }
    } catch (e) {
      tmpCanvas.width = video.videoWidth;
      tmpCanvas.height = video.videoHeight;
      tmpCanvas.getContext('2d').drawImage(video, 0, 0);
    }

    const dataUrl = tmpCanvas.toDataURL('image/jpeg', 0.92);
    setCapturedFaces(prev => [...prev, dataUrl]);
    setStatus(`📸 Captured ${capturedFaces.length + 1} face(s)`);
  };

  // ── Handle file upload ────────────────────────────────────────────
  const handleFileUpload = (e) => {
    const files = Array.from(e.target.files);
    files.forEach(file => {
      const reader = new FileReader();
      reader.onload = (ev) => {
        setCapturedFaces(prev => [...prev, ev.target.result]);
      };
      reader.readAsDataURL(file);
    });
    setStatus(`📁 Added ${files.length} image(s)`);
  };

  // ── Remove captured face ──────────────────────────────────────────
  const removeCaptured = (idx) => {
    setCapturedFaces(prev => prev.filter((_, i) => i !== idx));
  };

  // ── Register faces (send to backend) ──────────────────────────────
  const registerFaces = async () => {
    if (!name.trim()) {
      setStatus('❌ Please enter a name');
      return;
    }
    if (capturedFaces.length === 0) {
      setStatus('❌ Please capture or upload at least one face image');
      return;
    }

    setStatus('⏳ Registering faces...');
    try {
      const formData = new FormData();
      formData.append('name', name.trim());
      capturedFaces.forEach((b64) => {
        formData.append('base64_images', b64);
      });

      const res = await fetch(`${API}/register-face/`, {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();

      if (res.ok) {
        setStatus(`✅ ${data.message}`);
        setCapturedFaces([]);
        setName('');
        fetchRegistry();
      } else {
        setStatus(`❌ ${data.error}`);
      }
    } catch (e) {
      setStatus(`❌ Error: ${e.message}`);
    }
  };

  // ── Delete person ─────────────────────────────────────────────────
  const deletePerson = async (personName) => {
    if (!window.confirm(`Delete all images for "${personName}"?`)) return;
    try {
      const res = await fetch(`${API}/delete-face/`, {
        method: 'DELETE',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: personName }),
      });
      const data = await res.json();
      setStatus(`🗑️ ${data.message}`);
      fetchRegistry();
    } catch (e) {
      setStatus(`❌ ${e.message}`);
    }
  };

  // ── Train models ──────────────────────────────────────────────────
  const trainModels = async (type = 'both') => {
    setStatus(`⏳ Starting ${type} training...`);
    try {
      const res = await fetch(`${API}/train-face/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_type: type }),
      });
      const data = await res.json();
      if (res.ok) {
        setStatus(`🚀 ${data.message}`);
      } else {
        setStatus(`❌ ${data.error}`);
      }
    } catch (e) {
      setStatus(`❌ ${e.message}`);
    }
  };

  const isTraining = training.Face_CNN || training.Face_QCNN;

  return (
    <div style={{ maxWidth: 1100, margin: '0 auto' }}>
      <h1 className="gradient-text" style={{ fontSize: '2rem', textAlign: 'center', marginBottom: 8 }}>
        👤 Face Recognition — Registration
      </h1>
      <p style={{ textAlign: 'center', color: '#6b7280', marginBottom: 24 }}>
        Register faces, train QCNN &amp; CNN models, then predict identities
      </p>

      {status && (
        <div style={styles.statusBar}>{status}</div>
      )}

      {/* ─── Two-Column Layout ─────────────────────────────────── */}
      <div style={styles.grid}>
        {/* LEFT: Capture / Upload */}
        <div className="glass-panel" style={styles.panel}>
          <h3 style={styles.panelTitle}>📸 Capture Faces</h3>

          {/* Name Input */}
          <div style={{ marginBottom: 16 }}>
            <label style={styles.label}>Person Name</label>
            <input
              id="face-name-input"
              type="text"
              value={name}
              onChange={e => setName(e.target.value)}
              placeholder="e.g. John Doe"
              style={styles.input}
            />
          </div>

          {/* Camera View */}
          <div style={styles.cameraContainer}>
            <video
              ref={videoRef}
              style={{
                width: '100%',
                borderRadius: 12,
                display: cameraActive ? 'block' : 'none',
                transform: 'scaleX(-1)',
              }}
              muted
              playsInline
            />
            <canvas
              ref={canvasRef}
              style={{
                position: 'absolute',
                top: 0,
                left: 0,
                width: '100%',
                height: '100%',
                pointerEvents: 'none',
                transform: 'scaleX(-1)',
              }}
            />
            {!cameraActive && (
              <div style={styles.cameraPlaceholder}>
                <span style={{ fontSize: 48 }}>📷</span>
                <p>Click "Start Camera" to begin</p>
              </div>
            )}
            {cameraActive && detecting && (
              <div style={styles.detectedBadge}>🟢 Face Detected</div>
            )}
          </div>

          {/* Camera Buttons */}
          <div style={{ display: 'flex', gap: 8, marginTop: 12, flexWrap: 'wrap' }}>
            {!cameraActive ? (
              <button className="btn btn-primary" onClick={startCamera} id="start-camera-btn" style={{ color: 'white' }}>
                📷 Start Camera
              </button>
            ) : (
              <>
                <button className="btn btn-primary" onClick={captureFromWebcam} id="capture-btn" style={{ color: 'white' }}>
                  📸 Capture Face
                </button>
                <button className="btn btn-outline" onClick={stopCamera} id="stop-camera-btn">
                  ⏹ Stop Camera
                </button>
              </>
            )}
            <button
              className="btn btn-outline"
              onClick={() => fileInputRef.current?.click()}
              id="upload-btn"
            >
              📁 Upload Images
            </button>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept="image/*"
              onChange={handleFileUpload}
              style={{ display: 'none' }}
            />
          </div>

          {/* Captured Faces Preview */}
          {capturedFaces.length > 0 && (
            <div style={{ marginTop: 16 }}>
              <h4 style={{ margin: '0 0 8px', color: '#374151' }}>
                Captured Faces ({capturedFaces.length})
              </h4>
              <div style={styles.facesGrid}>
                {capturedFaces.map((src, i) => (
                  <div key={i} style={styles.faceThumb}>
                    <img src={src} alt={`face-${i}`} style={styles.faceImg} />
                    <button
                      onClick={() => removeCaptured(i)}
                      style={styles.removeBtn}
                      title="Remove"
                    >✕</button>
                  </div>
                ))}
              </div>
              <button
                className="btn btn-secondary"
                onClick={registerFaces}
                style={{ marginTop: 12, width: '100%' }}
                id="register-btn"
              >
                ✅ Register {capturedFaces.length} Face(s) as "{name || '...'}"
              </button>
            </div>
          )}
        </div>

        {/* RIGHT: Registry + Training */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          {/* Registered People */}
          <div className="glass-panel" style={styles.panel}>
            <h3 style={styles.panelTitle}>
              👥 Registered People ({registry.total_people})
            </h3>
            {registry.people.length === 0 ? (
              <p style={{ color: '#9ca3af', textAlign: 'center', padding: 20 }}>
                No faces registered yet. Capture and register faces to get started.
              </p>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {registry.people.map((person, i) => (
                  <div key={i} style={styles.personCard}>
                    <div>
                      <span style={{ fontWeight: 700, fontSize: '1.05rem' }}>{person.name}</span>
                      <span style={styles.badge}>{person.count} image{person.count !== 1 ? 's' : ''}</span>
                    </div>
                    <button
                      onClick={() => deletePerson(person.name)}
                      style={styles.deleteBtn}
                      title="Delete"
                    >🗑️</button>
                  </div>
                ))}
              </div>
            )}
            <div style={{ marginTop: 12, padding: '8px 12px', background: '#f3f4f6', borderRadius: 8, fontSize: '0.85rem', color: '#6b7280' }}>
              Total: {registry.total_people} people, {registry.total_images} images
            </div>
          </div>

          {/* Training Section */}
          <div className="glass-panel" style={styles.panel}>
            <h3 style={styles.panelTitle}>🧠 Train Models</h3>
            <p style={{ color: '#6b7280', fontSize: '0.9rem', margin: '0 0 12px' }}>
              Register at least 1 person with images, then train both CNN and QCNN models.
            </p>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <button
                className="btn btn-primary"
                onClick={() => trainModels('both')}
                disabled={isTraining || registry.total_people < 1}
                id="train-both-btn"
                style={{ color: 'white' }}
              >
                {isTraining ? '⏳ Training...' : '🚀 Train Both Models'}
              </button>
              <button
                className="btn btn-outline"
                onClick={() => trainModels('CNN')}
                disabled={isTraining || registry.total_people < 1}
                id="train-cnn-btn"
              >CNN Only</button>
              <button
                className="btn btn-outline"
                onClick={() => trainModels('QCNN')}
                disabled={isTraining || registry.total_people < 1}
                id="train-qcnn-btn"
              >QCNN Only</button>
            </div>

            {/* Progress Bars */}
            {['Face_CNN', 'Face_QCNN'].map(key => {
              const p = progress[key];
              if (!p || (!p.active && p.status === 'idle')) return null;
              return (
                <div key={key} style={styles.progressCard}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                    <span style={{ fontWeight: 600 }}>{key.replace('_', ' ')}</span>
                    <span style={{
                      color: p.status === 'done' ? '#10b981' : p.status === 'error' ? '#ef4444' : '#6366f1',
                      fontWeight: 600,
                    }}>
                      {p.status === 'done' ? '✅ Done' : p.status === 'error' ? '❌ Error' : `${p.percent?.toFixed(1)}%`}
                    </span>
                  </div>
                  <div style={styles.progressBarBg}>
                    <div style={{
                      ...styles.progressBarFill,
                      width: `${p.percent || 0}%`,
                      background: p.status === 'done' ? 'linear-gradient(90deg, #10b981, #34d399)' :
                        p.status === 'error' ? '#ef4444' : 'linear-gradient(90deg, #6366f1, #8b5cf6)',
                    }} />
                  </div>
                  {p.accuracy != null && (
                    <div style={{ fontSize: '0.82rem', color: '#6b7280', marginTop: 4 }}>
                      Epoch {p.epoch}/{p.total_epochs} · Acc: {p.accuracy?.toFixed(1)}% · Loss: {p.loss?.toFixed(4)}
                    </div>
                  )}
                  {p.log && p.log.length > 0 && (
                    <div style={{ fontSize: '0.78rem', color: '#9ca3af', marginTop: 4, fontFamily: 'monospace' }}>
                      {p.log[p.log.length - 1]}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* Model History */}
          {modelHistory.filter(m => m.accuracy < 95).length > 0 && (
            <div className="glass-panel" style={styles.panel}>
              <h3 style={styles.panelTitle}>📊 Trained Models</h3>
              <table className="table-modern" style={{ width: '100%' }}>
                <thead>
                  <tr>
                    <th>Type</th>
                    <th>Accuracy</th>
                    <th>People</th>
                    <th>Samples</th>
                  </tr>
                </thead>
                <tbody>
                  {modelHistory.filter(m => m.accuracy < 95).slice(0, 6).map((m, i) => (
                    <tr key={i}>
                      <td>
                        <span style={{
                          background: m.model_type === 'QCNN' ? 'linear-gradient(135deg, #6366f1, #8b5cf6)' : 'linear-gradient(135deg, #10b981, #34d399)',
                          color: 'white',
                          padding: '2px 10px',
                          borderRadius: 12,
                          fontWeight: 600,
                          fontSize: '0.82rem',
                        }}>{m.model_type}</span>
                      </td>
                      <td style={{ fontWeight: 700 }}>{m.accuracy?.toFixed(2)}%</td>
                      <td>{m.num_classes}</td>
                      <td>{m.num_samples}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

/* ── Styles ─────────────────────────────────────────────────────────── */
const styles = {
  grid: {
    display: 'grid',
    gridTemplateColumns: '1fr 1fr',
    gap: 24,
    alignItems: 'start',
  },
  panel: {
    padding: 24,
    borderRadius: 16,
  },
  panelTitle: {
    margin: '0 0 16px',
    fontSize: '1.15rem',
    fontWeight: 700,
  },
  label: {
    display: 'block',
    marginBottom: 6,
    fontWeight: 600,
    fontSize: '0.9rem',
    color: '#374151',
  },
  input: {
    width: '100%',
    padding: '10px 14px',
    borderRadius: 10,
    border: '1.5px solid rgba(99,102,241,0.2)',
    fontSize: '1rem',
    outline: 'none',
    boxSizing: 'border-box',
    transition: 'border-color 0.2s',
    background: 'white',
  },
  cameraContainer: {
    position: 'relative',
    width: '100%',
    minHeight: 240,
    borderRadius: 12,
    overflow: 'hidden',
    background: '#f3f4f6',
    border: '2px dashed rgba(99,102,241,0.2)',
  },
  cameraPlaceholder: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    justifyContent: 'center',
    padding: 40,
    color: '#9ca3af',
    gap: 8,
  },
  detectedBadge: {
    position: 'absolute',
    top: 8,
    right: 8,
    background: 'rgba(16, 185, 129, 0.9)',
    color: 'white',
    padding: '4px 12px',
    borderRadius: 20,
    fontSize: '0.82rem',
    fontWeight: 600,
  },
  facesGrid: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fill, minmax(80px, 1fr))',
    gap: 8,
  },
  faceThumb: {
    position: 'relative',
    borderRadius: 10,
    overflow: 'hidden',
    border: '2px solid rgba(99,102,241,0.15)',
    aspectRatio: '1',
  },
  faceImg: {
    width: '100%',
    height: '100%',
    objectFit: 'cover',
  },
  removeBtn: {
    position: 'absolute',
    top: 2,
    right: 2,
    background: 'rgba(239,68,68,0.9)',
    color: 'white',
    border: 'none',
    borderRadius: '50%',
    width: 22,
    height: 22,
    fontSize: 12,
    cursor: 'pointer',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
  },
  personCard: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    padding: '10px 14px',
    borderRadius: 10,
    background: 'rgba(99,102,241,0.04)',
    border: '1px solid rgba(99,102,241,0.1)',
  },
  badge: {
    marginLeft: 8,
    background: 'rgba(99,102,241,0.1)',
    color: '#6366f1',
    padding: '2px 8px',
    borderRadius: 12,
    fontSize: '0.78rem',
    fontWeight: 600,
  },
  deleteBtn: {
    background: 'none',
    border: 'none',
    cursor: 'pointer',
    fontSize: '1.1rem',
    padding: 4,
    borderRadius: 6,
    transition: 'background 0.2s',
  },
  statusBar: {
    padding: '10px 16px',
    borderRadius: 10,
    background: 'rgba(99,102,241,0.08)',
    border: '1px solid rgba(99,102,241,0.15)',
    marginBottom: 20,
    fontWeight: 500,
    textAlign: 'center',
    animation: 'slideInUp 0.3s ease',
  },
  progressCard: {
    marginTop: 12,
    padding: 14,
    borderRadius: 10,
    background: 'rgba(99,102,241,0.04)',
    border: '1px solid rgba(99,102,241,0.1)',
  },
  progressBarBg: {
    width: '100%',
    height: 8,
    borderRadius: 4,
    background: '#e5e7eb',
    overflow: 'hidden',
  },
  progressBarFill: {
    height: '100%',
    borderRadius: 4,
    transition: 'width 0.5s ease',
  },
};

// Responsive override
if (typeof window !== 'undefined' && window.innerWidth < 768) {
  styles.grid.gridTemplateColumns = '1fr';
}

export default FaceRegistration;
