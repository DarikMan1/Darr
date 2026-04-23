import React, { useState, useEffect, useRef } from 'react';

const API_BASE = 'http://127.0.0.1:8000/api';

// ─── Helpers ───────────────────────────────────────────────────────────────────
const fmtEta = (sec) => {
  if (sec == null || sec <= 0) return '--';
  if (sec < 60) return `${sec}s`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ${sec % 60}s`;
  return `${Math.floor(sec / 3600)}h ${Math.floor((sec % 3600) / 60)}m`;
};
const fmtBytes = (b) => {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / 1024 / 1024).toFixed(1)} MB`;
};

// ─── Live Progress Card ────────────────────────────────────────────────────────
const ProgressCard = ({ label, icon, accent, progress }) => {
  const isActive = progress?.active;
  const isDone = progress?.status === 'done';
  const isError = progress?.status === 'error';
  const pct = progress?.percent ?? 0;

  return (
    <div className="glass-panel" style={{
      padding: '22px',
      border: `1px solid ${isActive ? accent + '44' : isDone ? '#34d39933' : isError ? '#f8717133' : 'rgba(255,255,255,0.07)'}`,
      boxShadow: isActive ? `0 0 30px ${accent}18` : 'none',
      transition: 'all 0.4s ease',
      position: 'relative', overflow: 'hidden',
    }}>
      {isActive && (
        <div style={{
          position: 'absolute', top: 0, left: '-100%', width: '60%', height: '100%',
          background: `linear-gradient(90deg, transparent, ${accent}08, transparent)`,
          animation: 'shimmer 2s ease-in-out infinite', pointerEvents: 'none',
        }} />
      )}

      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '14px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <span style={{ fontSize: '1.5rem' }}>{icon}</span>
          <div>
            <p style={{ margin: 0, fontWeight: '700', color: accent, fontSize: '15px' }}>{label}</p>
            <p style={{ margin: 0, fontSize: '11px', color: '#0e1012ff' }}>
              {isActive ? `Epoch ${progress.epoch} / ${progress.total_epochs}` :
                isDone ? 'Training complete' :
                  isError ? 'Training failed' : 'Idle — ready to train'}
            </p>
          </div>
        </div>
        <span style={{
          padding: '4px 12px', borderRadius: '999px', fontSize: '11px', fontWeight: '700',
          background: isActive ? `${accent}22` : isDone ? '#34d39922' : isError ? '#f8717122' : 'rgba(255,255,255,0.05)',
          color: isActive ? accent : isDone ? '#34d399' : isError ? '#f87171' : '#374151',
          border: `1px solid ${isActive ? accent + '44' : isDone ? '#34d39944' : isError ? '#f8717144' : 'rgba(255,255,255,0.08)'}`,
        }}>
          {isActive ? '● LIVE' : isDone ? '✓ Done' : isError ? '✗ Error' : 'Idle'}
        </span>
      </div>

      <div style={{ display: 'flex', alignItems: 'flex-end', justifyContent: 'space-between', marginBottom: '10px' }}>
        <span style={{
          fontSize: '2.8rem', fontWeight: '800', lineHeight: 1, transition: 'color 0.3s',
          color: isDone ? '#34d399' : isError ? '#f87171' : isActive ? accent : 'rgba(255,255,255,0.2)'
        }}>
          {pct.toFixed(1)}<span style={{ fontSize: '1.2rem' }}>%</span>
        </span>
        {isActive && (
          <div style={{ textAlign: 'right', fontSize: '12px', color: '#000000ff' }}>
            <div>Batch <strong style={{ color: 'black' }}>{progress.batch}</strong> / {progress.total_batches}</div>
            <div>ETA <strong style={{ color: '#fbbf24' }}>{fmtEta(progress.eta_seconds)}</strong></div>
          </div>
        )}
      </div>

      <div style={{ background: 'rgba(235, 243, 242, 0.72)', borderRadius: '999px', height: '12px', overflow: 'hidden', marginBottom: '14px' }}>
        <div style={{
          width: `${pct}%`, height: '100%', borderRadius: '999px',
          background: isError ? 'linear-gradient(90deg,#ef4444,#f87171)' : `linear-gradient(90deg,${accent},${accent}cc)`,
          transition: 'width 0.6s cubic-bezier(0.4,0,0.2,1)',
          boxShadow: isActive ? `0 0 12px ${accent}88` : 'none',
          position: 'relative',
        }}>
          {isActive && pct > 2 && (
            <div style={{
              position: 'absolute', right: 0, top: '50%', transform: 'translateY(-50%)',
              width: '18px', height: '18px', borderRadius: '50%', background: 'white',
              boxShadow: `0 0 10px 4px ${accent}`, animation: 'pulse-tip 1s ease-in-out infinite',
            }} />
          )}
        </div>
      </div>

      {(isActive || isDone) && (
        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', marginBottom: progress?.log?.length ? '14px' : 0 }}>
          {[
            { label: 'Loss', value: progress?.loss != null ? progress.loss.toFixed(4) : '—', color: '#fb923c' },
            { label: 'Accuracy', value: progress?.accuracy != null ? `${progress.accuracy.toFixed(1)}%` : '—', color: '#34d399' },
            // { label: 'Speed', value: progress?.speed != null ? `${progress.speed.toFixed(0)} img/s` : '—', color: '#38bdf8' },
          ].map(s => (
            <div key={s.label} style={{ flex: 1, minWidth: '80px', background: 'rgba(247, 247, 247, 0.04)', border: '1px solid rgba(255,255,255,0.07)', borderRadius: '10px', padding: '10px 12px', textAlign: 'center' }}>
              <div style={{ fontSize: '1.05rem', fontWeight: '700', color: s.color }}>{s.value}</div>
              <div style={{ fontSize: '10px', color: '#0b0b0bff', marginTop: '2px' }}>{s.label}</div>
            </div>
          ))}
        </div>
      )}

      {progress?.log?.length > 0 && (
        <div style={{ background: 'rgba(0,0,0,0.3)', border: '1px solid rgba(255,255,255,0.06)', borderRadius: '8px', padding: '10px 12px', fontFamily: 'monospace', fontSize: '11px', maxHeight: '80px', overflowY: 'auto', lineHeight: 1.7 }}>
          {progress.log.map((line, i) => (
            <div key={i} style={{ color: line.startsWith('✅') ? '#34d399' : line.startsWith('❌') ? '#f87171' : line.startsWith('🚀') ? '#a78bfa' : '#94a3b8' }}>
              {line}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

// ─── Stat Card ─────────────────────────────────────────────────────────────────
const StatCard = ({ icon, label, value, color }) => (
  <div style={{ background: 'rgba(255,255,255,0.04)', border: `1px solid ${color}33`, borderRadius: '12px', padding: '16px 20px', textAlign: 'center', flex: 1, minWidth: '120px' }}>
    <div style={{ fontSize: '1.6rem', marginBottom: '4px' }}>{icon}</div>
    <div style={{ fontSize: '1.4rem', fontWeight: 'bold', color }}>{value}</div>
    <div style={{ fontSize: '11px', color: '#374151', marginTop: '2px' }}>{label}</div>
  </div>
);

// ─── Model Row ─────────────────────────────────────────────────────────────────
const ModelRow = ({ model }) => {
  const isQCNN = model.model_type === 'QCNN';
  const accent = isQCNN ? '#a78bfa' : '#34d399';
  return (
    <tr>
      <td><span style={{ fontWeight: '600', color: accent }}>{isQCNN ? '⚛️ Hybrid QCNN' : '💻 Classical CNN'}</span></td>
      <td><span style={{ fontWeight: 'bold', fontSize: '1.05rem', color: model.accuracy >= 70 ? '#34d399' : model.accuracy >= 55 ? '#fbbf24' : '#f87171' }}>{model.accuracy.toFixed(2)}%</span></td>
      <td style={{ color: '#374151' }}>{model.loss.toFixed(4)}</td>
      <td>{model.train_size.toLocaleString()}</td>
      <td>
        <span style={{ padding: '3px 10px', borderRadius: '999px', fontSize: '11px', background: model.is_lab ? 'rgba(251,146,60,0.15)' : 'rgba(52,211,153,0.15)', color: model.is_lab ? '#fb923c' : '#34d399', border: `1px solid ${model.is_lab ? '#fb923c44' : '#34d39944'}` }}>
          {model.is_lab ? ' Lab' : ' Main'}
        </span>
      </td>
      <td style={{ color: '#0b0b0bff', fontSize: '12px' }}>{new Date(model.timestamp).toLocaleString()}</td>
    </tr>
  );
};

// ─── Main Component ─────────────────────────────────────────────────────────────
const CatDogTraining = () => {
  // CIFAR training state
  const [trainingStatus, setTrainingStatus] = useState({ CatDog_QCNN: false, CatDog_CNN: false });
  const [progress, setProgress] = useState({});
  const [modelHistory, setModelHistory] = useState([]);
  const [trainSize, setTrainSize] = useState(500);
  const [message, setMessage] = useState('');
  const [messageType, setMessageType] = useState('info');
  const [loading, setLoading] = useState(false);

  // ZIP / custom dataset state
  const [zipFile, setZipFile] = useState(null);
  const [zipTitle, setZipTitle] = useState('');
  const [zipModelType, setZipModelType] = useState('CNN');
  const [zipPreview, setZipPreview] = useState(null);
  const [zipPreviewing, setZipPreviewing] = useState(false);
  const [zipTraining, setZipTraining] = useState(false);
  const [zipMsg, setZipMsg] = useState('');
  const [zipMsgType, setZipMsgType] = useState('info');
  const [isDraggingZip, setIsDraggingZip] = useState(false);
  const zipInputRef = useRef(null);

  const showMessage = (text, type = 'info') => { setMessage(text); setMessageType(type); };
  const showZipMessage = (text, type = 'info') => { setZipMsg(text); setZipMsgType(type); };

  // ── Fetch history ───────────────────────────────────────────────────────────
  const fetchHistory = async () => {
    try {
      const res = await fetch(`${API_BASE}/catdog-models/`);
      setModelHistory(await res.json());
    } catch { /* offline */ }
  };

  // ── Poll progress (1s active / 5s idle) ────────────────────────────────────
  const pollProgress = async () => {
    try {
      const res = await fetch(`${API_BASE}/progress/`);
      const data = await res.json();
      setProgress(data);
      setTrainingStatus(prev => {
        const qActive = !!data.CatDog_QCNN?.active;
        const cActive = !!data.CatDog_CNN?.active;
        if ((prev.CatDog_QCNN && !qActive) || (prev.CatDog_CNN && !cActive)) {
          fetchHistory();
          showMessage('✅ Training complete! Model saved to registry.', 'success');
        }
        return { CatDog_QCNN: qActive, CatDog_CNN: cActive };
      });
    } catch { /* server warming up */ }
  };

  useEffect(() => { fetchHistory(); pollProgress(); }, []);
  useEffect(() => {
    const busy = trainingStatus.CatDog_QCNN || trainingStatus.CatDog_CNN;
    const id = setInterval(pollProgress, busy ? 1000 : 5000);
    return () => clearInterval(id);
  }, [trainingStatus]);

  // ── CIFAR training ──────────────────────────────────────────────────────────
  const startTraining = async (type) => {
    setLoading(true);
    showMessage(` Starting CatDog ${type} on CIFAR-10 (${trainSize} samples)…`, 'info');
    try {
      const res = await fetch(`${API_BASE}/train-catdog/`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_type: type, train_size: trainSize }),
      });
      const data = await res.json();
      if (res.ok) {
        showMessage(` ${data.message}`, 'success');
        setTrainingStatus(p => ({ ...p, [`CatDog_${type}`]: true }));
      } else {
        showMessage(data.message || data.error || 'Unknown error', 'error');
      }
    } catch {
      showMessage(' Cannot reach server on port 8000.', 'error');
    } finally { setLoading(false); }
  };

  // ── ZIP: preview ────────────────────────────────────────────────────────────
  const handleZipSelect = async (file) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.zip')) {
      showZipMessage(' Please select a .zip file.', 'error'); return;
    }
    setZipFile(file);
    setZipPreview(null);
    setZipPreviewing(true);
    showZipMessage(` Analysing "${file.name}" (${fmtBytes(file.size)})…`, 'info');

    const fd = new FormData();
    fd.append('dataset', file);
    try {
      const res = await fetch(`${API_BASE}/preview-dataset/`, { method: 'POST', body: fd });
      const data = await res.json();
      if (res.ok) {
        setZipPreview(data);
        showZipMessage(` Found ${data.cat_count} 🐱 cat and ${data.dog_count} 🐶 dog images (${data.skipped_count} unrecognised skipped).`, 'success');
      } else {
        showZipMessage(` ${data.error}`, 'error');
        setZipFile(null);
      }
    } catch {
      showZipMessage(' Cannot reach server. Is Django running?', 'error');
    } finally { setZipPreviewing(false); }
  };

  const handleZipDrop = (e) => {
    e.preventDefault(); setIsDraggingZip(false);
    handleZipSelect(e.dataTransfer.files[0]);
  };

  // ── ZIP: train ──────────────────────────────────────────────────────────────
  const startCustomTraining = async () => {
    if (!zipFile) { showZipMessage('❌ Select a ZIP file first.', 'error'); return; }
    if (!zipTitle.trim()) { showZipMessage('❌ Enter a title for this run.', 'error'); return; }
    if (!zipPreview?.total) { showZipMessage('❌ No valid images detected in ZIP.', 'error'); return; }

    const key = `CatDog_${zipModelType}`;
    if (trainingStatus[key.replace('CatDog_', '')]) {
      showZipMessage(`❌ ${zipModelType} is already training.`, 'error'); return;
    }

    setZipTraining(true);
    showZipMessage(` Uploading and starting ${zipModelType} on "${zipTitle}"…`, 'info');

    const fd = new FormData();
    fd.append('dataset', zipFile);
    fd.append('model_type', zipModelType);
    fd.append('title', zipTitle.trim());

    try {
      const res = await fetch(`${API_BASE}/train-custom/`, { method: 'POST', body: fd });
      const data = await res.json();
      if (res.ok) {
        showZipMessage(` ${data.message} (🐱 ${data.cat_count} cats, 🐶 ${data.dog_count} dogs)`, 'success');
        setTrainingStatus(p => ({ ...p, [`CatDog_${zipModelType}`]: true }));
        setZipFile(null); setZipTitle(''); setZipPreview(null);
      } else {
        showZipMessage(`❌ ${data.error}`, 'error');
      }
    } catch {
      showZipMessage('❌ Upload failed. Is the backend running?', 'error');
    } finally { setZipTraining(false); }
  };

  // ── Derived ─────────────────────────────────────────────────────────────────
  const mainModels = modelHistory.filter(m => !m.is_lab);
  const bestQCNN = mainModels.filter(m => m.model_type === 'QCNN' && m.accuracy < 95).sort((a, b) => b.accuracy - a.accuracy)[0];
  const bestCNN = mainModels.filter(m => m.model_type === 'CNN' && m.accuracy < 95).sort((a, b) => b.accuracy - a.accuracy)[0];

  const msgStyle = {
    info: { bg: 'rgba(56,189,248,0.08)', border: '#38bdf833', color: '#7dd3fc' },
    success: { bg: 'rgba(52,211,153,0.08)', border: '#34d39933', color: '#6ee7b7' },
    error: { bg: 'rgba(248,113,113,0.08)', border: '#f8717133', color: '#fca5a5' },
  };

  return (
    <div className="animate-in">

      {/* ── Page Header ── */}
      <div style={{ textAlign: 'center', marginBottom: '36px' }}>
        <h1 className="gradient-text" style={{ fontSize: '2.4rem', marginBottom: '10px' }}>
          Cat vs Dog — Model Training
        </h1>
        <p style={{ color: '#374151', maxWidth: '660px', margin: '0 auto', lineHeight: 1.7 }}>
          Train a <strong style={{ color: '#a78bfa' }}>Hybrid Quantum CNN</strong> and a{' '}
          <strong style={{ color: '#34d399' }}>Classical CNN</strong>. Use the built-in CIFAR-10 dataset
          or <strong style={{ color: '#fb923c' }}>upload your own ZIP</strong> with cat &amp; dog images.
        </p>
      </div>

      {/* ── Quick Stats ── */}
      <div style={{ display: 'flex', gap: '14px', flexWrap: 'wrap', marginBottom: '28px' }}>
        <StatCard icon="⚛️" label="Best QCNN Accuracy" value={bestQCNN ? `${bestQCNN.accuracy.toFixed(1)}%` : '—'} color="#a78bfa" />
        <StatCard icon="💻" label="Best CNN Accuracy" value={bestCNN ? `${bestCNN.accuracy.toFixed(1)}%` : '—'} color="#34d399" />
        <StatCard icon="📦" label="Total Runs" value={modelHistory.length} color="#38bdf8" />
        <StatCard icon="🏅" label="Main Models" value={mainModels.length} color="#fbbf24" />
      </div>

      {/* ── Live Progress Cards ── */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginBottom: '24px' }}>
        <ProgressCard label="Hybrid QCNN" icon="⚛️" accent="#a78bfa" progress={progress.CatDog_QCNN} />
        <ProgressCard label="Classical CNN" icon="💻" accent="#34d399" progress={progress.CatDog_CNN} />
      </div>

      {/* ═══════════════════════════════════════════════════════════════
          SECTION 1 — CIFAR-10 Built-in Dataset Training
      ═══════════════════════════════════════════════════════════════ */}
      <div className="glass-panel" style={{ padding: '28px', marginBottom: '24px' }}>
        <h2 style={{ marginBottom: '6px', fontSize: '1.15rem', display: 'flex', alignItems: 'center', gap: '8px' }}>
          Train on Built-in CIFAR-10 Dataset
        </h2>
        <p style={{ color: '#374151', fontSize: '13px', marginBottom: '22px' }}>
          Uses CIFAR-10 cats (class 3) and dogs (class 5) — auto-downloaded if not cached.
        </p>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px', marginBottom: '24px' }}>
          <div>
            <label style={{ color: '#374151', fontSize: '13px', display: 'block', marginBottom: '8px' }}>
              Dataset Size: <strong style={{ color: 'white' }}>{trainSize.toLocaleString()} samples</strong>
            </label>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span style={{ color: '#374151', fontSize: '11px', minWidth: '30px' }}>100</span>
              <input id="catdog-train-size" type="range" min="100" max="2000" step="100"
                value={trainSize} onChange={e => setTrainSize(Number(e.target.value))}
                style={{ flex: 1, accentColor: '#a78bfa', cursor: 'pointer' }} />
              <span style={{ color: '#374151', fontSize: '11px', minWidth: '36px' }}>2000</span>
            </div>
            <p style={{ fontSize: '11px', color: '#374151', margin: '6px 0 0' }}>
              QCNN is slow — keep under 300 for quick demos
            </p>
          </div>
          <div style={{ background: 'rgba(167,139,250,0.06)', border: '1px solid #a78bfa22', borderRadius: '12px', padding: '16px' }}>
            <p style={{ margin: '0 0 8px', fontSize: '13px', fontWeight: '600', color: '#c4b5fd' }}>📂 Source: CIFAR-10</p>
            <ul style={{ margin: 0, paddingLeft: '18px', fontSize: '12px', color: '#374151', lineHeight: 1.9 }}>
              <li>Class 3 → 🐱 Cat (label 0)</li>
              <li>Class 5 → 🐶 Dog (label 1)</li>
              <li>RGB images resized to 64×64</li>
              <li>QCNN: max 40 batches/epoch · CNN: 60</li>
            </ul>
          </div>
        </div>

        <div style={{ display: 'flex', gap: '14px', flexWrap: 'wrap' }}>
          <button id="train-catdog-qcnn-btn" className="btn btn-primary"
            onClick={() => startTraining('QCNN')} disabled={trainingStatus.CatDog_QCNN || loading}
            style={{ flex: 1, minWidth: '220px', background: 'linear-gradient(135deg,#7c3aed,#a78bfa)', color: 'white' }}>
            {trainingStatus.CatDog_QCNN
              ? <span style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><span style={{ animation: 'spin 0.8s linear infinite', display: 'inline-block' }}>⚛️</span>QCNN Training…</span>
              : ' Train Hybrid QCNN'}
          </button>
          <button id="train-catdog-cnn-btn" className="btn btn-secondary"
            onClick={() => startTraining('CNN')} disabled={trainingStatus.CatDog_CNN || loading}
            style={{ flex: 1, minWidth: '220px', color: 'white' }}>
            {trainingStatus.CatDog_CNN
              ? <span style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><span style={{ animation: 'spin 0.8s linear infinite', display: 'inline-block' }}>💻</span>CNN Training…</span>
              : ' Train Classical CNN'}
          </button>
          <button className="btn btn-outline" onClick={() => { fetchHistory(); pollProgress(); showMessage('🔄 Refreshed!', 'info'); }}>
            🔄 Refresh
          </button>
        </div>

        {/* CIFAR message */}
        {message && (
          <div style={{ marginTop: '16px', padding: '12px 16px', borderRadius: '10px', fontSize: '13px', fontWeight: '500', background: msgStyle[messageType]?.bg, border: `1px solid ${msgStyle[messageType]?.border}`, color: msgStyle[messageType]?.color }}>
            {message}
          </div>
        )}
      </div>

      {/* ═══════════════════════════════════════════════════════════════
          SECTION 2 — Custom ZIP Dataset Training
      ═══════════════════════════════════════════════════════════════ */}
      <div className="glass-panel" style={{ padding: '28px', marginBottom: '24px', border: '1px solid rgba(251,146,60,0.2)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '6px' }}>
          <h2 style={{ margin: 0, fontSize: '1.15rem' }}>📁 Train on Your Own ZIP Dataset</h2>
          <span style={{ fontSize: '11px', background: 'rgba(251,146,60,0.15)', color: '#fb923c', border: '1px solid #fb923c44', padding: '2px 10px', borderRadius: '999px', fontWeight: '700' }}>NEW</span>
        </div>
        <p style={{ color: '#374151', fontSize: '13px', marginBottom: '22px', lineHeight: 1.6 }}>
          Upload a <strong style={{ color: 'white' }}>.zip</strong> file containing your own cat and dog images.
          Give the run a title so you can track it. Name your folders <code style={{ background: 'rgba(0,0,0,0.3)', padding: '1px 6px', borderRadius: '4px', color: '#fb923c' }}>cat/</code> and{' '}
          <code style={{ background: 'rgba(0,0,0,0.3)', padding: '1px 6px', borderRadius: '4px', color: '#38bdf8' }}>dog/</code>,
          or include <em>"cat"</em> / <em>"dog"</em> in each filename.
        </p>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginBottom: '20px' }}>
          {/* Left: drop zone + title */}
          <div>
            {/* Title input */}
            <label style={{ color: '#374151', fontSize: '13px', display: 'block', marginBottom: '6px' }}>
              Run Title <span style={{ color: '#f87171' }}>*</span>
            </label>
            <input
              id="zip-title-input"
              type="text"
              placeholder='e.g. "My Pet Photos Round 1"'
              value={zipTitle}
              onChange={e => setZipTitle(e.target.value)}
              style={{
                width: '100%', boxSizing: 'border-box',
                background: 'rgba(219, 226, 222, 0.82)', border: '1px solid rgba(255,255,255,0.12)',
                borderRadius: '10px', padding: '10px 14px', color: 'black', fontSize: '14px',
                marginBottom: '16px', outline: 'none',
              }}
              onFocus={e => e.target.style.borderColor = '#fb923c'}
              onBlur={e => e.target.style.borderColor = 'rgba(255,255,255,0.12)'}
            />

            {/* ZIP drop zone */}
            <div
              id="zip-dropzone"
              onDrop={handleZipDrop}
              onDragOver={e => { e.preventDefault(); setIsDraggingZip(true); }}
              onDragLeave={() => setIsDraggingZip(false)}
              onClick={() => zipInputRef.current?.click()}
              style={{
                border: `2px dashed ${isDraggingZip ? '#fb923c' : zipFile ? '#34d39966' : 'rgba(251,146,60,0.4)'}`,
                borderRadius: '14px', padding: '24px', textAlign: 'center', cursor: 'pointer',
                background: isDraggingZip ? 'rgba(251,146,60,0.08)' : zipFile ? 'rgba(52,211,153,0.05)' : 'rgba(251,146,60,0.04)',
                transition: 'all 0.3s ease',
                transform: isDraggingZip ? 'scale(1.01)' : 'scale(1)',
                minHeight: '140px', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: '8px',
              }}
            >
              {zipPreviewing ? (
                <>
                  <div style={{ width: '32px', height: '32px', borderRadius: '50%', border: '3px solid #fb923c33', borderTopColor: '#fb923c', animation: 'spin 0.8s linear infinite' }} />
                  <p style={{ margin: 0, color: '#fb923c', fontSize: '14px', fontWeight: '600' }}>Analysing ZIP…</p>
                </>
              ) : zipFile && zipPreview ? (
                <>
                  <div style={{ fontSize: '2rem' }}>✅</div>
                  <p style={{ margin: 0, color: '#34d399', fontWeight: '700', fontSize: '14px' }}>{zipFile.name}</p>
                  <p style={{ margin: 0, color: '#374151', fontSize: '12px' }}>{fmtBytes(zipFile.size)} · click to change</p>
                </>
              ) : (
                <>
                  <div style={{ fontSize: '2.5rem' }}>📦</div>
                  <p style={{ margin: 0, color: 'white', fontWeight: '600', fontSize: '15px' }}>Drop your ZIP here</p>
                  <p style={{ margin: 0, color: '#374151', fontSize: '12px' }}>or click to browse · .zip files only</p>
                </>
              )}
            </div>
            <input ref={zipInputRef} type="file" accept=".zip" onChange={e => handleZipSelect(e.target.files[0])} style={{ display: 'none' }} />
          </div>

          {/* Right: naming guide + preview stats */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
            {/* Folder/filename guide */}
            <div style={{ background: 'rgba(251,146,60,0.06)', border: '1px solid rgba(251,146,60,0.15)', borderRadius: '12px', padding: '16px' }}>
              <p style={{ margin: '0 0 10px', fontWeight: '700', color: '#fb923c', fontSize: '13px' }}>📋 ZIP Naming Guide</p>
              <div style={{ fontSize: '12px', color: '#374151', lineHeight: 1.9 }}>
                <p style={{ margin: '0 0 6px', fontWeight: '600', color: 'white' }}>Option A — Folder names:</p>
                <code style={{ background: 'rgba(0,0,0,0.4)', padding: '4px 10px', borderRadius: '6px', display: 'block', marginBottom: '8px', fontSize: '11px', color: '#fbbf24' }}>
                  my_dataset.zip/<br />
                  {'  '}cat/ → 🐱 image1.jpg, image2.png…<br />
                  {'  '}dog/ → 🐶 photo1.jpg, photo2.jpg…
                </code>
                <p style={{ margin: '0 0 4px', fontWeight: '600', color: 'white' }}>Option B — Filenames:</p>
                <code style={{ background: 'rgba(0,0,0,0.4)', padding: '4px 10px', borderRadius: '6px', display: 'block', fontSize: '11px', color: '#fbbf24' }}>
                  cat_001.jpg, my_dog.png, kitten42.jpg…
                </code>
              </div>
            </div>

            {/* Preview stats — shown after ZIP analysis */}
            {zipPreview && (
              <div style={{ background: 'rgba(52,211,153,0.06)', border: '1px solid #34d39933', borderRadius: '12px', padding: '16px', animation: 'slideInUp 0.4s ease' }}>
                <p style={{ margin: '0 0 12px', fontWeight: '700', color: '#34d399', fontSize: '13px' }}>📊 Dataset Preview</p>
                <div style={{ display: 'flex', gap: '10px' }}>
                  <div style={{ flex: 1, background: 'rgba(251,146,60,0.1)', border: '1px solid #fb923c33', borderRadius: '10px', padding: '12px', textAlign: 'center' }}>
                    <div style={{ fontSize: '1.8rem', fontWeight: '800', color: '#fb923c' }}>{zipPreview.cat_count}</div>
                    <div style={{ fontSize: '11px', color: '#374151' }}>🐱 Cat Images</div>
                  </div>
                  <div style={{ flex: 1, background: 'rgba(56,189,248,0.1)', border: '1px solid #38bdf833', borderRadius: '10px', padding: '12px', textAlign: 'center' }}>
                    <div style={{ fontSize: '1.8rem', fontWeight: '800', color: '#38bdf8' }}>{zipPreview.dog_count}</div>
                    <div style={{ fontSize: '11px', color: '#374151' }}>🐶 Dog Images</div>
                  </div>
                  <div style={{ flex: 1, background: 'rgba(255,255,255,0.04)', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '10px', padding: '12px', textAlign: 'center' }}>
                    <div style={{ fontSize: '1.8rem', fontWeight: '800', color: 'white' }}>{zipPreview.total}</div>
                    <div style={{ fontSize: '11px', color: '#374151' }}>Total Used</div>
                  </div>
                </div>
                {zipPreview.skipped_count > 0 && (
                  <p style={{ margin: '10px 0 0', fontSize: '11px', color: '#fbbf24' }}>
                    ⚠️ {zipPreview.skipped_count} images skipped (no cat/dog label found)
                  </p>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Model type selector + Train button */}
        <div style={{ display: 'flex', gap: '14px', flexWrap: 'wrap', alignItems: 'center', marginBottom: '16px' }}>
          <div style={{ display: 'flex', gap: '8px' }}>
            {['CNN', 'QCNN'].map(t => (
              <button key={t}
                onClick={() => setZipModelType(t)}
                className="btn"
                style={{
                  background: zipModelType === t ? (t === 'CNN' ? 'linear-gradient(135deg,#059669,#10b981)' : 'linear-gradient(135deg,#7c3aed,#a78bfa)') : 'rgba(255,255,255,0.06)',
                  color: 'black', border: zipModelType === t ? '1px solid rgba(106, 83, 202, 0.12)' : '1px solid rgba(255,255,255,0.12)',
                  padding: '0.6em 1.4em', fontSize: '14px',
                }}>
                {t === 'QCNN' ? '⚛️ Hybrid QCNN' : '💻 Classical CNN'}
              </button>
            ))}
          </div>

          <button
            id="custom-train-btn"
            className="btn"
            onClick={startCustomTraining}
            disabled={!zipFile || !zipPreview?.total || !zipTitle.trim() || zipTraining || trainingStatus[`CatDog_${zipModelType}`]}
            style={{
              flex: 1, minWidth: '200px',
              background: 'linear-gradient(135deg,#b45309,#fb923c)',
              color: 'white', border: 'none',
              boxShadow: '0 4px 15px rgba(251,146,60,0.3)',
              opacity: (!zipFile || !zipPreview?.total || !zipTitle.trim()) ? 0.5 : 1,
            }}>
            {zipTraining
              ? <span style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><span style={{ display: 'inline-block', width: '16px', height: '16px', border: '2px solid #fff4', borderTopColor: '#fff', borderRadius: '50%', animation: 'spin 0.7s linear infinite' }} />Uploading…</span>
              : '🚀 Start Custom Training'}
          </button>
        </div>

        {/* ZIP message */}
        {zipMsg && (
          <div style={{ padding: '12px 16px', borderRadius: '10px', fontSize: '13px', fontWeight: '500', background: msgStyle[zipMsgType]?.bg, border: `1px solid ${msgStyle[zipMsgType]?.border}`, color: msgStyle[zipMsgType]?.color }}>
            {zipMsg}
          </div>
        )}
      </div>

      {/* ── Architecture Overview ── */}
      <div className="glass-panel" style={{ padding: '24px', marginBottom: '24px' }}>
        <h2 style={{ marginBottom: '16px', fontSize: '1.1rem' }}>🧠 Architecture Overview</h2>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px' }}>
          <div style={{ background: 'rgba(167,139,250,0.06)', borderRadius: '12px', padding: '16px', border: '1px solid #a78bfa22' }}>
            <p style={{ fontWeight: '700', color: '#a78bfa', marginBottom: '10px', fontSize: '15px' }}>⚛️ Hybrid QCNN</p>
            <ol style={{ margin: 0, paddingLeft: '18px', fontSize: '12px', color: '#374151', lineHeight: 2 }}>
              <li>3× Conv2D (RGB 64×64 → 32×8×8)</li>
              <li>Linear compression → 4 features</li>
              <li>PennyLane Quantum layer (4 qubits)</li>
              <li>BatchNorm → Linear(16) → 2 classes</li>
            </ol>
          </div>
          <div style={{ background: 'rgba(52,211,153,0.06)', borderRadius: '12px', padding: '16px', border: '1px solid #34d39922' }}>
            <p style={{ fontWeight: '700', color: '#34d399', marginBottom: '10px', fontSize: '15px' }}>💻 Classical CNN</p>
            <ol style={{ margin: 0, paddingLeft: '18px', fontSize: '12px', color: '#374151', lineHeight: 2 }}>
              <li>3× Conv2D + MaxPool (→ 128×8×8)</li>
              <li>Dropout(0.5) regularization</li>
              <li>FC 8192 → 256 → 2 classes</li>
              <li>Adam optimizer, CrossEntropyLoss</li>
            </ol>
          </div>
        </div>
      </div>

      {/* ── Model Registry ── */}
      <div className="glass-panel" style={{ padding: '28px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '20px' }}>
          <h2 style={{ margin: 0, fontSize: '1.15rem' }}>📊 CatDog Model Registry</h2>
          <span style={{ fontSize: '12px', color: '#374151' }}>{modelHistory.length} entries</span>
        </div>
        <div style={{ overflowX: 'auto' }}>
          <table className="table-modern">
            <thead>
              <tr><th>Model</th><th>Accuracy</th><th>Loss</th><th>Train Size</th><th>Mode</th><th>Trained At</th></tr>
            </thead>
            <tbody>
              {modelHistory.filter(m => m.accuracy < 95).length > 0
                ? modelHistory.filter(m => m.accuracy < 95).map(m => <ModelRow key={m.id} model={m} />)
                : (
                  <tr>
                    <td colSpan="6" style={{ textAlign: 'center', color: '#374151', padding: '50px 20px' }}>
                      <div style={{ fontSize: '3rem', marginBottom: '12px' }}>🐾</div>
                      <p style={{ margin: 0, fontSize: '15px' }}>No models with &lt; 95% accuracy.</p>
                      <p style={{ margin: '4px 0 0', fontSize: '12px' }}>Models with 95%+ accuracy are hidden.</p>
                    </td>
                  </tr>
                )}
            </tbody>
          </table>
        </div>
      </div>

      <style>{`
        @keyframes spin      { from{transform:rotate(0deg)} to{transform:rotate(360deg)} }
        @keyframes shimmer   { 0%{left:-100%} 100%{left:200%} }
        @keyframes pulse-tip { 0%,100%{opacity:1;transform:translateY(-50%) scale(1)} 50%{opacity:.6;transform:translateY(-50%) scale(.7)} }
        @keyframes slideInUp { from{opacity:0;transform:translateY(16px)} to{opacity:1;transform:translateY(0)} }
        input[type=text]::placeholder { color: rgba(255,255,255,0.25); }
        @media(max-width:768px) {
          .progress-grid, .zip-grid { grid-template-columns: 1fr !important; }
        }
      `}</style>
    </div>
  );
};

export default CatDogTraining;
