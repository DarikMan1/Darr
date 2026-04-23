import React, { useState, useEffect } from 'react';

const DataEfficiencyLab = () => {
    const [trainSize, setTrainSize] = useState(500);
    const [history, setHistory] = useState([]);
    const [isTraining, setIsTraining] = useState({ QCNN: false, CNN: false });

    const fetchHistory = async () => {
        const res = await fetch('http://127.0.0.1:8000/api/lab-results/');
        const data = await res.json();
        setHistory(data);
    };

    const getBestScore = (type) => {
        const scores = history.filter(h => h.model_type === type && h.accuracy < 95).map(h => h.accuracy);
        return scores.length > 0 ? Math.max(...scores).toFixed(2) : "0.00";
    };

    const startExperiment = async (type) => {
        await fetch('http://127.0.0.1:8000/api/train/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model_type: type, train_size: trainSize, is_lab: true }),
        });
        setIsTraining(prev => ({ ...prev, [type]: true }));
    };

    useEffect(() => {
        fetchHistory();
        const interval = setInterval(async () => {
            const res = await fetch('http://127.0.0.1:8000/api/status/');
            const status = await res.json();
            if ((isTraining.QCNN && !status.QCNN) || (isTraining.CNN && !status.CNN)) fetchHistory();
            setIsTraining(status);
        }, 3000);
        return () => clearInterval(interval);
    }, [isTraining]);

    return (
        <div className="animate-in">
            <h1 className="gradient-text">📊 Data Efficiency Lab</h1>
            <p style={{ color: '#374151', marginBottom: '30px' }}>Analyze how models perform with limited data. Quantum circuits are theoretically more data-efficient.</p>

            <div style={{ display: 'flex', gap: '20px', marginBottom: '30px' }}>
                <div className="glass-panel" style={{ flex: 1, padding: '20px', textAlign: 'center', borderTop: '4px solid var(--primary)' }}>
                    <h4 style={{ margin: '0 0 10px 0', color: 'var(--primary-hover)' }}>Best QCNN Accuracy</h4>
                    <span style={{ fontSize: '2.5rem', fontWeight: 'bold' }}>{getBestScore('QCNN')}%</span>
                </div>
                <div className="glass-panel" style={{ flex: 1, padding: '20px', textAlign: 'center', borderTop: '4px solid var(--secondary)' }}>
                    <h4 style={{ margin: '0 0 10px 0', color: 'var(--secondary-hover)' }}>Best CNN Accuracy</h4>
                    <span style={{ fontSize: '2.5rem', fontWeight: 'bold' }}>{getBestScore('CNN')}%</span>
                </div>
            </div>

            <div className="glass-panel" style={{ padding: '30px', marginBottom: '40px' }}>
                <h3 style={{ marginTop: 0 }}>Step 1: Select Training Sample Size</h3>
                <div style={{ display: 'flex', alignItems: 'center', gap: '30px' }}>
                    <input 
                        type="range" min="100" max="5000" step="100" 
                        value={trainSize} onChange={(e) => setTrainSize(e.target.value)}
                        style={{ flex: 1, accentColor: 'var(--primary)' }}
                    />
                    <div style={{ fontSize: '1.5rem', fontWeight: 'bold', minWidth: '100px', padding: '10px 20px', background: 'rgba(99,102,241,0.08)', borderRadius: '8px', border: '1px solid rgba(99,102,241,0.12)', color: 'var(--text-light)' }}>
                        {trainSize} <span style={{fontSize: '0.9rem', color: '#374151'}}>imgs</span>
                    </div>
                </div>
            </div>

            <div style={{ display: 'flex', gap: '20px', marginBottom: '50px' }}>
                <button 
                    className="btn btn-primary"
                    onClick={() => startExperiment('QCNN')} 
                    disabled={isTraining.QCNN}
                    style={{ flex: 1, padding: '1rem', color: 'white' }}
                >
                    {isTraining.QCNN ? '⚛️ Training QCNN...' : '⚛️ Run QCNN Experiment'}
                </button>
                <button 
                    className="btn btn-secondary"
                    onClick={() => startExperiment('CNN')} 
                    disabled={isTraining.CNN}
                    style={{ flex: 1, padding: '1rem' }}
                >
                    {isTraining.CNN ? '💻 Training CNN...' : '💻 Run CNN Experiment'}
                </button>
            </div>

            <h2>Inference Benchmarks</h2>
            <div className="glass-panel" style={{ padding: '20px', overflowX: 'auto' }}>
                <table className="table-modern">
                    <thead>
                        <tr>
                            <th>Model</th>
                            <th>Sample Size</th>
                            <th>Test Accuracy</th>
                            <th>Timestamp</th>
                        </tr>
                    </thead>
                    <tbody>
                        {history.length > 0 ? history.map(row => (
                            <tr key={row.id}>
                                <td>{row.model_type === 'QCNN' ? '⚛️ QCNN' : '💻 CNN'}</td>
                                <td style={{ fontWeight: 'bold' }}>{row.train_size}</td>
                                <td style={{ color: row.model_type === 'QCNN' ? 'var(--primary-hover)' : 'var(--secondary-hover)', fontWeight: 'bold' }}>{row.accuracy.toFixed(2)}%</td>
                                <td style={{ color: '#374151' }}>{new Date(row.timestamp).toLocaleTimeString()}</td>
                            </tr>
                        )) : (
                            <tr>
                                <td colSpan="4" style={{ textAlign: 'center', color: '#374151', padding: '30px' }}>Run an experiment to see benchmarks</td>
                            </tr>
                        )}
                    </tbody>
                </table>
            </div>
        </div>
    );
};

export default DataEfficiencyLab;