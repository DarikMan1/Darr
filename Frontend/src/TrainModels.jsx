import React, { useState, useEffect } from 'react';

const TrainModels = () => {
    const [history, setHistory] = useState([]);
    const [isTraining, setIsTraining] = useState({ QCNN: false, CNN: false });
    const [message, setMessage] = useState('');

    const fetchHistory = async () => {
        try {
            const response = await fetch('http://127.0.0.1:8000/api/models/');
            const data = await response.json();
            setHistory(data);
        } catch (error) {
            console.error('Error fetching history:', error);
        }
    };

    const checkStatus = async () => {
        try {
            const response = await fetch('http://127.0.0.1:8000/api/status/');
            const statusData = await response.json();
            
            // If a model was training and now it's not, refresh the history
            if ((isTraining.QCNN && !statusData.QCNN) || (isTraining.CNN && !statusData.CNN)) {
                fetchHistory();
                setMessage('Training session complete!');
            }
            
            setIsTraining(statusData);
        } catch (error) {
            console.error('Error checking status:', error);
        }
    };

    useEffect(() => {
        fetchHistory();
    }, []);

    // Effect to poll status every 3 seconds if any model is training
    useEffect(() => {
        let interval;
        if (isTraining.QCNN || isTraining.CNN) {
            interval = setInterval(checkStatus, 3000);
        } else {
            // Still check status occasionally to see if history needs a refresh
            interval = setInterval(checkStatus, 10000);
        }
        return () => clearInterval(interval);
    }, [isTraining]);

    const startTraining = async (type) => {
        setMessage(`Initializing ${type} training...`);
        try {
            const response = await fetch('http://127.0.0.1:8000/api/train/', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model_type: type }),
            });
            const data = await response.json();
            setMessage(data.message);
            // Immediately update local state to start polling
            setIsTraining(prev => ({ ...prev, [type]: true }));
        } catch (error) {
            setMessage(`Failed to start ${type} training.`);
        }
    };

    return (
        <div className="animate-in">
            <div style={{ marginBottom: '40px', textAlign: 'center' }}>
                <h1 className="gradient-text">Model Training Control Center</h1>
                <p style={{ color: '#374151' }}>Trigger training for the QCNN and CNN models. Best weights are automatically saved to SQLite.</p>
            </div>
            
            <div className="glass-panel" style={{ padding: '30px', display: 'flex', gap: '20px', marginBottom: '30px', justifyContent: 'center' }}>
                <button 
                    className="btn btn-primary"
                    onClick={() => startTraining('QCNN')} 
                    disabled={isTraining.QCNN}
                >
                    {isTraining.QCNN ? '⚛️ QCNN Training...' : '⚛️ Train Hybrid QCNN'}
                </button>
                <button 
                    className="btn btn-secondary"
                    onClick={() => startTraining('CNN')} 
                    disabled={isTraining.CNN}
                >
                    {isTraining.CNN ? '💻 CNN Training...' : '💻 Train Classical CNN'}
                </button>
                <button 
                    className="btn btn-outline"
                    onClick={fetchHistory}
                >
                    🔄 Refresh Scores
                </button>
            </div>

            {message && <p className="glass-panel" style={{ padding: '15px', color: 'var(--primary-hover)', fontWeight: 'bold', textAlign: 'center' }}>{message}</p>}

            <h2 style={{ marginTop: '40px', marginBottom: '20px' }}>Model Registry History</h2>
            <div className="glass-panel" style={{ padding: '20px', overflowX: 'auto' }}>
                <table className="table-modern">
                    <thead>
                        <tr>
                            <th>Type</th>
                            <th>Accuracy (%)</th>
                            <th>Loss</th>
                            <th>Trained At</th>
                            <th>Storage Path</th>
                        </tr>
                    </thead>
                    <tbody>
                        {history.length > 0 ? history.map((model) => (
                            <tr key={model.id}>
                                <td style={{ fontWeight: 'bold' }}>
                                    {model.model_type === 'QCNN' ? '⚛️ QCNN' : '💻 CNN'}
                                </td>
                                <td style={{ color: 'var(--secondary-hover)', fontWeight: 'bold' }}>
                                    {model.accuracy.toFixed(2)}%
                                </td>
                                <td>{model.loss.toFixed(4)}</td>
                                <td style={{ color: '#374151' }}>{new Date(model.timestamp).toLocaleString()}</td>
                                <td style={{ fontSize: '12px', color: '#374151' }}><code style={{background:'rgba(99,102,241,0.08)', padding:'2px 6px', borderRadius:'4px', color:'var(--primary)'}}>{model.path}</code></td>
                            </tr>
                        )) : (
                            <tr>
                                <td colSpan="5" style={{ textAlign: 'center', color: '#374151', padding: '30px' }}>No models trained yet. Click a button above!</td>
                            </tr>
                        )}
                    </tbody>
                </table>
            </div>
        </div>
    );
};

export default TrainModels;