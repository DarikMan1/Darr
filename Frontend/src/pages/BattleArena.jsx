import React, { useRef, useState, useEffect, useMemo } from 'react'; // Keep useMemo for winner logic
import ModelResultCard from './ModelResultCard'; // Import the new component

const BattleArena = () => {
    const canvasRef = useRef(null);
    const [isDrawing, setIsDrawing] = useState(false);
    const [results, setResults] = useState(null);
    const [loading, setLoading] = useState(false);

    const winner = useMemo(() => {
        if (!results) return null;
        if (results.QCNN?.error && results.CNN?.error) return null;
        if (results.QCNN?.error) return 'CNN';
        if (results.CNN?.error) return 'QCNN';
        return results.QCNN.confidence > results.CNN.confidence ? 'QCNN' : 'CNN';
    }, [results]);

    useEffect(() => {
        const canvas = canvasRef.current;
        const ctx = canvas.getContext('2d');
        ctx.lineWidth = 22; // Thicker lines to better match MNIST stroke proportions at 28x28
        ctx.lineCap = 'round';
        ctx.strokeStyle = 'white';
        // Initial background fill (MNIST-style: white digit on black background)
        ctx.fillStyle = 'black';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
    }, []);

    const startDrawing = (e) => {
        const rect = canvasRef.current.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const ctx = canvasRef.current.getContext('2d');
        ctx.beginPath();
        ctx.moveTo(x, y);
        setIsDrawing(true);
    };

    const draw = (e) => {
        if (!isDrawing) return;
        const rect = canvasRef.current.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const ctx = canvasRef.current.getContext('2d');
        ctx.lineTo(x, y);
        ctx.stroke();
    };

    const stopDrawing = () => {
        setIsDrawing(false);
    };

    const clearCanvas = () => {
        const canvas = canvasRef.current;
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = 'black';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        setResults(null);
    };

    const handlePredict = async () => {
        setLoading(true);
        const canvas = canvasRef.current;
        const imageData = canvas.toDataURL('image/png');

        try {
            const response = await fetch('http://127.0.0.1:8000/api/predict/', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: imageData }),
            });
            const data = await response.json();
            setResults(data);
        } catch (error) {
            console.error('Prediction error:', error);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="animate-in">
            <div style={{ textAlign: 'center', marginBottom: '3rem' }}>
                <h1 className="gradient-text">⚛️ Quantum vs Classical Battle Arena 💻</h1>
                <p style={{ color: '#374151', fontSize: '1.1rem' }}>Draw a digit (0-9) in the black box and see which model identifies it faster and better!</p>
            </div>

            <div style={{ display: 'flex', gap: '40px', flexWrap: 'wrap', justifyContent: 'center' }}>
                <div className="glass-panel" style={{ padding: '30px', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                    <canvas
                        ref={canvasRef}
                        width={280}
                        height={280}
                        style={{ border: '4px solid var(--glass-border)', borderRadius: '12px', cursor: 'crosshair', backgroundColor: 'black', boxShadow: '0 8px 32px rgba(0,0,0,0.5)', marginBottom: '20px' }}
                        onMouseDown={startDrawing}
                        onMouseMove={draw}
                        onMouseUp={stopDrawing}
                        onMouseLeave={stopDrawing}
                    />
                    <div style={{ display: 'flex', gap: '15px' }}>
                        <button className="btn btn-outline" onClick={clearCanvas}>Clear Pad</button>
                        <button 
                            className="btn btn-primary"
                            onClick={handlePredict} 
                            disabled={loading}
                            style={{ color: 'white' }}
                        >
                            {loading ? '🔮 Analyzing...' : '✨ Predict Digit'}
                        </button>
                    </div>
                </div>

                <div style={{ flex: 1, minWidth: '350px', display: 'flex', flexDirection: 'column', gap: '20px' }}>
                    {results ? (
                        <>
                            <ModelResultCard title=" Hybrid QCNN" data={results.QCNN} color="var(--primary-hover)" isWinner={winner === 'QCNN'} />
                            <ModelResultCard title=" Classical CNN" data={results.CNN} color="var(--secondary-hover)" isWinner={winner === 'CNN'} />
                        </>
                    ) : (
                        <div className="glass-panel" style={{ padding: '60px', textAlign: 'center', border: '2px dashed var(--glass-border)', color: '#374151', height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                            <div>
                                <div style={{ fontSize: '3rem', marginBottom: '1rem', opacity: 0.5 }}>🤖</div>
                                Results will appear here after you draw and click Predict
                            </div>
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
};

export default BattleArena;