import React from 'react';

const ModelResultCard = ({ title, data, color, isWinner }) => {
    if (!data) return null;
    if (data.error) return (
        <div style={{ border: '1px solid #ff4d4f', padding: '15px', borderRadius: '8px', backgroundColor: '#fff2f0', color: '#333' }}>
            <strong>{title}:</strong> {data.error}
        </div>
    );

    const healthPercent = data.confidence * 100;

    return (
        <div className="glass-panel" style={{
            border: `1px solid ${isWinner ? color : 'var(--glass-border)'}`,
            padding: '24px',
            transform: isWinner ? 'scale(1.02)' : 'scale(1)',
            boxShadow: isWinner ? `0 0 25px ${color}33, inset 0 0 10px ${color}11` : 'var(--glass-shadow)',
            transition: 'all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275)'
        }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '15px' }}>
                <h3 style={{ margin: 0, color: color, fontSize: '1.4rem' }}>{title} {isWinner && '🏆'}</h3>
                <span style={{ fontSize: '13px', background: 'rgba(99,102,241,0.08)', padding: '4px 10px', borderRadius: '12px', color: '#374151', border: '1px solid rgba(99,102,241,0.12)' }}>
                    ⏱️ {data.inference_time_ms}ms
                </span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: '25px', marginTop: '10px' }}>
                <div style={{ 
                    fontSize: '4.5rem', 
                    fontWeight: '800', 
                    lineHeight: '1',
                    background: `linear-gradient(135deg, #1e1b4b, ${color})`,
                    WebkitBackgroundClip: 'text',
                    WebkitTextFillColor: 'transparent',
                    filter: `drop-shadow(0 0 10px ${color}66)`
                }}>
                    {data.prediction}
                </div>
                <div style={{ flex: 1 }}>
                    <div style={{ fontSize: '12px', marginBottom: '8px', color: '#374151', display: 'flex', justifyContent: 'space-between', fontWeight: '600' }}>
                        <span>CONFIDENCE</span>
                        <span style={{ color: color }}>{healthPercent.toFixed(1)}%</span>
                    </div>
                    <div style={{
                        width: '100%',
                        backgroundColor: 'rgba(99,102,241,0.08)',
                        height: '12px',
                        borderRadius: '6px',
                        overflow: 'hidden',
                        border: '1px solid rgba(99,102,241,0.12)'
                    }}>
                        <div style={{
                            width: `${healthPercent}%`,
                            background: `linear-gradient(90deg, transparent, ${color})`,
                            backgroundColor: color,
                            height: '100%',
                            boxShadow: `0 0 15px ${color}`,
                            transition: 'width 1s cubic-bezier(0.175, 0.885, 0.32, 1.275)'
                        }}></div>
                    </div>
                </div>
            </div>
            
            {isWinner && <div style={{marginTop: '15px', color: color, fontSize: '0.85rem', fontWeight: '600', textAlign: 'right', animation: 'fadeUp 0.5s ease forwards'}}>Most Confident Prediction ✨</div>}
        </div>
    );
};

export default ModelResultCard;