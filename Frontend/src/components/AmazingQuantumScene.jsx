import React, { useRef, useMemo } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import * as THREE from 'three';

const ParticleRing = ({ count, radius, color, speed, rotationAxis, tilt }) => {
  const ref = useRef();
  
  const positions = useMemo(() => {
    const pos = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const angle = (i / count) * Math.PI * 2;
      pos[i * 3] = Math.cos(angle) * radius + (Math.random() - 0.5) * 0.8;
      pos[i * 3 + 1] = (Math.random() - 0.5) * 0.8;
      pos[i * 3 + 2] = Math.sin(angle) * radius + (Math.random() - 0.5) * 0.8;
    }
    return pos;
  }, [count, radius]);

  useFrame((state, delta) => {
    if (ref.current) {
      if (rotationAxis === 'x') ref.current.rotation.x += delta * speed;
      if (rotationAxis === 'y') ref.current.rotation.y += delta * speed;
      if (rotationAxis === 'z') ref.current.rotation.z += delta * speed;
    }
  });

  return (
    <group rotation={tilt}>
      <points ref={ref}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" count={positions.length / 3} array={positions} itemSize={3} />
        </bufferGeometry>
        <pointsMaterial size={0.04} color={color} transparent opacity={0.8} />
      </points>
    </group>
  );
};

const QuantumCore = () => {
  const coreRef = useRef();

  useFrame((state, delta) => {
    if (coreRef.current) {
      coreRef.current.rotation.y += delta * 0.3;
      coreRef.current.rotation.x += delta * 0.15;
    }
  });

  return (
    <group ref={coreRef}>
      {/* Central Core Outer Wireframe */}
      <mesh>
        <icosahedronGeometry args={[1.5, 1]} />
        <meshStandardMaterial color="#0ea5e9" wireframe={true} />
      </mesh>
      {/* Inner Energy Sphere */}
      <mesh>
        <sphereGeometry args={[1, 32, 32]} />
        <meshStandardMaterial color="#8b5cf6" emissive="#8b5cf6" emissiveIntensity={0.5} transparent opacity={0.6} />
      </mesh>
    </group>
  );
};

export default function AmazingQuantumScene() {
  return (
    <div style={{ position: 'fixed', top: 0, left: 0, width: '100vw', height: '100vh', zIndex: -1, background: '#0b0f19' }}>
      <Canvas camera={{ position: [0, 0, 10], fov: 45 }}>
        <ambientLight intensity={0.5} />
        <pointLight position={[10, 10, 10]} intensity={2} color="#38bdf8" />
        <pointLight position={[-10, -10, -10]} intensity={1.5} color="#8b5cf6" />
        
        <QuantumCore />
        
        {/* Orbital Particle Rings */}
        <ParticleRing count={800} radius={3.5} color="#38bdf8" speed={0.5} rotationAxis="z" tilt={[0, 0, 0]} />
        <ParticleRing count={800} radius={4.5} color="#10b981" speed={-0.3} rotationAxis="y" tilt={[Math.PI / 4, 0, 0]} />
        <ParticleRing count={800} radius={5.5} color="#8b5cf6" speed={0.4} rotationAxis="z" tilt={[0, Math.PI / 3, 0]} />
        
        {/* Deep Background Starfield equivalent */}
        <ParticleRing count={2000} radius={20} color="#ffffff" speed={0.02} rotationAxis="y" tilt={[0, 0, 0]} />
      </Canvas>
    </div>
  );
}
