import React, { useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { Float, Stars, Sphere } from '@react-three/drei';

function QuantumCore() {
  const coreRef = useRef();
  
  useFrame((state, delta) => {
    if (coreRef.current) {
      coreRef.current.rotation.y += delta * 0.5;
      coreRef.current.rotation.x += delta * 0.2;
    }
  });

  return (
    <group ref={coreRef}>
      <Float speed={2} rotationIntensity={1} floatIntensity={2}>
        <Sphere args={[1.5, 32, 32]} scale={1.2}>
          <meshStandardMaterial
            color="#0ea5e9"
            attach="material"
            roughness={0.2}
            metalness={0.8}
            wireframe={true}
          />
        </Sphere>
      </Float>

      {/* Orbiting Electrons / Qubits */}
      {[0, 1, 2].map((index) => {
        const offset = index * ((Math.PI * 2) / 3);
        return <Electron key={index} offset={offset} color={index === 0 ? '#38bdf8' : index === 1 ? '#818cf8' : '#10b981'} />;
      })}
    </group>
  );
}

function Electron({ offset, color }) {
  const ref = useRef();
  
  useFrame((state) => {
    if (!ref.current) return;
    const time = state.clock.getElapsedTime();
    const speed = 1.5;
    const radius = 3.5;
    
    // Complex orbital paths
    ref.current.position.x = Math.sin(time * speed + offset) * radius;
    ref.current.position.y = Math.cos(time * speed * 0.8 + offset) * (radius * 0.5);
    ref.current.position.z = Math.cos(time * speed + offset) * radius;
  });

  return (
    <mesh ref={ref}>
      <sphereGeometry args={[0.2, 16, 16]} />
      <meshStandardMaterial color={color} emissive={color} emissiveIntensity={2} />
    </mesh>
  );
}

export default function QuantumScene() {
  return (
    <div style={{ position: 'fixed', top: 0, left: 0, width: '100vw', height: '100vh', zIndex: -1 }}>
      <Canvas camera={{ position: [0, 0, 8], fov: 45 }}>
        <color attach="background" args={['#0b0f19']} />
        <ambientLight intensity={0.5} />
        <directionalLight position={[10, 10, 5]} intensity={1} />
        <pointLight position={[-10, -10, -5]} intensity={0.5} color="#818cf8" />
        
        <Stars radius={100} depth={50} count={1000} factor={4} saturation={0} fade speed={1} />
        
        <QuantumCore />
      </Canvas>
    </div>
  );
}
