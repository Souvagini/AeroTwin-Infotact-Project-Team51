import { useMemo } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { BoxGeometry } from "three";

// Placeholder turbine blade, not an engineering model.
function Blade() {
  const geometry = useMemo(() => {
    // width, height, depth, then segments along each (more = smoother)
    const g = new BoxGeometry(1.2, 3, 0.15, 20, 40, 2);
    const p = g.attributes.position; // the geometry's points

    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i);
      const y = p.getY(i);

      const s = (y + 1.5) / 3; // height: 0 = bottom, 1 = tip
      const width = 1 - 0.4 * s; // taper: tip is 40% narrower

      // airfoil: thickest about a third of the way across
      const c = Math.max(0, (x + 0.6) / 1.2);
      const thick = 2.6 * Math.sqrt(c) * (1 - c);

      const camber = 0.25 * (1 - (x / 0.6) ** 2); // curve
      const nx = x * width;
      const nz = (p.getZ(i) * thick + camber) * width;

      const a = s * 0.6; // twist, in radians

      p.setXYZ(
          i,
          nx * Math.cos(a) - nz * Math.sin(a),
          y,
          nx * Math.sin(a) + nz * Math.cos(a)
      );
    }

    g.computeVertexNormals(); // recalculate how light hits the surface
    return g;
  }, []); // build the shape only once

  return (
      <mesh geometry={geometry}>
        <meshStandardMaterial color="#9aa4ad" metalness={0.2} roughness={0.5} />
      </mesh>
  );
}

export default function App() {
  return (
      <div style={{ width: "100%", height: "100vh", background: "#111" }}>
        <Canvas camera={{ position: [0, 0, 5], fov: 45 }}>
          <ambientLight intensity={0.6} />
          <directionalLight position={[3, 4, 5]} intensity={2} />
          <directionalLight position={[-3, 2, -5]} intensity={1.5} />
          <Blade />
          <OrbitControls />
        </Canvas>
      </div>
  );
}