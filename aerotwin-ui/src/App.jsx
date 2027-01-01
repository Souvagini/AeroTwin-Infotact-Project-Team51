import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, useGLTF } from "@react-three/drei";
import * as THREE from "three";
import gsap from "gsap";
import Rotor, { HOME_CAMERA } from "./Rotor.jsx";
import {
    T_END, getBounds, getTemperatures, temperaturesToColors, loadTemperatureFrames, frameAt,
    loadSensors, sensorValueAt, tempToColor,
} from "./temperature.js";

// ---- 1. Read the collocation points -------------------------------------------------------
// The Python script writes collocation_points.csv with the columns  index,x,y,z,xn,yn,zn.
// We need the x, y, z columns (the blade's own coordinates, so they line up with the mesh).
// Three.js wants one flat array: [x0, y0, z0, x1, y1, z1, ...]
async function loadPoints(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Could not load ${url} (HTTP ${res.status})`);

    const lines = (await res.text()).trim().split("\n");
    const header = lines[0].trim().split(",");
    const [ix, iy, iz] = ["x", "y", "z"].map((name) => header.indexOf(name));
    if (ix < 0 || iy < 0 || iz < 0) throw new Error("CSV needs columns named x, y and z");

    const positions = new Float32Array((lines.length - 1) * 3);
    for (let i = 1; i < lines.length; i++) {
        const cols = lines[i].split(",");
        positions[(i - 1) * 3] = Number(cols[ix]);
        positions[(i - 1) * 3 + 1] = Number(cols[iy]);
        positions[(i - 1) * 3 + 2] = Number(cols[iz]);
    }
    if (positions.some(Number.isNaN)) throw new Error("CSV contains a value that is not a number");
    return positions;
}

// ---- 2. The blade (loaded from the mesh file) ---------------------------------------------
// Same mesh the points were generated inside, so the two always match.
// Translucent, so we can see the points that sit inside it.
function useBladeGeometry() {
    const gltf = useGLTF("/blade.glb");
    return useMemo(() => {
        let found = null;
        gltf.scene.traverse((obj) => {
            if (obj.isMesh && !found) found = obj.geometry;
        });
        if (!found) throw new Error("blade.glb contains no mesh");
        found.computeVertexNormals(); // so light shades the surface properly
        return found;
    }, [gltf]);
}

function Blade({ opacity }) {
    const geometry = useBladeGeometry();

    return (
        <mesh geometry={geometry}>
            <meshStandardMaterial
                color="#9aa4ad"
                metalness={0.2}
                roughness={0.5}
                transparent
                opacity={opacity}
                depthWrite={false} // translucent surfaces should not hide what is behind them
                side={THREE.DoubleSide}
            />
        </mesh>
    );
}

// ---- 3. The collocation points ------------------------------------------------------------
// <points> draws one dot per vertex. We give it the flat array from loadPoints().
function CollocationPoints({ positions, colors, size, reveal = 1 }) {
    const geom = useRef();
    // reveal 0..1 shows only the first part of the list. The points are in random order, so
    // growing it looks like the random points being generated.
    useEffect(() => {
        if (geom.current) geom.current.setDrawRange(0, Math.floor((positions.length / 3) * reveal));
    }, [reveal, positions]);
    return (
        // renderOrder={1} + transparent: draw the points AFTER the translucent blade, so the blade
        // does not wash them out. Without this the points look dull behind the blade's surface.
        <points renderOrder={1}>
            <bufferGeometry ref={geom}>
                <bufferAttribute attach="attributes-position" args={[positions, 3]} />
                {/* one colour per point = the heatmap; new array each time t changes */}
                <bufferAttribute attach="attributes-color" args={[colors, 3]} />
            </bufferGeometry>
            <pointsMaterial vertexColors size={size} sizeAttenuation transparent depthWrite={false} />
        </points>
    );
}

// ---- 3b. Sensor markers (leader's 8 mock sensors) ------------------------------------------
// Sensor x,y,z are normalised 0..1. PROVISIONAL mapping: stretch each axis over the points' own
// bounding box. Not verified against Manshoo's geometry (some markers land outside the blade).
function RotorView(props) {
    const geometry = useBladeGeometry();
    return <Rotor geometry={geometry} {...props} />;
}

function Sensors({ data, bounds, time }) {
    return data.sensors.map((s) => {
        const pos = s.coord.map((c, k) => bounds.min[k] + c * (bounds.max[k] - bounds.min[k]));
        const v = sensorValueAt(s, time);
        const color = "#" + tempToColor((v - data.min) / (data.max - data.min)).getHexString();
        return (
            <mesh key={s.id} position={pos} renderOrder={2}>
                <sphereGeometry args={[0.05, 20, 20]} />
                <meshBasicMaterial color={color} />
            </mesh>
        );
    });
}

// ---- 4. The page --------------------------------------------------------------------------
export default function App() {
    const [positions, setPositions] = useState(null);
    const [error, setError] = useState(null);
    const [view, setView] = useState("rotor"); // "rotor" = full wheel, "single" = one blade
    const [selected, setSelected] = useState(null); // which blade of the rotor is chosen
    const [reveal, setReveal] = useState(1); // 0..1, how much of the point list is shown
    const [showBlade, setShowBlade] = useState(true);
    const [showPoints, setShowPoints] = useState(true);
    const [bladeOpacity, setBladeOpacity] = useState(0.15);
    const [pointSize, setPointSize] = useState(0.03);
    const [time, setTime] = useState(0); // simulation time in seconds, 0 to T_END
    const [playing, setPlaying] = useState(false);
    const [sensorData, setSensorData] = useState(null); // leader's 8 sensor predictions
    const [showSensors, setShowSensors] = useState(true);
    const [real, setReal] = useState(null); // real predictions from public/temperatures.json, if present

    // Playback: while playing, move time forward by the real time that passed (1 s = 1 s).
    useEffect(() => {
        if (!playing) return;
        let last = performance.now();
        let id;
        const tick = (now) => {
            const dt = Math.max(0, (now - last) / 1000); // never go backwards
            last = now;
            let done = false;
            setTime((t) => {
                const next = t + dt;
                if (next >= T_END) { done = true; return T_END; }
                return next;
            });
            if (done) setPlaying(false);
            else id = requestAnimationFrame(tick);
        };
        id = requestAnimationFrame(tick);
        return () => cancelAnimationFrame(id);
    }, [playing]);

    const play = () => { if (time >= T_END) setTime(0); setPlaying(true); };
    const reset = () => { setPlaying(false); setTime(0); };

    useEffect(() => {
        loadPoints("/collocation_points.csv").then(setPositions).catch((e) => setError(e.message));
    }, []);

    useEffect(() => {
        loadSensors("/temperature_predictions.csv").then(setSensorData).catch((e) => setError(e.message));
    }, []);

    // Once the points are loaded, look for real predictions (silently falls back to the stand-in).
    useEffect(() => {
        if (!positions) return;
        loadTemperatureFrames("/temperatures.json", positions.length / 3)
            .then(setReal)
            .catch((e) => setError(e.message));
    }, [positions]);

    // Whenever the points or the time change: temperature per point -> colour per point.
    const bounds = useMemo(() => (positions ? getBounds(positions) : null), [positions]);
    const colors = useMemo(() => {
        if (!positions) return null;
        const temps = real ? frameAt(real, time) : getTemperatures(positions, time, bounds);
        return temperaturesToColors(temps);
    }, [positions, bounds, time, real]);

    // Choosing a blade: wait for it to lift out, then let the random points appear (GSAP).
    const pick = useCallback((k) => setSelected(k), []);
    useEffect(() => {
        if (selected == null) { setReveal(0); return; }
        const o = { v: 0 };
        setReveal(0);
        const tween = gsap.to(o, { v: 1, duration: 1.6, delay: 0.9, ease: "power2.out",
            onUpdate: () => setReveal(o.v) });
        return () => tween.kill();
    }, [selected]);

    const status = error
        ? `Error: ${error}`
        : positions
            ? `${(positions.length / 3).toLocaleString()} collocation points`
            : "Loading points...";

    return (
        <div style={{ position: "relative", width: "100%", height: "100%" }}>
            <Canvas key={view} camera={{ position: view === "rotor" ? HOME_CAMERA.toArray() : [0, 0, 5], fov: 45 }}
                    onPointerMissed={() => view === "rotor" && setSelected(null)}>
                <ambientLight intensity={0.8} />
                <directionalLight position={[3, 4, 5]} intensity={2.2} />
                <directionalLight position={[-3, 2, -5]} intensity={1.5} />
                <directionalLight position={[0, -4, 6]} intensity={1} />
                {view === "rotor" ? (
                    <Suspense fallback={null}>
                        <RotorView selected={selected} onSelect={pick} selectedOpacity={bladeOpacity}>
                            {showPoints && positions && (
                                <CollocationPoints positions={positions} colors={colors} size={pointSize} reveal={reveal} />
                            )}
                            {showSensors && sensorData && bounds && <Sensors data={sensorData} bounds={bounds} time={time} />}
                        </RotorView>
                    </Suspense>
                ) : (
                    <>
                        <Suspense fallback={null}>{showBlade && <Blade opacity={bladeOpacity} />}</Suspense>
                        {showPoints && positions && <CollocationPoints positions={positions} colors={colors} size={pointSize} />}
                        {showSensors && sensorData && bounds && <Sensors data={sensorData} bounds={bounds} time={time} />}
                    </>
                )}
                <OrbitControls makeDefault />
            </Canvas>

            <div
                style={{
                    position: "absolute", top: 12, left: 12, padding: "10px 14px",
                    background: "rgba(20,20,24,0.85)", color: "#eee", borderRadius: 8,
                    font: "14px system-ui, sans-serif", display: "grid", gap: 6,
                }}
            >
                <strong>AeroTwin: heat over time</strong>
                <div style={{ display: "flex", gap: 6 }}>
                    <button onClick={() => { setView("rotor"); setSelected(null); }} disabled={view === "rotor"}>Rotor</button>
                    <button onClick={() => { setView("single"); setSelected(null); }} disabled={view === "single"}>Single blade</button>
                </div>
                {view === "rotor" && (
                    <span style={{ fontSize: 12 }}>
            {selected == null ? "Click a blade to inspect it" : `Blade ${selected + 1} of 16`}
                        {selected != null && (
                            <button style={{ marginLeft: 8 }} onClick={() => setSelected(null)}>Back (Esc)</button>
                        )}
          </span>
                )}
                <label>
                    <input type="checkbox" checked={showBlade} onChange={(e) => setShowBlade(e.target.checked)} /> Blade
                </label>
                <label>
                    <input type="checkbox" checked={showPoints} onChange={(e) => setShowPoints(e.target.checked)} /> Points
                </label>
                {sensorData && (
                    <label>
                        <input type="checkbox" checked={showSensors} onChange={(e) => setShowSensors(e.target.checked)} /> Sensors
                    </label>
                )}
                <label>
                    Time: {time.toFixed(1)} s{" "}
                    <input type="range" min="0" max={T_END} step="0.1" value={time}
                           onChange={(e) => setTime(Number(e.target.value))} data-testid="time" />
                </label>
                <div style={{ display: "flex", gap: 6 }}>
                    <button onClick={play} disabled={playing} data-testid="play">Play</button>
                    <button onClick={() => setPlaying(false)} disabled={!playing} data-testid="pause">Pause</button>
                    <button onClick={reset} data-testid="reset">Reset</button>
                </div>
                <div style={{ height: 10, borderRadius: 4,
                    background: "linear-gradient(to right,#2c3fb0,#2fb4d8,#f2e04a,#d7191c)" }} />
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                    <span>{real ? `${real.min.toFixed(0)} ${real.unit}` : "cold"}</span>
                    <span>{real ? `${real.max.toFixed(0)} ${real.unit}` : "hot"}</span>
                </div>
                <span style={{ fontSize: 12, color: real ? "#7bd88f" : "#f2c94c" }}>
          {real ? "Loaded predictions (temperatures.json)" : "Stand-in temperatures, not PINN output"}
        </span>
                <label>
                    Blade opacity{" "}
                    <input type="range" min="0.05" max="1" step="0.05" value={bladeOpacity}
                           onChange={(e) => setBladeOpacity(Number(e.target.value))} />
                </label>
                <label>
                    Point size{" "}
                    <input type="range" min="0.005" max="0.06" step="0.005" value={pointSize}
                           onChange={(e) => setPointSize(Number(e.target.value))} />
                </label>
                <span data-testid="status">{status}</span>
            </div>
            {sensorData && showSensors && (view === "single" || selected != null) && (
                <div style={{ position: "absolute", top: 12, right: 12, padding: "10px 14px",
                    background: "rgba(20,20,24,0.85)", color: "#eee", borderRadius: 8,
                    font: "13px system-ui, sans-serif", display: "grid", gap: 4, width: 230 }}>
                    <strong>Sensors (predicted, K)</strong>
                    {sensorData.sensors.map((sn) => {
                        const v = sensorValueAt(sn, time);
                        const c = "#" + tempToColor((v - sensorData.min) / (sensorData.max - sensorData.min)).getHexString();
                        return (
                            <div key={sn.id} style={{ display: "flex", justifyContent: "space-between" }}>
                                <span><span style={{ color: c }}>●</span> {sn.id}</span><span>{v.toFixed(0)} K</span>
                            </div>
                        );
                    })}
                    <span style={{ fontSize: 11, color: "#f2c94c" }}>
            Preliminary mock-data results. Sensor positions provisional, not mapped to the final
            geometry. Time: 10 s = 1.0 (assumed).
          </span>
                </div>
            )}
        </div>
    );
}