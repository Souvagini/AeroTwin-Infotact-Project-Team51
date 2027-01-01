import { useEffect, useMemo, useRef } from "react";
import { useThree } from "@react-three/fiber";
import * as THREE from "three";
import gsap from "gsap";

// A full turbine rotor (a "blisk"): one hub with BLADE_COUNT copies of our blade around it.
// Click a blade -> GSAP lifts it out of the ring, fades its skin so the points inside show,
// dims the others, and flies the camera to it. Click empty space (or Esc) to go back.
export const BLADE_COUNT = 16;
const HUB_R = 1.5; // hub radius
const SMALL = 0.55; // blade scale while part of the ring
const LIFT = 1.3; // how far the chosen blade comes out toward the camera
const STAGGER = THREE.MathUtils.degToRad(38); // twist of each blade about its own span axis
const MESH_HALF_SPAN = 1.5; // blade.glb runs from y = -1.5 (root) to y = +1.5 (tip)

const C_BASE = new THREE.Color("#b3bdc6");
const C_DIM = new THREE.Color("#394048");
const C_PICK = new THREE.Color("#9cc3e6");
const C_HOVER = new THREE.Color("#e3edf6");

export const HOME_CAMERA = new THREE.Vector3(2, 5.5, 9.5);

const angleOf = (k) => (k / BLADE_COUNT) * Math.PI * 2;
const radialOf = (k) => new THREE.Vector3(-Math.sin(angleOf(k)), Math.cos(angleOf(k)), 0);

function Hub() {
    // A flat disc with a round hole (the bore), extruded along the axis, with a small bevel.
    const geometry = useMemo(() => {
        const shape = new THREE.Shape();
        shape.absarc(0, 0, 1.5, 0, Math.PI * 2, false);
        const hole = new THREE.Path();
        hole.absarc(0, 0, 0.65, 0, Math.PI * 2, true);
        shape.holes.push(hole);
        const g = new THREE.ExtrudeGeometry(shape, {
            depth: 0.6, curveSegments: 96, bevelEnabled: true, bevelSize: 0.06, bevelThickness: 0.06, bevelSegments: 2,
        });
        g.translate(0, 0, -0.3); // centre it on z = 0
        return g;
    }, []);
    return (
        <mesh geometry={geometry}>
            <meshStandardMaterial color="#8f9aa3" metalness={0.5} roughness={0.35} />
        </mesh>
    );
}

export default function Rotor({ geometry, selected, onSelect, selectedOpacity, children }) {
    const { camera, controls, gl } = useThree();
    const lifts = useRef([]); // the group of each blade that GSAP moves and scales
    const mats = useRef([]);
    const first = useRef(true);

    // The main animation, whenever the chosen blade changes.
    useEffect(() => {
        const dur = first.current ? 0 : 1.1;
        first.current = false;
        const tl = gsap.timeline({ defaults: { duration: dur, ease: "power3.inOut" } });

        lifts.current.forEach((g, k) => {
            const on = k === selected;
            const s = on ? 1 : SMALL;
            tl.to(g.position, { z: on ? LIFT : 0 }, 0);
            tl.to(g.scale, { x: s, y: s, z: s }, 0);

            const m = mats.current[k];
            const target = selected == null ? C_BASE : on ? C_PICK : C_DIM;
            m.depthWrite = !on; // a see-through blade must not hide the points inside it
            tl.to(m.color, { r: target.r, g: target.g, b: target.b }, 0);
            tl.to(m, { opacity: on ? selectedOpacity : selected == null ? 1 : 0.55 }, 0);
        });

        // Camera: home view, or in front of the chosen blade.
        const to = new THREE.Vector3();
        const look = new THREE.Vector3();
        if (selected == null) {
            to.copy(HOME_CAMERA);
        } else {
            look.copy(radialOf(selected)).multiplyScalar(HUB_R - 0.05 + MESH_HALF_SPAN).setZ(LIFT);
            to.copy(look).add(new THREE.Vector3(1.2, -0.5, 7));
        }
        tl.to(camera.position, { x: to.x, y: to.y, z: to.z }, 0);
        if (controls) {
            tl.to(controls.target, { x: look.x, y: look.y, z: look.z, onUpdate: () => controls.update() }, 0);
        }
        return () => tl.kill();
    }, [selected, camera, controls, selectedOpacity]);

    // Esc goes back to the full rotor.
    useEffect(() => {
        const onKey = (e) => e.key === "Escape" && onSelect(null);
        window.addEventListener("keydown", onKey);
        return () => window.removeEventListener("keydown", onKey);
    }, [onSelect]);

    const hover = (k, on) => {
        gl.domElement.style.cursor = on ? "pointer" : "";
        if (selected != null || !mats.current[k]) return;
        const c = on ? C_HOVER : C_BASE;
        gsap.to(mats.current[k].color, { r: c.r, g: c.g, b: c.b, duration: 0.25 });
    };

    return (
        <group>
            <Hub />
            {Array.from({ length: BLADE_COUNT }, (_, k) => (
                <group key={k} rotation-z={angleOf(k)}>
                    <group ref={(g) => (lifts.current[k] = g)} position={[0, HUB_R - 0.05, 0]} scale={SMALL}>
                        <group rotation-y={STAGGER}>
                            {/* the mesh is centred on its middle; shift it so the ROOT sits at the group origin */}
                            <group position-y={MESH_HALF_SPAN}>
                                <mesh
                                    geometry={geometry}
                                    onClick={(e) => { e.stopPropagation(); onSelect(k); }}
                                    onPointerOver={(e) => { e.stopPropagation(); hover(k, true); }}
                                    onPointerOut={() => hover(k, false)}
                                >
                                    <meshStandardMaterial
                                        ref={(m) => (mats.current[k] = m)}
                                        color={C_BASE}
                                        metalness={0.35}
                                        roughness={0.4}
                                        transparent
                                        side={THREE.DoubleSide}
                                    />
                                </mesh>
                                {selected === k && children}
                            </group>
                        </group>
                    </group>
                </group>
            ))}
        </group>
    );
}