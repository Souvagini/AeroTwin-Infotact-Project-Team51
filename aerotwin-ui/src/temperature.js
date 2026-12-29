import * as THREE from "three";

// The simulation window the whole team agreed on: 0 to 10 seconds.
export const T_END = 10;

// Smallest and largest x, y, z of the points, so we can say "how deep is this point?".
export function getBounds(positions) {
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < positions.length; i += 3) {
        for (let k = 0; k < 3; k++) {
            min[k] = Math.min(min[k], positions[i + k]);
            max[k] = Math.max(max[k], positions[i + k]);
        }
    }
    return { min, max };
}

// ---- STAND-IN TEMPERATURES ---------------------------------------------------------------
// NOT PINN output. A made-up but believable rule so the viewer can be built and tested before
// the leader's trained model is ready: hot gas heats the leading edge and both faces, and the
// heat soaks inward like sqrt(time). The root end is cooler.
// When real predictions arrive, replace the body of this ONE function. The UI never changes.
//   input : positions (flat x,y,z array), t in seconds, bounds
//   output: one number per point, 0 (cold) to 1 (hottest)
export function getTemperatures(positions, t, bounds) {
    const n = positions.length / 3;
    const out = new Float32Array(n);
    const midZ = (bounds.min[2] + bounds.max[2]) / 2;
    const halfThick = (bounds.max[2] - bounds.min[2]) / 2;
    const spanLen = bounds.max[1] - bounds.min[1];
    const tc = Math.min(T_END, Math.max(0, t)); // keep time inside the window
    const front = 0.03 + 0.45 * Math.sqrt(tc / T_END); // how deep the heat has reached

    for (let i = 0; i < n; i++) {
        const x = positions[i * 3];
        const y = positions[i * 3 + 1];
        const z = positions[i * 3 + 2];
        const fromLeadingEdge = x - bounds.min[0];
        const fromFace = halfThick - Math.abs(z - midZ);
        const depth = Math.min(fromLeadingEdge, fromFace); // distance to the nearest hot surface
        const rootCooling = 0.65 + 0.35 * ((y - bounds.min[1]) / spanLen);
        out[i] = Math.pow(Math.exp(-depth / front), 0.7) * rootCooling;
    }
    return out;
}

// ---- Colour map: cold blue -> cyan -> yellow -> hot red ----------------------------------
const STOPS = ["#2c3fb0", "#2fb4d8", "#f2e04a", "#d7191c"].map((c) => new THREE.Color(c));
const tmp = new THREE.Color();

export function tempToColor(value, target = tmp) {
    const v = Math.min(1, Math.max(0, value || 0)) * (STOPS.length - 1);
    const i = Math.min(STOPS.length - 2, Math.floor(v));
    return target.copy(STOPS[i]).lerp(STOPS[i + 1], v - i);
}

export function temperaturesToColors(temps) {
    const colors = new Float32Array(temps.length * 3);
    for (let i = 0; i < temps.length; i++) {
        tempToColor(temps[i], tmp);
        colors[i * 3] = tmp.r;
        colors[i * 3 + 1] = tmp.g;
        colors[i * 3 + 2] = tmp.b;
    }
    return colors;
}