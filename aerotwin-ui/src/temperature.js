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

// ---- REAL PREDICTIONS (optional) ---------------------------------------------------------
// If public/temperatures.json exists, the viewer uses it instead of the stand-in rule.
// Agreed-by-proposal format (change loadTemperatureFrames if the leader's differs):
//   { "unit": "K", "times": [0, 1, ..., 10],
//     "temperatures": [ [T for point 0, point 1, ...],   <- one row per time in "times"
//                       ... ] }
// Rows must follow the SAME point order as collocation_points.csv.
// Returns null when the file is missing, so the stand-in keeps working.
export async function loadTemperatureFrames(url, pointCount) {
    let data;
    try {
        const res = await fetch(url);
        if (!res.ok) return null;
        data = await res.json(); // a missing file makes Vite return HTML, which fails here -> null
    } catch {
        return null;
    }
    const { times, temperatures, unit = "" } = data;
    if (!Array.isArray(times) || !Array.isArray(temperatures) || times.length !== temperatures.length) {
        throw new Error("temperatures.json needs 'times' and 'temperatures' with one row per time");
    }
    if (times.some((t, i) => i > 0 && t <= times[i - 1])) throw new Error("'times' must increase");
    let min = Infinity;
    let max = -Infinity;
    for (const row of temperatures) {
        if (row.length !== pointCount) {
            throw new Error(`each temperature row needs ${pointCount} values, found ${row.length}`);
        }
        for (const v of row) { min = Math.min(min, v); max = Math.max(max, v); }
    }
    const span = max - min || 1;
    // store 0..1 so the same colour map works for the real data
    const frames = temperatures.map((row) => Float32Array.from(row, (v) => (v - min) / span));
    return { times, frames, min, max, unit };
}

// Temperature at time t = straight-line blend of the two nearest saved time steps.
export function frameAt(data, t) {
    const { times, frames } = data;
    if (t <= times[0]) return frames[0];
    const last = times.length - 1;
    if (t >= times[last]) return frames[last];
    let i = 0;
    while (times[i + 1] < t) i++;
    const w = (t - times[i]) / (times[i + 1] - times[i]);
    const out = new Float32Array(frames[i].length);
    for (let k = 0; k < out.length; k++) out[k] = frames[i][k] * (1 - w) + frames[i + 1][k] * w;
    return out;
}

// ---- SENSOR-LEVEL PREDICTIONS (leader's handoff) -----------------------------------------
// public/temperature_predictions.csv: 8 mock sensors x 6 times (time_normalized 0..1).
// Columns used: sensor_id, x, y, z (normalised 0..1), time_normalized, predicted_temperature_kelvin.
// This is NOT a dense field, so it is drawn as 8 markers, never smeared over the whole blade.
export async function loadSensors(url) {
    const res = await fetch(url);
    if (!res.ok) return null;
    const lines = (await res.text()).trim().split("\n");
    const head = lines[0].split(",");
    const col = (name) => {
        const i = head.indexOf(name);
        if (i < 0) throw new Error(`${url} is missing column '${name}'`);
        return i;
    };
    const [iId, ix, iy, iz, iT, iP] = ["sensor_id", "x", "y", "z", "time_normalized",
        "predicted_temperature_kelvin"].map(col);

    const bySensor = new Map();
    for (const line of lines.slice(1)) {
        const c = line.split(",");
        if (!bySensor.has(c[iId])) bySensor.set(c[iId], { id: c[iId], coord: [+c[ix], +c[iy], +c[iz]], rows: [] });
        bySensor.get(c[iId]).rows.push([+c[iT], +c[iP]]);
    }
    const sensors = [...bySensor.values()];
    sensors.forEach((s) => s.rows.sort((a, b) => a[0] - b[0]));
    const all = sensors.flatMap((s) => s.rows.map((r) => r[1]));
    return { sensors, min: Math.min(...all), max: Math.max(...all) };
}

// Predicted temperature (K) of one sensor at simulation time t seconds (T_END s = time_normalized 1).
export function sensorValueAt(sensor, t) {
    const tn = Math.min(1, Math.max(0, t / T_END));
    const r = sensor.rows;
    if (tn <= r[0][0]) return r[0][1];
    for (let i = 0; i < r.length - 1; i++) {
        if (tn <= r[i + 1][0]) {
            const w = (tn - r[i][0]) / (r[i + 1][0] - r[i][0]);
            return r[i][1] * (1 - w) + r[i + 1][1] * w;
        }
    }
    return r[r.length - 1][1];
}