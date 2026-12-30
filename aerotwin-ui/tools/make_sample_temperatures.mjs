// Writes a SAMPLE temperatures file in the format the viewer expects, so the loader can be tested
// before the leader's real PINN output exists. The numbers come from the stand-in rule.
// Usage:  node tools/make_sample_temperatures.mjs public/temperatures.json
import fs from "node:fs";
import { T_END, getBounds, getTemperatures } from "../src/temperature.js";

const out = process.argv[2] ?? "public/temperatures.json";
const lines = fs.readFileSync("public/collocation_points.csv", "utf8").trim().split("\n");
const head = lines[0].split(",");
const [ix, iy, iz] = ["x", "y", "z"].map((n) => head.indexOf(n));

const positions = new Float32Array((lines.length - 1) * 3);
lines.slice(1).forEach((line, i) => {
    const c = line.split(",");
    positions.set([Number(c[ix]), Number(c[iy]), Number(c[iz])], i * 3);
});

const bounds = getBounds(positions);
const times = Array.from({ length: T_END + 1 }, (_, i) => i); // 0, 1, ... 10 seconds
// scale 0..1 to 300..1100 K so it looks like a real temperature file
const temperatures = times.map((t) =>
    Array.from(getTemperatures(positions, t, bounds), (v) => Number((300 + 800 * v).toFixed(2))),
);
fs.writeFileSync(out, JSON.stringify({ unit: "K", times, temperatures }));
console.log(`wrote ${out}: ${times.length} time steps x ${positions.length / 3} points`);