// The grain view. It shares nothing with exhibit.js: no temperature, no prediction, no common controls.
import { createGrains } from "./potts.js";
const $ = id => document.getElementById(id);

const STEPS_PER_SECOND = 45, STOP_AT = 100; // with fewer grains than this, the edges of the picture start to matter
const canvas = $("grainCanvas"), pen = canvas.getContext("2d");
let grains, image, shades, history, seed = 1, running = false, last = 0;

function fresh() {
  grains = createGrains({ seed });
  canvas.width = canvas.height = grains.size;
  image = pen.createImageData(grains.size, grains.size);
  // Two families of colour, by size at the start. Shades inside a family only help tell neighbours apart.
  shades = Array.from(grains.beganSmall, (small, g) => {
    const s = (g * 0.618) % 1;
    return small ? [226 + 22 * s, 170 + 34 * s, 84 + 36 * s] : [58 + 34 * s, 100 + 34 * s, 112 + 34 * s];
  });
  history = [[0, 1]];
  draw();
}

function draw() {
  const { size, owner } = grains, wrap = size - 1, out = image.data;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const i = y * size + x, g = owner[i];
    const edge = g !== owner[y * size + (x + 1 & wrap)] || g !== owner[(y + 1 & wrap) * size + x];
    const c = edge ? [16, 30, 33] : shades[g];
    out[i * 4] = c[0]; out[i * 4 + 1] = c[1]; out[i * 4 + 2] = c[2]; out[i * 4 + 3] = 255;
  }
  pen.putImageData(image, 0, 0);

  const s = grains.stats(), done = s.left <= STOP_AT, half = Math.floor(grains.started / 2);
  $("gWidth").textContent = `${s.width.toFixed(1)}×`;
  $("gSmall").textContent = `${s.smallLeft} of ${half}`;
  $("gBig").textContent = `${s.bigLeft} of ${grains.started - half}`;
  $("gGo").textContent = running ? "Pause" : done ? "Watch again" : grains.steps ? "Carry on" : "Let the grains grow";
  $("gSay").textContent = running || !grains.steps ? "" : done
    ? `Finished. Of the ${half} grains that began small, ${s.smallLeft} are left. The average grain is now about ${s.width.toFixed(0)} times as wide.` : "Paused.";
  const X = t => 34 + 256 * t / Math.max(1100, grains.steps), Y = w => 104 - 28 * (w - 1);
  $("gLine").setAttribute("d", history.map(([t, w], k) => `${k ? "L" : "M"}${X(t).toFixed(1)} ${Y(w).toFixed(1)}`).join(""));
  const [t, w] = history.at(-1);
  $("gDot").setAttribute("cx", X(t)); $("gDot").setAttribute("cy", Y(w));
}

/** Moves the simulation on and redraws. Returns the numbers, which the automatic test reads. */
function advance(steps) {
  grains.step(steps);
  const s = grains.stats();
  if (history.length > 1 && grains.steps - history.at(-2)[0] < 10) history.pop(); // one point per 10 steps is plenty
  history.push([grains.steps, s.width]);
  if (s.left <= STOP_AT) running = false;
  draw();
  return s;
}

function frame(now) {
  if (!running) return;
  const steps = STEPS_PER_SECOND * Math.min(now - last, 250) / 1000; // after a long gap it carries on instead of jumping
  if (steps >= 1) { advance(steps); last = now; } // fast screens refresh 240 times a second; drawing that often is wasted
  requestAnimationFrame(frame);
}

$("gGo").addEventListener("click", () => {
  if (!running && grains.stats().left <= STOP_AT) fresh();
  running = !running;
  draw();
  if (running) { last = performance.now(); requestAnimationFrame(frame); }
});
$("gNew").addEventListener("click", () => { running = false; seed++; fresh(); });
fresh();
canvas.advance = advance;
