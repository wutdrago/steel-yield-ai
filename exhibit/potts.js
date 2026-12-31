// Grain growth by the Monte Carlo Potts method, written from the published idea (see CREDITS.md).
// The picture is a grid of cells and every cell belongs to one grain. Over and over: pick a random cell
// and offer it to a neighbouring grain. It switches if that leaves it touching no more foreign cells than
// before. Nothing here says "small grains must shrink": that comes out by itself, as boundaries straighten.
// It knows nothing about steel, temperature or the strength model, and must stay that way.

export function seededRandom(seed) { // mulberry32: same seed, same picture, so tests are repeatable
  return () => {
    seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

export function createGrains({ size = 256, count = 900, seed = 1 } = {}) {
  const random = seededRandom(seed), cells = size * size, wrap = size - 1;
  if (size & wrap) throw new Error("size must be a power of two"); // lets edges wrap round with a cheap &
  const owner = new Uint16Array(cells), area = new Uint32Array(count);

  // Start: scatter random points; each cell joins its nearest point.
  const px = Float64Array.from({ length: count }, () => random() * size);
  const py = Float64Array.from({ length: count }, () => random() * size);
  for (let i = 0; i < cells; i++) {
    let best = Infinity, who = 0;
    for (let g = 0; g < count; g++) {
      let dx = Math.abs((i & wrap) - px[g]), dy = Math.abs(Math.floor(i / size) - py[g]);
      if (dx > size / 2) dx = size - dx;
      if (dy > size / 2) dy = size - dy;
      const d = dx * dx + dy * dy;
      if (d < best) { best = d; who = g; }
    }
    owner[i] = who;
    area[who]++;
  }
  const startArea = area.slice(), started = startArea.filter(Boolean).length;
  // Which grains began in the smaller half? Fixed now, so the page can follow what happens to them.
  const order = [...startArea.keys()].filter(g => startArea[g]).sort((a, b) => startArea[a] - startArea[b]);
  const beganSmall = new Uint8Array(count);
  order.slice(0, Math.floor(started / 2)).forEach(g => { beganSmall[g] = 1; });

  const near = new Int32Array(8);
  let steps = 0;
  function attempt() {
    const i = random() * cells | 0, x = i & wrap, up = i - size + cells & cells - 1, down = i + size & cells - 1;
    const left = (x - 1 & wrap) - x, right = (x + 1 & wrap) - x;
    near[0] = up + left; near[1] = up; near[2] = up + right; near[3] = i + left;
    near[4] = i + right; near[5] = down + left; near[6] = down; near[7] = down + right;
    const from = owner[i], to = owner[near[random() * 8 | 0]];
    if (from === to) return;
    let change = 0; // foreign neighbours after the switch, minus before
    for (let k = 0; k < 8; k++) {
      const o = owner[near[k]];
      if (o === from) change++; else if (o === to) change--;
    }
    // A little randomness, or boundaries can jam on the square grid.
    if (change <= 0 || random() < Math.exp(-change / 0.5)) { owner[i] = to; area[from]--; area[to]++; }
  }

  return {
    size, owner, area, startArea, beganSmall, started,
    get steps() { return steps; },
    /** One step gives every cell one chance on average. Fractions are fine. */
    step(n = 1) {
      for (let k = Math.round(n * cells); k > 0; k--) attempt();
      steps += n;
    },
    stats() {
      let left = 0, smallLeft = 0, smallCells = 0;
      for (let g = 0; g < count; g++) if (area[g]) {
        left++;
        if (beganSmall[g]) { smallLeft++; smallCells += area[g]; }
      }
      return {
        left, smallLeft, bigLeft: left - smallLeft,
        smallShare: smallCells / cells,           // share of the picture held by grains that began small
        width: Math.sqrt(started / left),         // average grain width compared with the start (from average area)
      };
    },
  };
}
