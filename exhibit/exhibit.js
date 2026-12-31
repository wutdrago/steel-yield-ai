// The page never calculates a strength. It looks up what the real model said (data/predictions.json).
const load = async name => {
  const r = await fetch(`data/${name}.json`);
  if (!r.ok) throw new Error(`${name}.json: ${r.status}`);
  return r.json();
};
const $ = id => document.getElementById(id);

// 1 cm x 1 cm bar: force = stress x area, hanging mass = force / gravity
const AREA_M2 = 1e-4, GRAVITY = 9.80665, CAR_KG = 1600;
const hangingKg = mpa => mpa * 1e6 * AREA_M2 / GRAVITY;
// Rounded because the model is off by about 60 MPa on average: more digits would be pretend precision.
const nearest = (x, step) => Math.round(x / step) * step;
const cars = mpa => nearest(hangingKg(mpa) / CAR_KG, 0.5);
const tonnes = mpa => nearest(hangingKg(mpa) / 1000, 0.5);

const STOPS = [[24, "Room 24 °C"], [250, "Hot oven 250 °C"], [525, "Faint glow 525 °C"], [649, "649 °C"], [650, "650 °C"]];

function start(data, held, steel) {
  const byTemp = new Map(data.predictions), temps = data.predictions.map(p => p[0]);
  const [lo, hi] = data.training_range_C, first = temps[0], last = temps.at(-1);
  const miss = data.average_error_MPa, aboutMiss = nearest(miss, 10);
  // Same rule as predict.py: outside the training range there is a warning, so the page shows no number.
  const lookUp = t => t < lo || t > hi ? null : byTemp.get(t) ?? null;

  // Real lab results for this steel. The coldest was run at 23.9 °C, which the slider shows as 24.
  const lab = steel.lab_tests.map(([t, v]) => [Math.round(t), v]), labAt = new Map(lab);
  const ownMiss = lab.reduce((sum, [t, v]) => sum + Math.abs(lookUp(t) - v), 0) / lab.length;

  const steps = [];
  for (const [t, v] of data.predictions) {
    if (steps.at(-1)?.v === v) steps.at(-1).to = t; else steps.push({ from: t, to: t, v });
  }

  // ---- chart: the slider underneath is its x-axis
  const M = { l: 48, r: 16, t: 12, b: 46 }, TOP = 1000;
  let now = 350, H = 270, X, moveMarker = () => {};
  const y = v => M.t + (H - M.t - M.b) * (1 - v / TOP);
  function drawChart() {
    const w = $("chart").clientWidth;
    H = w < 500 ? 175 : 270;
    X = t => M.l + (w - M.l - M.r) * (t - first) / (last - first);
    const edge = d => steps.map((s, i) => `${i ? "H" + X(s.from) + "V" : "M" + X(s.from) + " "}${y(s.v + d)}`).join("");
    const back = [...steps].reverse().map((s, i) => `${i ? "V" : "L" + X(last) + " "}${y(s.v - miss)}H${X(s.from)}`).join("");
    $("chart").innerHTML = `<svg height="${H}" role="img" aria-label="Stepped line of predicted strength from 24 to 650 degrees Celsius, with a band showing the average miss, and diamonds for the lab’s measurements. All values are in the table lower down.">
      ${[0, 250, 500, 750, 1000].map(v => `<path d="M${M.l} ${y(v)}H${w - M.r}" stroke="#2f5b61"/><text x="${M.l - 8}" y="${y(v) + 5}" text-anchor="end">${v}</text>`).join("")}
      <path d="${edge(miss)}${back}Z" fill="#e8f1ee" opacity=".16"/>
      <path d="${edge(0)}" fill="none" stroke="#e8f1ee" stroke-width="2" stroke-linejoin="round"/>
      ${held.tested_temperatures_C.map(t => `<circle cx="${X(Math.max(t, first))}" cy="${H - M.b + 14}" r="3" fill="#a9c2c0"/>`).join("")}
      ${lab.map(([t, v]) => `<path class="lab" d="M${X(t)} ${y(v) - 8}l8 8-8 8-8-8z"/>`).join("")}
      ${[24, 200, 400, 600].map(t => `<text x="${X(t)}" y="${H - M.b + 38}" text-anchor="middle">${t} °C</text>`).join("")}
      <g id="marker"><path d="M0 ${M.t}V${H}" stroke="#f0e14a" stroke-width="1.5"/><circle r="7" fill="#f0e14a" stroke="#134047" stroke-width="2"/></g></svg>`;
    moveMarker = (t, v) => {
      $("marker").setAttribute("transform", `translate(${X(t)})`);
      $("marker").lastChild.setAttribute("cy", y(v));
    };
  }

  // ---- everything that changes with temperature
  const slots = Math.ceil(cars(byTemp.get(first)));
  function show(t) {
    now = t;
    const v = lookUp(t), known = v !== null;
    $("where").textContent = `At ${t} °C, the model’s estimate is`;
    $("answer").firstElementChild.textContent = known ? `about ${nearest(v, 10)} MPa` : "no estimate";
    $("miss").textContent = known
      ? `The model never saw this steel. It misses this one by about ${nearest(ownMiss, 10)} MPa on average, and real steels in general by about ${aboutMiss}. Some misses were much bigger.`
      : `The model only learned from tests between ${lo} and ${hi} °C. Out here it would just repeat its nearest answer, so this exhibit shows none.`;
    const under = lab.findLast(p => p[0] < t), over = lab.find(p => p[0] > t);
    $("lab").textContent = !known ? "" : labAt.has(t)
      ? `The lab measured ${labAt.get(t)} MPa at ${t} °C.`
      : `The lab didn’t test this steel at ${t}\u00a0°C. It measured ${under[1]} MPa at ${under[0]}\u00a0°C and ${over[1]} MPa at ${over[0]}\u00a0°C.`;
    $("labTag").style.visibility = known ? "" : "hidden";
    $("marker").style.display = known ? "" : "none";
    if (known) moveMarker(t, v);
    $("temp").value = t;
    $("temp").setAttribute("aria-valuetext", `${t} degrees Celsius, ${$("answer").textContent}`);
    document.querySelectorAll("#stops button").forEach(b => b.setAttribute("aria-pressed", +b.value === t));

    const n = known ? cars(v) : 0;
    $("cars").innerHTML = known ? Array.from({ length: slots }, (_, i) => {
      const at = `translate(${i % 2 ? 215 : 87} ${472 - 56 * Math.floor(i / 2)})`;
      const part = Math.min(1, Math.max(0, n - i));
      return `<g transform="${at}"><use href="#car" class="ghost"/>${part ? `<use href="#car" class="on"${part < 1 ? ' clip-path="url(#half)"' : ""}/>` : ""}</g>`;
    }).join("") : "";
    $("sceneText").textContent = known
      ? `By the model’s estimate, this bar would start to stretch for good under about ${n} ${n === 1 ? "car" : "cars"} (${tonnes(v)} tonnes).`
      : "No estimate at this temperature.";
    $("sum").textContent = known
      ? `${nearest(v, 10)} MPa on 1 cm² is a pull of about ${Math.round(nearest(v, 10) / 10)} kilonewtons, the weight of about ${tonnes(v)} tonnes. At 1.6 tonnes a car, that is about ${n} ${n === 1 ? "car" : "cars"}.`
      : "";

    // Drawn by eye: nothing below 500 °C, barely there at 525, dull dark red at 650.
    const glow = Math.min(1, Math.max(0, (t - 500) / 150)) ** 1.4;
    $("bar").style.opacity = 1 - 0.8 * Math.sqrt(glow); // grey fades first, or grey + red looks pink
    $("glow").style.opacity = glow * 0.92;
    $("haloShape").style.opacity = glow * 0.75;
    $("glowText").textContent = t < 60 ? "Room-temperature steel: grey."
      : t <= 500 ? "No glow. It looks cold, but it would burn you."
      : t < 560 ? "In a dark room you could just make out a faint red."
      : "A dull, dark red in a dim room.";

    const s = steps.find(s => t >= s.from && t <= s.to);
    $("stepText").textContent = !known ? ""
      : t > 600 && t < 650 ? `Careful: the model learned from no tests between 600 and 650 °C, so it is repeating its 600 °C answer. The lab saw this steel fall from ${labAt.get(600)} to ${labAt.get(650)} MPa between those two, so the real strength here is probably lower.`
      : t === last ? `The answer drops right at ${last} °C, the hottest temperature the lab tested. Compare it with 649 °C.`
      : s.from === s.to ? `The model gives this answer only at ${t} °C. Its next step starts one degree up.`
      : `The model gives this same answer from ${s.from} to ${s.to} °C, then steps. The steps are the model’s, not the steel’s.`;
  }

  // ---- parts that never change
  $("temp").min = first; $("temp").max = last;
  $("stops").innerHTML = STOPS.map(([t, name]) => `<button value="${t}">${name}</button>`).join("");
  const names = ["Under 100 MPa", "100 to 200", "200 to 300", "300 to 400", "Over 400"];
  $("dots").innerHTML = held.count_by_100_MPa.map((n, i) => `<div class="row"><span>${names[i]}</span><div aria-hidden="true">${"<i></i>".repeat(n)}</div><b>${n}</b></div>`).join("");
  const far = held.count_by_100_MPa.slice(2).reduce((a, b) => a + b);
  $("dotText").textContent = `${held.within_average} of ${held.n_tests} tests landed closer than the ${aboutMiss} MPa average. But ${far} missed by more than 200, and the worst by about ${nearest(held.worst_error_MPa, 10)}. A few big misses pull the average up, so it is not a promise about any single answer.`;
  $("recipe").textContent = Object.entries(data.composition_wt_pct).map(([k, v]) => `${k} ${v}%`).join(", ") + ".";
  $("labTable").innerHTML = "<tr><th>Steel temperature</th><th>Lab measured</th><th>Model’s estimate</th></tr>" + lab.map(([t, v]) => `<tr><td>${t} °C</td><td>${v} MPa</td><td>about ${nearest(lookUp(t), 10)} MPa</td></tr>`).join("");
  $("steps").innerHTML = "<tr><th>Steel temperature</th><th>Model’s estimate</th></tr>" + steps.map(s => `<tr><td>${s.from === s.to ? s.from : `${s.from} to ${s.to}`} °C</td><td>about ${nearest(s.v, 10)} MPa</td></tr>`).join("");
  $("sources").innerHTML = [
    ["made", "The bar, grips and hanging cars", "Drawings, not data and not to scale. Real tests use a machine that pulls a small sample."],
    ["made", "Colour and brightness of the glow", "Chosen by eye for a dim room. Nobody measured or photographed this steel glowing. Real steel also changes surface colour as it oxidises, which is not shown."],
    ["measured", "The four errors in “Spot the leak”", "Real test results on 22 and 19 steels, copied from the project’s reports/master_comparison.csv and shown to the nearest whole MPa."],
    ["estimate", "The “name tag” explanation", "The project’s reading of those results. It fits them, but it was not proven. The three doubtful lab records were never confirmed as wrong."],
    ["made", "The 22 blocks", "Drawings that stand for the real steels. They are not photos: the photos’ licence isn’t stated, so none are shown."],
    ["made", "The grain view", "A computer simulation that starts from random grains. No steel was measured or photographed for it, and its numbers describe only the simulation."],
    ["adapted", "The rule that moves the grain borders", "The Monte Carlo Potts method, a standard way to study grain growth (Anderson et al., Acta Metallurgica, 1984). It was not fitted to any steel."],
    ["measured", "The steel: CPJ-7G", "A real experimental steel made and tested by the US National Energy Technology Laboratory. Its recipe is copied from their table unchanged."],
    ["measured", "The 8 diamonds", "That laboratory’s own pull tests on CPJ-7G. The one shown at 24 °C was run at 23.9 °C."],
    ["estimate", "Predicted strength", "The project’s real model (predict.py), saved for every degree from 24 to 650 °C. It learned from 32 other steels, not this one. Shown to the nearest 10 MPa."],
    ["measured", `Miss on this steel, about ${nearest(ownMiss, 10)} MPa`, `The average gap between the model and those 8 lab tests: ${ownMiss.toFixed(1)} MPa.`],
    ["measured", "The 250 dots", "Each of 32 real steels was hidden in turn, predicted, then compared with its lab tests. Source: the project’s held-out predictions."],
    ["adapted", `Average miss, about ${aboutMiss} MPa`, `${miss.toFixed(1)} MPa over those same 250 tests (model card, reports/master_comparison.csv). It comes from other real steels, not from CPJ-7G.`],
    ["measured", "Small dots under the chart", "The 14 temperatures at which the 32 training steels were tested, from the same laboratory’s table."],
    ["estimate", "“Probably lower” between 600 and 650 °C", "Our reading: the lab measured a fall between those two temperatures, and we assume it was gradual."],
    ["estimate", "Number of cars", "Simple physics applied to the model’s estimate: strength × 1 cm² ÷ gravity. Shown to the nearest half car."],
    ["adapted", "Weight of a car, 1,600 kg", "Average new car in the EU in 2025: 1,599 kg, ready to drive (ICCT Pocketbook 2026/27). Your car will differ."],
    ["adapted", "Glow starts near 525 °C", "The Draper point: the temperature where solids in general begin to glow visibly. Not measured on this steel."],
    ["adapted", "Long loads: 115 MPa at 600 °C", "An estimate for a related steel, P92, held for 100,000 hours (Ennis et al., Acta Materialia, 1997). Not measured on CPJ-7G."],
  ].map(([k, what, why]) => `<div class="src"><span><span class="tag ${k}">${k === "made" ? "Made up" : k[0].toUpperCase() + k.slice(1)}</span></span><strong>${what}</strong><span>${why}</span></div>`).join("");

  $("temp").addEventListener("input", e => show(+e.target.value));
  $("stops").addEventListener("click", e => e.target.value && show(+e.target.value));
  const drag = e => {
    if (e.type === "pointermove" && !e.buttons) return;
    const box = $("chart").getBoundingClientRect(), w = box.width - M.l - M.r;
    const t = Math.round(first + (last - first) * (e.clientX - box.left - M.l) / w);
    show(Math.min(last, Math.max(first, t)));
  };
  $("chart").addEventListener("pointerdown", drag);
  $("chart").addEventListener("pointermove", drag);
  new ResizeObserver(() => { drawChart(); show(now); }).observe($("chart"));
  // Links such as ?t=550 open at that temperature; out-of-range ones show the warning instead of a number.
  const asked = new URLSearchParams(location.search).get("t");
  now = asked && Number.isFinite(+asked) ? Math.round(+asked) : 350;
  drawChart();
  show(now);
  document.body.dataset.ready = "yes";
}

Promise.all([load("predictions"), load("heldout"), load("steel")]).then(([d, h, s]) => start(d, h, s)).catch(err => {
  console.error(err);
  $("where").textContent = "The exhibit couldn’t load its data.";
  $("miss").textContent = "If you opened the file directly, start it with the command in exhibit/README.md instead.";
});
