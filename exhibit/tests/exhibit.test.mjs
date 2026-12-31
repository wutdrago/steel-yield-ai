// Run with:  node --test exhibit/tests/exhibit.test.mjs     (Windows, uses Microsoft Edge; nothing to install)
// Runs predict.py afresh, opens the real page in a hidden browser, moves the slider to every degree,
// and compares what is written on screen with what predict.py says today.
import test from "node:test";
import assert from "node:assert/strict";
import { execFile, execFileSync, spawn } from "node:child_process";
import { promisify } from "node:util";
import { createServer } from "node:http";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createGrains } from "../potts.js";

const EXHIBIT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const ROOT = path.dirname(EXHIBIT);
const read = f => JSON.parse(readFileSync(path.join(EXHIBIT, "data", f), "utf8"));

function python() {
  if (process.env.PYTHON) return process.env.PYTHON;
  const git = execFileSync("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd: ROOT, encoding: "utf8" }).trim();
  const venv = path.join(path.dirname(git), ".venv", "Scripts", "python.exe");
  return existsSync(venv) ? venv : "python";
}
const PY = python(), runFile = promisify(execFile);
const predict = async temps => JSON.parse((await runFile(PY, ["-B", "src/predict.py", "--composition",
  "exhibit/data/recipe.json", "--json", "--temperature", ...temps.map(String)], { cwd: ROOT, encoding: "utf8" })).stdout);
const ALL = Array.from({ length: 627 }, (_, i) => 24 + i);
// three separate runs of predict.py, side by side
const [fresh, below, above] = await Promise.all([predict(ALL), predict([23]), predict([651])]);
const truth = new Map(fresh.predictions.map(p => [p["Temperature, [C]"], p.predicted_yield_MPa]));
const LAB = "tensile-properties-from-jeffs-ml-sheet-20220208.csv";
const tidy = (x, step) => Math.floor(x / step + 0.5) * step;

test("saved predictions are exactly what predict.py says now", () => {
  const saved = read("predictions.json");
  assert.ok(!fresh.notes.some(n => n.includes("OUT OF TRAINING RANGE")), String(fresh.notes));
  assert.deepEqual(saved.notes, fresh.notes);
  assert.deepEqual(saved.predictions, [...truth]);
  assert.equal(saved.average_error_MPa, fresh.loho_metrics.MAE_MPa);
  assert.equal(fresh.model, "xgb_all_32_tabular.json");
});

test("saved out-of-range warnings are predict.py's own", () => {
  const w = read("predictions.json").outside_range_warnings;
  assert.deepEqual(w[23], below.notes.filter(n => n.includes("OUT OF")));
  assert.deepEqual(w[651], above.notes.filter(n => n.includes("OUT OF")));
  assert.match(w[651][0], /OUT OF TRAINING RANGE/);
});

test("the steel is real, unseen by the model, and copied from the lab table unchanged", t => {
  const steel = read("steel.json"), recipe = read("recipe.json");
  const card = JSON.parse(readFileSync(path.join(ROOT, "models/xgb_all_32_tabular_card.json"), "utf8"));
  assert.ok(!card.heats.includes(steel.name));
  const git = execFileSync("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd: ROOT, encoding: "utf8" }).trim();
  const file = path.join(path.dirname(git), "data", LAB);
  if (!existsSync(file)) return t.skip("the lab table is not on this computer");
  const [head, ...rows] = readFileSync(file, "utf8").replace(/^\uFEFF/, "").split(/\r?\n/).map(l => l.split(","));
  // the names "Temperature, [C]" and "Yield Stress, [MPa]" contain commas, so columns are counted from the row's end
  const mine = rows.filter(r => r[1] === steel.name), els = head.slice(head.indexOf("Fe"));
  assert.deepEqual(mine.map(r => [+r[2], +r[3]]), steel.lab_tests);
  for (const r of mine) {
    const cells = r.slice(-els.length);
    assert.deepEqual(Object.fromEntries(els.map((e, i) => [e, cells[i]]).filter(c => c[1] !== "").map(([e, v]) => [e, +v])), recipe);
  }
});

test("held-out counts agree with the model card and master_comparison.csv", () => {
  const h = read("heldout.json");
  assert.equal(h.count_by_100_MPa.reduce((a, b) => a + b), 250);
  const row = readFileSync(path.join(ROOT, "reports/master_comparison.csv"), "utf8").split("\n")
    .find(l => l.includes("Tabular XGBoost,all32,"));
  assert.ok(Math.abs(+row.split(",")[7] - h.average_error_MPa) < 0.001);
});

// read straight from the project's table, without going through export.py
const TABLE = readFileSync(path.join(ROOT, "reports/master_comparison.csv"), "utf8").split("\n").map(l => l.split(","));
const tableRow = (photos, view) => {
  const found = TABLE.filter(r => r[0] === "with_chemistry" && r[4] === view && r[3] === (photos ? "+ grain features (classical CV)" : "Tabular XGBoost"));
  assert.equal(found.length, 1);
  return found[0];
};

test("spot the leak uses the four real results, unchanged", () => {
  const { results } = read("leak.json");
  assert.equal(results.length, 4);
  for (const r of results) {
    const row = tableRow(r.photos, r.steels === 22 ? "all22" : "clean19");
    assert.deepEqual([+row[5], +row[6], +row[7]], [r.steels, r.tests, r.error_MPa]);
    if (r.photos) assert.equal(+row[10], r.steels_helped);
  }
});

test("car arithmetic, worked by hand", () => {
  // 815 MPa = 815 N per mm2; 1 cm2 = 100 mm2; so 81,500 N, and 81,500 / 9.80665 = 8,311 kg = 5.19 cars of 1,600 kg
  assert.equal(Math.round(815 * 100 / 9.80665), 8311);
  assert.equal(tidy(8311 / 1600, 0.5), 5);
});

test("grains: small ones shrink, large ones grow, the average rises", () => {
  for (const seed of [1, 2, 3, 4, 5]) {
    const g = createGrains({ seed });
    let before = g.stats();
    const change = small => {
      const d = [...g.startArea.keys()].filter(k => g.startArea[k] && !!g.beganSmall[k] === small).map(k => g.area[k] - g.startArea[k]);
      return d.reduce((a, b) => a + b) / d.length;
    };
    assert.equal(before.width, 1);
    for (let k = 0; k < 5; k++) {
      g.step(100);
      const now = g.stats();
      assert.ok(now.width > before.width, `seed ${seed}: average width rises`);
      assert.ok(now.smallShare < 0.3 && change(true) < 0 && change(false) > 0, `seed ${seed}: small shrink, large grow`);
      before = now;
    }
    assert.ok(before.smallLeft < 0.1 * g.started / 2, `seed ${seed}: most small grains are gone`);
    assert.equal(g.area.reduce((a, b) => a + b), g.size ** 2, "no metal appears or disappears");
    // the running tally of sizes must match a fresh count of the picture
    const count = new Uint32Array(g.area.length); g.owner.forEach(o => count[o]++);
    assert.deepEqual(count, g.area);
  }
});

test("the page itself", async t => {
  const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json" };
  const server = createServer((q, r) => {
    const f = path.join(EXHIBIT, q.url.split("?")[0].replace(/\/$/, "/index.html"));
    if (!f.startsWith(EXHIBIT) || !existsSync(f)) return r.writeHead(404).end();
    r.writeHead(200, { "content-type": types[path.extname(f)] ?? "text/plain" }).end(readFileSync(f));
  });
  await new Promise(ok => server.listen(0, "127.0.0.1", ok));
  const url = `http://127.0.0.1:${server.address().port}/`;
  const profile = mkdtempSync(path.join(tmpdir(), "exhibit-"));
  const edge = spawn(process.env.BROWSER_EXE ?? "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    ["--headless=new", "--remote-debugging-port=0", "--no-first-run", `--user-data-dir=${profile}`, "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  let ws;
  t.after(async () => {
    const gone = new Promise(ok => edge.once("exit", ok));
    if (ws) ws.send(JSON.stringify({ id: 0, method: "Browser.close" })); else edge.kill();
    await gone;
    server.closeAllConnections(); server.close();
    try { rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }); } catch { /* Edge may still hold a file */ }
  });
  const address = await new Promise((ok, no) => {
    let log = "";
    edge.stderr.on("data", d => { log += d; const m = log.match(/ws:\/\/\S+/); if (m) ok(m[0]); });
    edge.once("exit", () => no(new Error("Edge closed early: " + log)));
  });
  ws = new WebSocket(address);
  await new Promise(ok => ws.onopen = ok);
  let id = 1; const waiting = new Map(), errors = [];
  ws.onmessage = m => {
    const d = JSON.parse(m.data);
    if (d.method === "Runtime.exceptionThrown") errors.push(d.params.exceptionDetails.text);
    if (waiting.has(d.id)) { const [ok, no] = waiting.get(d.id); d.error ? no(new Error(d.error.message)) : ok(d.result); }
  };
  const send = (method, params = {}, sessionId) => new Promise((ok, no) => {
    waiting.set(++id, [ok, no]); ws.send(JSON.stringify({ id, method, params, sessionId }));
  });
  const { targetInfos } = await send("Target.getTargets");
  const { sessionId } = await send("Target.attachToTarget", { targetId: targetInfos.find(x => x.type === "page").targetId, flatten: true });
  await send("Runtime.enable", {}, sessionId);
  const run = async code => {
    const r = await send("Runtime.evaluate", { expression: code, returnByValue: true, awaitPromise: true }, sessionId);
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description);
    return r.result.value;
  };
  const open = async query => {
    await send("Page.navigate", { url: url + query }, sessionId);
    for (let i = 0; i < 100; i++) {
      if (await run(`location.href === ${JSON.stringify(url + query)} && document.body?.dataset.ready === "yes"`)) return;
      await new Promise(ok => setTimeout(ok, 50));
    }
    throw new Error("page never became ready");
  };

  await t.test("shows predict.py's number at every degree, and glows only when hot", async () => {
    await open("");
    const seen = await run(`(() => { const s = document.getElementById("temp"), out = [];
      for (let t = +s.min; t <= +s.max; t++) { s.value = t; s.dispatchEvent(new Event("input"));
        out.push([t, document.getElementById("mpa").textContent, document.getElementById("where").textContent,
          document.getElementById("sceneText").textContent, +document.getElementById("glow").style.opacity, document.getElementById("lab").textContent]); }
      return out; })()`);
    assert.deepEqual(seen.map(s => s[0]), ALL);
    const lab = new Map(read("steel.json").lab_tests.map(([a, b]) => [Math.round(a), b]));
    for (const [temp, mpa, where, scene, glow, labText] of seen) {
      const v = truth.get(temp), n = tidy(v * 100 / 9.80665 / 1600, 0.5);
      assert.equal(mpa, `about ${tidy(v, 10)} MPa`, `at ${temp} C`);
      assert.ok(where.includes(`At ${temp} °C`));
      assert.ok(scene.includes(`about ${n} car`), `${temp} C: ${scene}`);
      if (lab.has(temp)) assert.equal(labText, `The lab measured ${lab.get(temp)} MPa at ${temp} °C.`);
      else assert.match(labText, /didn’t test this steel/);
      assert.equal(glow > 0, temp > 500, `glow at ${temp} C`);
    }
  });
  await t.test("refuses to give a number wherever predict.py warns", async () => {
    for (const temp of [-40, 23, 651, 700]) {
      await open(`?t=${temp}`);
      assert.equal(await run(`document.getElementById("mpa").textContent`), "no estimate");
      assert.match(await run(`document.getElementById("miss").textContent`), /between 23.9 and 650/);
      assert.equal(await run(`document.getElementById("lab").textContent`), "");
      assert.equal(await run(`document.querySelectorAll("#cars .on").length`), 0);
    }
  });
  await t.test("the temperature slider and the grain view never touch each other", async () => {
    await open("");
    const r = await run(`(async () => {
      const $ = id => document.getElementById(id), pic = () => $("grainCanvas").toDataURL();
      const slide = t => { $("temp").value = t; $("temp").dispatchEvent(new Event("input")); };
      const strength = () => document.querySelector("header").innerHTML;
      const out = {}, p0 = pic(); slide(24); slide(650); out.slider = pic() === p0;
      const s0 = strength();
      out.before = $("gWidth").textContent;
      $("gGo").click(); await new Promise(ok => setTimeout(ok, 1500)); $("gGo").click();
      out.moved = pic() !== p0; out.paused = $("gGo").textContent;
      const held = pic(); await new Promise(ok => setTimeout(ok, 200)); out.stays = pic() === held;
      let s; do s = $("grainCanvas").advance(50); while (s.left > 100);
      out.end = s; out.say = $("gSay").textContent; out.width = $("gWidth").textContent; out.button = $("gGo").textContent;
      const done = pic(); slide(300); slide(650); out.sliderAfter = pic() === done;
      out.strength = strength() === s0;
      $("gNew").click(); out.again = $("gWidth").textContent; out.newStart = pic() !== p0;
      return out; })()`);
    assert.ok(r.slider && r.sliderAfter, "the slider changed the grains");
    assert.ok(r.strength, "the grains changed the strength exhibit");
    assert.ok(r.moved && r.stays && r.newStart);
    assert.deepEqual([r.before, r.paused, r.button, r.again], ["1.0×", "Carry on", "Watch again", "1.0×"]);
    assert.equal(r.width, `${r.end.width.toFixed(1)}×`);
    assert.ok(r.say.includes(`${r.end.smallLeft} are left`));
    assert.match(await run("document.getElementById('grains').innerText"), /Illustration, not part of the prediction/);
    for (const f of ["grains.js", "potts.js"]) assert.doesNotMatch(readFileSync(path.join(EXHIBIT, f), "utf8"), /predictions|\$\("temp"\)|fetch/);
  });
  await t.test("spot the leak: a visitor's whole path, with the table's numbers on screen", async () => {
    await open("");
    const r = await run(`(async () => {
      const $ = id => document.getElementById(id), seen = [];
      while (!$("leak").dataset.ready) await new Promise(ok => setTimeout(ok, 20));
      const look = () => ({ off: $("numOff").textContent, on: $("numOn").textContent, say: $("leakSay").textContent,
        ask: !$("ask").hidden, clue: !$("clue").hidden, steel: !$("steelRow").hidden, truth: !$("truth").hidden });
      seen.push(look());
      $("photoSwitch").click(); seen.push(look());
      document.querySelector("#ask [value=yes]").click(); seen.push(look());
      $("steelSwitch").click(); seen.push(look());
      const replies = ["little", "never", "right"].map(v => { document.querySelector("#quiz [value=" + v + "]").click(); return $("reply").textContent; });
      $("photoSwitch").click(); seen.push(look());
      $("leakReset").click(); seen.push(look());
      return { seen, replies }; })()`);
    const mpa = (photos, view) => `about ${Math.round(+tableRow(photos, view)[7])} MPa`;
    const [first, added, asked, out, outOff, again] = r.seen;
    assert.deepEqual([first.off, first.on, first.ask, first.clue, first.truth], [mpa(false, "all22"), "not added yet", false, false, false]);
    assert.deepEqual([added.off, added.on, added.ask, added.steel], [mpa(false, "all22"), mpa(true, "all22"), true, false]);
    assert.ok(asked.clue && asked.steel && !asked.truth, "the answer must not be given away before the visitor tests it");
    assert.deepEqual([out.off, out.on, out.truth], [mpa(false, "clean19"), mpa(true, "clean19"), true]);
    assert.match(out.say, /gain is gone/);
    assert.match(outOff.say, /says nothing about photos/);
    assert.deepEqual(again, first);
    assert.match(r.replies[2], /^Yes/);
    assert.ok(!r.replies[0].startsWith("Yes") && !r.replies[1].startsWith("Yes"));
  });
  await t.test("fits a phone and says what it is not for", async () => {
    await send("Emulation.setDeviceMetricsOverride", { width: 360, height: 800, deviceScaleFactor: 1, mobile: true }, sessionId);
    await open("?t=620");
    assert.ok(await run("document.documentElement.scrollWidth") <= 360);
    assert.match(await run(`document.getElementById("stepText").textContent`), /no tests between 600 and 650.*466 to 378/);
    assert.match(await run(`document.body.innerText`), /Not for design or safety decisions/);
    assert.match(await run(`document.body.innerText`), /The picture is made up, not data/);
    assert.match(await run(`document.getElementById("miss").textContent`), /misses this one by about 70 MPa/);
    assert.deepEqual(errors, []);
  });
});
