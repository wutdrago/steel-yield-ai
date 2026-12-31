// "Spot the leak". Two switches, four real results from reports/master_comparison.csv (see export.py).
// Nothing is calculated here except the rounding and the difference between two bars.
const $ = id => document.getElementById(id);
const DOUBTFUL = 3, SCALE = 80; // MPa at the right-hand end of the bars
const show = (id, yes) => { $(id).hidden = !yes; };

const REPLIES = {
  right: "Yes, that’s the trick. The fair test is photos against no photos on the same steels, and once the doubtful ones are out, the photos change nothing.",
  never: "That goes too far. These photo measurements didn’t help on these steels. Sharper photos, or many more steels, might tell another story.",
  little: "Try the switches again. With the three doubtful steels out, flip the photos on and off: the error doesn’t get better at all.",
};

function start(data) {
  const at = (photos, all) => data.results.find(r => r.photos === photos && r.steels === (all ? 22 : 19));
  let photos, all, judged;

  $("blocks").innerHTML = Array.from({ length: 22 }, (_, i) => `<i${i >= 22 - DOUBTFUL ? ' class="odd"' : ""}></i>`).join("");
  $("leakTable").innerHTML = "<tr><th>Steels</th><th>Lab tests</th><th>Without photos</th><th>With photos</th></tr>" + [true, false].map(a =>
    `<tr><td>${a ? "All 22" : "19, doubtful three left out"}</td><td>${at(false, a).tests}</td><td>${at(false, a).error_MPa.toFixed(1)} MPa</td><td>${at(true, a).error_MPa.toFixed(1)} MPa</td></tr>`).join("");
  $("leakBetter").textContent = `Even with all 22 steels, adding the photos helped on ${at(true, true).steels_helped} steels and not on the other ${22 - at(true, true).steels_helped}. With 19 steels it helped on ${at(true, false).steels_helped} and not on ${19 - at(true, false).steels_helped}, close to a coin toss.`;

  function draw() {
    const off = Math.round(at(false, all).error_MPa), on = Math.round(at(true, all).error_MPa);
    $("barOff").style.width = `${100 * at(false, all).error_MPa / SCALE}%`;
    $("barOn").style.width = photos ? `${100 * at(true, all).error_MPa / SCALE}%` : "0";
    $("numOff").textContent = `about ${off} MPa`;
    $("numOn").textContent = photos ? `about ${on} MPa` : "not added yet";
    $("photoSwitch").setAttribute("aria-checked", photos);
    $("steelSwitch").setAttribute("aria-checked", !all);
    $("blocks").className = judged ? all ? "known" : "known out" : "";
    $("blockText").textContent = !judged ? "22 real steels, one block each." : all ? "All 22 steels, including the 3 doubtful ones (yellow)." : "19 steels. The 3 doubtful ones are left out.";
    $("leakSay").textContent = !judged
      ? photos ? `The error fell from about ${off} to about ${on} MPa. That looks like a win.` : "Lower is better. Now add the photos."
      : all ? photos ? `With all 22 steels, photos seem to help: about ${off} down to about ${on}.` : `With all 22 steels and no photos, the error is about ${off} MPa.`
      : photos ? `Same steels, photos on or off: about ${off} and about ${on} MPa. The gain is gone. See why below.`
      : `Both errors are smaller now, because three hard-to-predict steels are gone. That says nothing about photos. Add the photos to compare.`;
    show("ask", photos && !judged);
    show("clue", judged);
    show("steelRow", judged);
  }
  function reset() {
    photos = false; all = true; judged = false;
    show("truth", false); show("reply", false);
    document.querySelectorAll("#quiz button").forEach(b => b.setAttribute("aria-pressed", false));
    draw();
  }
  $("photoSwitch").addEventListener("click", () => { photos = !photos; draw(); check(); });
  $("steelSwitch").addEventListener("click", () => { all = !all; draw(); check(); });
  // The explanation waits until the visitor has seen the gain vanish for themselves.
  const check = () => { if (judged && photos && !all) show("truth", true); };
  $("ask").addEventListener("click", e => {
    if (!e.target.value) return;
    judged = true;
    $("verdict").textContent = e.target.value === "yes" ? "Many people would say the same. But look closer." : "Good instinct. Here is what to check.";
    draw();
    $("clue").focus();
  });
  $("quiz").addEventListener("click", e => {
    if (!e.target.value) return;
    document.querySelectorAll("#quiz button").forEach(b => b.setAttribute("aria-pressed", b === e.target));
    $("reply").textContent = REPLIES[e.target.value];
    show("reply", true);
  });
  $("leakReset").addEventListener("click", reset);
  reset();
  $("leak").dataset.ready = "yes";
}

fetch("data/leak.json").then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(start).catch(err => {
  console.error(err);
  $("leakSay").textContent = "This part couldn’t load its data.";
});
