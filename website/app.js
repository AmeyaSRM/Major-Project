/* ExpertSplit review site: interactions. No libraries, works offline. */
(function () {
  "use strict";
  const D = window.ES_DATA;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const NS = "http://www.w3.org/2000/svg";
  const REFER = 0.6;
  const EXPERT_VARS = ["--expert-1", "--expert-2", "--expert-3", "--expert-4", "--expert-5"];
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const fmt = (x, d = 2) => Number(x).toFixed(d);
  const pct = (x) => (x * 100).toFixed(1) + "%";

  function svgEl(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, s, attrs = {}) {
    const t = svgEl("text", Object.assign({ x, y, "font-size": 12, fill: css("--text"), "font-family": "inherit" }, attrs), parent);
    t.textContent = s;
    return t;
  }
  function outcome(lo, hi) {
    if (hi < REFER) return { cls: "ok", label: "No referral" };
    if (lo >= REFER) return { cls: "bad", label: "Refer" };
    return { cls: "warn", label: "Borderline: review" };
  }
  function setBadge(el, o) { el.className = "badge " + o.cls + (el.classList.contains("big-badge") ? " big-badge" : ""); el.textContent = o.label; }

  // seeded random numbers, so the simulated examples look the same on every run
  function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
  function gauss(r) { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  /* ---------- navigation, progress, present mode ---------- */
  const slides = $$(".slide");
  const nav = $("#nav");
  slides.forEach((s) => {
    const a = document.createElement("a");
    a.href = "#" + s.id; a.textContent = s.dataset.nav; a.dataset.id = s.id;
    nav.appendChild(a);
  });
  let current = 0;
  function markActive(i) {
    current = i;
    $$("#nav a").forEach((a, j) => a.classList.toggle("active", j === i));
    $("#progressBar").style.width = ((i + 1) / slides.length * 100) + "%";
  }
  const io = new IntersectionObserver((entries) => {
    if (document.body.classList.contains("present")) return;
    entries.forEach((e) => { if (e.isIntersecting) markActive(slides.indexOf(e.target)); });
  }, { threshold: 0.5 });
  slides.forEach((s) => io.observe(s));

  function go(i) {
    i = Math.max(0, Math.min(slides.length - 1, i));
    if (document.body.classList.contains("present")) {
      slides.forEach((s, j) => s.classList.toggle("current", j === i));
      slides[i].scrollTop = 0;
    } else {
      slides[i].scrollIntoView({ behavior: "smooth" });
    }
    markActive(i);
    try { history.replaceState(null, "", "#" + slides[i].id); } catch (e) { /* some browsers refuse this for file:// pages */ }
  }
  nav.addEventListener("click", (e) => {
    const a = e.target.closest("a"); if (!a) return;
    e.preventDefault(); go(slides.findIndex((s) => s.id === a.dataset.id));
  });
  function togglePresent() {
    const on = document.body.classList.toggle("present");
    $("#presentBtn").textContent = on ? "Exit present" : "Present";
    go(current);
  }
  $("#presentBtn").addEventListener("click", togglePresent);
  document.addEventListener("keydown", (e) => {
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    if (k === "p" || k === "P") { togglePresent(); return; }
    if (k === "f" || k === "F") {
      if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen().catch(() => {});
      return;
    }
    if (k === "Escape" && document.body.classList.contains("present")) { togglePresent(); return; }
    if (["ArrowRight", "PageDown"].includes(k) || (k === " " && document.body.classList.contains("present"))) { e.preventDefault(); go(current + 1); }
    if (["ArrowLeft", "PageUp"].includes(k)) { e.preventDefault(); go(current - 1); }
    if (k === "Home") { e.preventDefault(); go(0); }
    if (k === "End") { e.preventDefault(); go(slides.length - 1); }
  });
  const start = slides.findIndex((s) => "#" + s.id === location.hash);
  markActive(start > 0 ? start : 0);
  if (start > 0) setTimeout(() => slides[start].scrollIntoView(), 50);

  /* ---------- eye drawing shared by the first two slides ---------- */
  const EYE = { cx: 160, cy: 160, rx: 92, ry: 104 };
  function drawEyeBase(svg) {
    svg.innerHTML = "";
    const cid = "clip-" + svg.id;
    const cp = svgEl("clipPath", { id: cid }, svgEl("defs", {}, svg));
    svgEl("circle", { cx: 160, cy: 160, r: 155 }, cp);
    svgEl("circle", { cx: 160, cy: 160, r: 155, fill: css("--fundus") }, svg);
    // a few vessels, to read as a retina
    const vg = svgEl("g", { "clip-path": "url(#" + cid + ")" }, svg);
    const vessels = ["M160 60 C 120 20, 60 30, 0 80", "M160 260 C 120 300, 60 290, 0 240", "M160 60 C 210 10, 270 40, 320 100", "M160 260 C 210 310, 270 285, 320 225"];
    vessels.forEach((d) => svgEl("path", { d, fill: "none", stroke: "rgba(90,20,15,.55)", "stroke-width": 5, "stroke-linecap": "round" }, vg));
    svgEl("ellipse", { cx: EYE.cx, cy: EYE.cy, rx: EYE.rx, ry: EYE.ry, fill: css("--disc") }, svg);
  }

  /* ---------- hero picture: a drawn retina with five expert cup outlines ---------- */
  function drawHero(svg, seed) {
    if (!svg) return;
    const r = rng(seed);
    svg.innerHTML = "";
    const defs = svgEl("defs", {}, svg);
    const g1 = svgEl("radialGradient", { id: "rg" + seed, cx: "50%", cy: "50%", r: "50%" }, defs);
    svgEl("stop", { offset: "0%", "stop-color": "#C8603F" }, g1);
    svgEl("stop", { offset: "70%", "stop-color": "#8E3523" }, g1);
    svgEl("stop", { offset: "100%", "stop-color": "#2A0F0A" }, g1);
    const g2 = svgEl("radialGradient", { id: "dg" + seed, cx: "50%", cy: "50%", r: "50%" }, defs);
    svgEl("stop", { offset: "0%", "stop-color": "#FFE9C4" }, g2);
    svgEl("stop", { offset: "100%", "stop-color": "#E7A866" }, g2);
    svgEl("rect", { x: 0, y: 0, width: 1600, height: 900, fill: "#0D1A14" }, svg);
    const cx = 800, cy = 450;
    svgEl("circle", { cx, cy, r: 760, fill: "url(#rg" + seed + ")" }, svg);
    const dx = 1290, dy = 470;  // optic disc, right of centre
    // vessels arc out of the disc
    for (let i = 0; i < 9; i++) {
      const a = (i / 9) * Math.PI * 2 + r() * 0.4;
      const len = 500 + r() * 500;
      const x2 = dx + Math.cos(a) * len, y2 = dy + Math.sin(a) * len * 0.8;
      const mx = dx + Math.cos(a + 0.6) * len * 0.55, my = dy + Math.sin(a + 0.6) * len * 0.5;
      svgEl("path", { d: `M${dx} ${dy} Q ${mx} ${my} ${x2} ${y2}`, fill: "none", stroke: "rgba(70,12,8,.65)", "stroke-width": 5 + r() * 7, "stroke-linecap": "round" }, svg);
    }
    svgEl("ellipse", { cx: dx, cy: dy, rx: 150, ry: 168, fill: "url(#dg" + seed + ")" }, svg);
    const cups = [0.52, 0.58, 0.61, 0.66, 0.71];
    svgEl("ellipse", { cx: dx + 10, cy: dy, rx: 150 * cups[0] * 0.9, ry: 168 * cups[0], fill: "#FFF6E6", opacity: 0.85 }, svg);
    cups.forEach((c, i) => svgEl("ellipse", { cx: dx + 10 + (i - 2) * 2, cy: dy + (i - 2) * 2, rx: 150 * c * 0.9, ry: 168 * c,
      fill: "none", stroke: css(EXPERT_VARS[i]), "stroke-width": 4 }, svg));
  }
  drawHero($("#heroArt"), 11);
  drawHero($("#heroArt2"), 23);

  /* ---------- slide 1: CDR explorer ---------- */
  function drawCdr() {
    const v = +$("#cupSlider").value / 100;
    const svg = $("#cdrSvg");
    drawEyeBase(svg);
    svgEl("ellipse", { cx: EYE.cx + 6, cy: EYE.cy, rx: EYE.rx * v * 0.9, ry: EYE.ry * v, fill: css("--cup") }, svg);
    // height markers
    const x1 = 268, x2 = 252;
    const line = (x, y1, y2, col) => {
      svgEl("line", { x1: x, x2: x, y1, y2, stroke: col, "stroke-width": 3 }, svg);
      svgEl("line", { x1: x - 6, x2: x + 6, y1, y2: y1, stroke: col, "stroke-width": 3 }, svg);
      svgEl("line", { x1: x - 6, x2: x + 6, y1: y2, y2: y2, stroke: col, "stroke-width": 3 }, svg);
    };
    line(x1, EYE.cy - EYE.ry, EYE.cy + EYE.ry, "#fff");
    line(x2, EYE.cy - EYE.ry * v, EYE.cy + EYE.ry * v, css("--primary"));
    text(svg, 275, 44, "disc", { fill: "#fff", "font-size": 13, "font-weight": 700 });
    text(svg, 196, EYE.cy + 4, "cup", { fill: css("--primary"), "font-size": 13, "font-weight": 700 });
    $("#cdrValue").textContent = fmt(v);
    setBadge($("#cdrBadge"), v >= REFER ? { cls: "bad", label: "at or above 0.6: refer" } : { cls: "ok", label: "below 0.6" });
  }
  $("#cupSlider").addEventListener("input", drawCdr);
  drawCdr();

  /* ---------- slide 2: five experts ---------- */
  let eyeSeed = 7;
  let expertOn = [true, true, true, true, true];
  let experts = [];
  function newEye() {
    const r = rng(eyeSeed++);
    const centre = 0.45 + r() * 0.25;
    const spread = 0.06 + r() * 0.14;
    experts = EXPERT_VARS.map(() => Math.min(0.95, Math.max(0.15, centre + (r() - 0.5) * spread)));
    drawExperts();
  }
  function drawExperts() {
    const svg = $("#expertSvg");
    drawEyeBase(svg);
    const on = experts.filter((_, i) => expertOn[i]);
    // fill the smallest cup lightly so the picture still reads as an eye
    if (on.length) {
      const m = Math.min(...on);
      svgEl("ellipse", { cx: EYE.cx + 6, cy: EYE.cy, rx: EYE.rx * m * 0.9, ry: EYE.ry * m, fill: css("--cup"), opacity: 0.9 }, svg);
    }
    experts.forEach((v, i) => {
      if (!expertOn[i]) return;
      svgEl("ellipse", { cx: EYE.cx + 6 + (i - 2) * 1.5, cy: EYE.cy + (i - 2) * 1.2, rx: EYE.rx * v * 0.9, ry: EYE.ry * v,
        fill: "none", stroke: css(EXPERT_VARS[i]), "stroke-width": 3 }, svg);
    });
    $$("#expertToggles .chip").forEach((c, i) => {
      c.classList.toggle("off", !expertOn[i]);
      c.textContent = "Expert " + (i + 1) + " · " + fmt(experts[i]);
    });
    if (!on.length) { $("#expertRange").textContent = "–"; $("#expertBadge").className = "badge"; $("#expertBadge").textContent = "pick an expert"; return; }
    const lo = Math.min(...on), hi = Math.max(...on);
    $("#expertRange").textContent = fmt(lo) + " – " + fmt(hi);
    const o = outcome(lo, hi);
    setBadge($("#expertBadge"), o.cls === "warn" ? { cls: "warn", label: "experts split on referral" } :
      o.cls === "ok" ? { cls: "ok", label: "all below 0.6" } : { cls: "bad", label: "all at or above 0.6" });
  }
  EXPERT_VARS.forEach((v, i) => {
    const b = document.createElement("button");
    b.className = "chip"; b.style.color = css(v);
    b.addEventListener("click", () => { expertOn[i] = !expertOn[i]; drawExperts(); });
    $("#expertToggles").appendChild(b);
  });
  $("#anotherEye").addEventListener("click", newEye);
  newEye();

  /* ---------- slide 4: data split ---------- */
  const SPLIT = [
    { name: "Train", n: 706, v: "--primary", note: "706 photos teach the model. Each has 5 expert outlines, so about 3,500 outlines." },
    { name: "Val", n: 101, v: "--primary-2", note: "101 photos pick the best epoch during training." },
    { name: "Calib", n: 202, v: "--accent", note: "202 photos the model never trains on. Conformal calibration fits the widening factor here." },
    { name: "Test", n: 336, v: "--warn", note: "336 photos (Chákṣu's official test split) give every number on the Results slide." }
  ];
  SPLIT.forEach((s, i) => {
    const b = document.createElement("button");
    b.style.flex = s.n; b.style.background = css(s.v);
    b.textContent = s.name + " " + s.n;
    b.addEventListener("click", () => {
      $$("#splitBar button").forEach((x) => x.classList.remove("active")); b.classList.add("active");
      $("#splitNote").textContent = s.note;
    });
    $("#splitBar").appendChild(b);
    if (i === 0) setTimeout(() => b.click(), 0);
  });

  /* ---------- slide 5: method stepper ---------- */
  const STEPS = [
    { t: "Upload", h: "1 · Upload and check the photo", p: "The doctor uploads a fundus photo (JPG, PNG or TIFF). The app crops it to the round field of view and resizes it to 1280 px, the same way the training photos were prepared. A blank or unreadable photo is reported as unusable." },
    { t: "Find the disc", h: "2 · Disc locator", p: "A small ResNet-18 U-Net finds the optic disc on the whole photo. On validation photos its centre is off by about 0.01 disc diameters. If it ever misses, the app lets you place the centre by hand." },
    { t: "Crop", h: "3 · 512 px crop around the disc", p: "A 512 × 512 crop centred on the disc goes into the main network, at native scale, so one pixel is about 0.005 of CDR, well below how much experts differ." },
    { t: "Five heads", h: "4 · Shared network, five expert heads", p: "A ResNet-34 encoder and U-Net decoder are shared; five output heads each draw a disc and a cup the way one Chákṣu expert would. The cup is kept inside the disc by design." },
    { t: "CDR band", h: "5 · Differentiable CDR and the band", p: "Each head's outlines give a vertical CDR through a differentiable layer, so CDR errors can train the network directly. The lowest and highest head CDRs, plus a small learned margin, form the band. A range-coverage loss pushes the band to contain all five experts." },
    { t: "Calibrate", h: "6 · Calibrate and decide", p: "Split-conformal prediction widens the band by q × (head spread + 0.02), with q fitted on 202 calibration photos so the interval covers all five experts on 90% of eyes. The interval against 0.6 gives the outcome." }
  ];
  let step = 0;
  STEPS.forEach((s, i) => {
    const b = document.createElement("button");
    b.innerHTML = "<b>Step " + (i + 1) + "</b>" + s.t;
    b.addEventListener("click", () => showStep(i));
    $("#stepper").appendChild(b);
  });
  function showStep(i) {
    step = (i + STEPS.length) % STEPS.length;
    $$("#stepper button").forEach((b, j) => b.classList.toggle("active", j === step));
    $("#stepDetail").innerHTML = "<div><h3>" + STEPS[step].h + "</h3><p>" + STEPS[step].p + "</p></div>" +
      '<div class="nav-step"><button class="btn btn-small" data-d="1">Next step</button><button class="btn btn-ghost btn-small" data-d="-1">Back</button></div>';
    $$("#stepDetail button").forEach((b) => b.addEventListener("click", () => showStep(step + +b.dataset.d)));
  }
  showStep(0);

  /* ---------- slide 6: interval and decision ---------- */
  const heads = [0.48, 0.52, 0.55, 0.50, 0.58];
  heads.forEach((v, i) => {
    const row = document.createElement("label");
    row.className = "head-row";
    row.innerHTML = '<span style="color:' + css(EXPERT_VARS[i]) + ';font-weight:700">Head ' + (i + 1) + '</span><input type="range" min="10" max="95" value="' + Math.round(v * 100) + '"><b>' + fmt(v) + "</b>";
    const inp = $("input", row);
    inp.addEventListener("input", () => { heads[i] = inp.value / 100; $("b", row).textContent = fmt(heads[i]); drawDecision(); });
    $("#headSliders").appendChild(row);
  });
  $("#qSlider").addEventListener("input", drawDecision);
  function drawDecision() {
    const q = $("#qSlider").value / 100;
    $("#qVal").textContent = fmt(q);
    const lo = Math.min(...heads), hi = Math.max(...heads), s = hi - lo;
    const w = q * (s + 0.02);
    const ilo = Math.max(0, lo - w), ihi = Math.min(1, hi + w);
    const svg = $("#intervalSvg"); svg.innerHTML = "";
    const X = (v) => 30 + v * 460;
    svgEl("line", { x1: X(0), x2: X(1), y1: 95, y2: 95, stroke: css("--line"), "stroke-width": 2 }, svg);
    for (let t = 0; t <= 10; t += 1) {
      svgEl("line", { x1: X(t / 10), x2: X(t / 10), y1: 91, y2: 99, stroke: css("--muted") }, svg);
      text(svg, X(t / 10) - 8, 114, (t / 10).toFixed(1), { fill: css("--muted"), "font-size": 11 });
    }
    svgEl("rect", { x: X(0.6), y: 8, width: X(1) - X(0.6), height: 80, fill: css("--bad"), opacity: 0.07 }, svg);
    svgEl("line", { x1: X(0.6), x2: X(0.6), y1: 6, y2: 95, stroke: css("--bad"), "stroke-width": 2, "stroke-dasharray": "5 4" }, svg);
    text(svg, X(0.6) + 5, 18, "referral line 0.6", { fill: css("--bad"), "font-size": 11, "font-weight": 700 });
    svgEl("rect", { x: X(ilo), y: 52, width: Math.max(2, X(ihi) - X(ilo)), height: 22, rx: 6, fill: css("--accent"), opacity: 0.25, stroke: css("--accent"), "stroke-width": 2 }, svg);
    text(svg, X(ilo), 86, "90% interval " + fmt(ilo) + " – " + fmt(ihi), { fill: css("--accent"), "font-size": 11, "font-weight": 700 });
    svgEl("rect", { x: X(lo), y: 30, width: Math.max(2, X(hi) - X(lo)), height: 14, rx: 4, fill: css("--primary"), opacity: 0.85 }, svg);
    text(svg, X(lo), 26, "band " + fmt(lo) + " – " + fmt(hi), { fill: css("--primary"), "font-size": 11, "font-weight": 700 });
    heads.forEach((v, i) => svgEl("circle", { cx: X(v), cy: 37, r: 6, fill: css(EXPERT_VARS[i]), stroke: "#fff", "stroke-width": 1.5 }, svg));
    setBadge($("#decisionBadge"), outcome(ilo, ihi));
  }
  drawDecision();

  /* ---------- slide 7: calibration simulation ---------- */
  const SIM = (() => {
    const r = rng(2027), eyes = [];
    for (let i = 0; i < 30; i++) {
      const c = 0.35 + r() * 0.35;
      const e = 0.04 + r() * 0.16;                          // how much the experts disagree
      const elo = c - e / 2, ehi = c + e / 2;
      const s = Math.max(0.01, e * 0.8 + gauss(r) * 0.03);  // head spread follows disagreement, loosely
      const m = c + gauss(r) * 0.035;                        // centre error
      eyes.push({ elo, ehi, blo: m - s / 2, bhi: m + s / 2, s });
    }
    return eyes;
  })();
  const DELTA = 0.02;
  function covAt(q) {
    let hit = 0, width = 0;
    SIM.forEach((y) => {
      const w = q * (y.s + DELTA), lo = y.blo - w, hi = y.bhi + w;
      y.lo = lo; y.hi = hi; y.ok = y.elo >= lo && y.ehi <= hi;
      if (y.ok) hit++; width += hi - lo;
    });
    return { cov: hit / SIM.length, width: width / SIM.length };
  }
  function drawCov() {
    const q = $("#covSlider").value / 100;
    $("#covQ").textContent = fmt(q);
    const res = covAt(q);
    const svg = $("#covSvg"); svg.innerHTML = "";
    const X = (v) => 40 + (v - 0.05) / 0.95 * 460;
    const rowH = 10;
    svgEl("line", { x1: X(0.6), x2: X(0.6), y1: 4, y2: 312, stroke: css("--bad"), "stroke-dasharray": "4 4" }, svg);
    SIM.forEach((y, i) => {
      const yy = 8 + i * rowH;
      svgEl("rect", { x: X(Math.max(0.05, y.lo)), y: yy, width: Math.max(1, X(Math.min(1, y.hi)) - X(Math.max(0.05, y.lo))), height: rowH - 3, rx: 3,
        fill: css("--accent"), opacity: 0.22, stroke: css("--accent") }, svg);
      svgEl("rect", { x: X(y.elo), y: yy + 2, width: X(y.ehi) - X(y.elo), height: rowH - 7, fill: css("--text"), opacity: 0.75 }, svg);
      text(svg, 12, yy + 7, y.ok ? "✓" : "✗", { fill: css(y.ok ? "--ok" : "--bad"), "font-size": 10, "font-weight": 700 });
    });
    for (let t = 1; t <= 10; t++) text(svg, X(t / 10) - 8, 326, (t / 10).toFixed(1), { fill: css("--muted"), "font-size": 10 });
    $("#covPct").textContent = Math.round(res.cov * 100) + "%";
    $("#covPct").style.color = css(res.cov >= 0.9 ? "--ok" : "--bad");
    $("#covWidth").textContent = fmt(res.width);
  }
  $("#covSlider").addEventListener("input", drawCov);
  $("#covAuto").addEventListener("click", () => {
    // the smallest factor that covers 90% of these eyes (on real data, conformal uses the calibration photos)
    const scores = SIM.map((y) => Math.max(y.blo - y.elo, y.ehi - y.bhi, 0) / (y.s + DELTA)).sort((a, b) => a - b);
    const k = Math.ceil(scores.length * 0.9) - 1;
    const target = Math.min(2.5, scores[k] + 0.005);
    const from = $("#covSlider").value / 100, t0 = performance.now();
    (function anim(t) {
      const f = Math.min(1, (t - t0) / 700);
      $("#covSlider").value = Math.round((from + (target - from) * f) * 100);
      drawCov();
      if (f < 1) requestAnimationFrame(anim);
    })(t0);
  });
  drawCov();

  /* ---------- slide 8: results ---------- */
  function barChart({ items, max = 1, target, fmtV = pct, height = 220, label }) {
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 460 " + height); svg.setAttribute("class", "bar-svg");
    const top = 24, bottom = height - 36, bw = Math.min(90, 360 / items.length - 20);
    const Y = (v) => bottom - (v / max) * (bottom - top);
    if (label) text(svg, 0, 14, label, { fill: css("--muted"), "font-size": 12, "font-weight": 700 });
    svgEl("line", { x1: 40, x2: 450, y1: bottom, y2: bottom, stroke: css("--line"), "stroke-width": 2 }, svg);
    items.forEach((it, i) => {
      const x = 60 + i * (390 / items.length) + (390 / items.length - bw) / 2;
      const r = svgEl("rect", { x, y: bottom, width: bw, height: 0, rx: 5, fill: css(it.color || "--accent") }, svg);
      requestAnimationFrame(() => { r.style.transition = "all .6s"; r.setAttribute("y", Y(it.v)); r.setAttribute("height", bottom - Y(it.v)); });
      text(svg, x + bw / 2, Y(it.v) - 6, fmtV(it.v), { "text-anchor": "middle", "font-weight": 700, fill: css("--primary"), "font-size": 13 });
      text(svg, x + bw / 2, bottom + 18, it.name, { "text-anchor": "middle", fill: css("--text"), "font-size": 12 });
      if (it.sub) text(svg, x + bw / 2, bottom + 32, it.sub, { "text-anchor": "middle", fill: css("--muted"), "font-size": 10 });
    });
    if (target != null) {
      svgEl("line", { x1: 40, x2: 450, y1: Y(target), y2: Y(target), stroke: css("--bad"), "stroke-width": 2, "stroke-dasharray": "6 4" }, svg);
      text(svg, 452, Y(target) - 4, "target " + pct(target).replace(".0", ""), { "text-anchor": "end", fill: css("--bad"), "font-size": 11, "font-weight": 700 });
    }
    return svg;
  }
  const TABS = {
    test() {
      const d = D.test.D, a = D.test.A;
      const row = (k, dv, av, better) => "<tr><td>" + k + "</td><td class='" + (better === "D" ? "win" : "") + "'>" + dv + "</td><td class='" + (better === "A" ? "win" : "") + "'>" + av + "</td></tr>";
      const el = document.createElement("div"); el.className = "res-grid";
      el.innerHTML = "<div><table class='res'><tr><th></th><th>" + d.name + "</th><th>" + a.name + "</th></tr>" +
        row("Coverage of the five-expert range", pct(d.coverage) + " <span class='muted small'>[" + pct(d.ci[0]) + ", " + pct(d.ci[1]) + "]</span>", pct(a.coverage), "D") +
        row("Average interval width (CDR)", fmt(d.width, 3), fmt(a.width, 3), "A") +
        row("Heads follow expert disagreement (Spearman rho)", fmt(d.rho), fmt(a.rho), "D") +
        row("Coverage before calibration", pct(d.before), pct(a.before), "D") +
        row("Disc / cup Dice", fmt(d.dice[0], 3) + " / " + fmt(d.dice[1], 3), fmt(a.dice[0], 3) + " / " + fmt(a.dice[1], 3), "") +
        row("CDR error vs the experts' average", fmt(d.cdrErr, 3), fmt(a.cdrErr, 3), "") +
        "</table><p class='small muted' style='margin-top:.6rem'>Calibrated on 202 photos, tested on Chákṣu's official 336-photo test split.</p></div><div class='charts'></div>";
      const charts = $(".charts", el);
      charts.appendChild(barChart({ label: "Coverage after calibration", target: D.target, items: [{ name: "Full D", v: d.coverage }, { name: "Baseline A", v: a.coverage, color: "--primary-2" }] }));
      charts.appendChild(barChart({ label: "Head spread vs expert spread (rho)", max: 0.5, fmtV: (v) => fmt(v), height: 190,
        items: [{ name: "Full D", v: d.rho }, { name: "Baseline A", v: a.rho, color: "--primary-2" }] }));
      return el;
    },
    camera() {
      const el = document.createElement("div"); el.className = "res-grid";
      el.innerHTML = "<div><p>Trained and calibrated on two cameras, tested on the third. The full model loses coverage on an unseen camera; using 20 patients of the new camera for calibration brings Forus back near 90% but widens the interval.</p>" +
        "<label class='slider-row'><input type='checkbox' id='recalToggle'> Recalibrate with 20 patients of the new camera</label>" +
        "<table class='res' id='camTable'></table><p class='small muted' style='margin-top:.6rem'>" + D.camera[2].note + "</p></div><div class='charts'></div>";
      const draw = () => {
        const rc = $("#recalToggle", el).checked;
        $(".charts", el).innerHTML = "";
        $(".charts", el).appendChild(barChart({ label: rc ? "Coverage, recalibrated on the new camera" : "Coverage on the unseen camera", target: D.target,
          items: D.camera.map((c) => ({ name: c.cam, sub: "width " + fmt(rc ? c.recalWidth : c.width), v: rc ? c.recal : c.coverage, color: (rc ? c.recal : c.coverage) >= 0.9 ? "--accent" : "--warn" })) }));
        $("#camTable", el).innerHTML = "<tr><th>Camera left out</th><th>Photos</th><th>Coverage</th><th>Width</th></tr>" +
          D.camera.map((c) => "<tr><td>" + c.cam + "</td><td>" + c.n.toLocaleString() + "</td><td>" + pct(rc ? c.recal : c.coverage) + "</td><td>" + fmt(rc ? c.recalWidth : c.width) + "</td></tr>").join("");
      };
      setTimeout(() => { $("#recalToggle", el).addEventListener("change", draw); draw(); }, 0);
      return el;
    },
    papila() {
      const p = D.papila;
      const el = document.createElement("div"); el.className = "res-grid";
      el.innerHTML = "<div><p>PAPILA comes from another hospital with two experts. We used the Chákṣu calibration unchanged, as a hard outside test.</p><table class='res'>" +
        "<tr><th></th><th>Full model D</th><th>Baseline A</th></tr>" +
        "<tr><td>Coverage of both experts</td><td class='win'>" + pct(p.D.coverage) + "</td><td>" + pct(p.A.coverage) + "</td></tr>" +
        "<tr><td>Average width</td><td>" + fmt(p.D.width, 3) + "</td><td>" + fmt(p.A.width, 3) + "</td></tr>" +
        "<tr><td>Photos with no disc found</td><td>" + p.D.noDisc + " of " + p.D.n + "</td><td>" + p.A.noDisc + " of " + p.A.n + "</td></tr>" +
        "</table><p class='small' style='margin-top:.8rem'><b>Why it drops:</b> 41 photos had no disc found (counted as misses; on the rest coverage is " + pct(p.D.coverageWithDisc) +
        "), and the model reads PAPILA CDRs about 0.1 higher than its experts. Both are Sprint 2 work.</p></div><div class='charts'></div>";
      $(".charts", el).appendChild(barChart({ label: "Coverage on PAPILA (Chákṣu calibration)", target: D.target,
        items: [{ name: "Full D", v: p.D.coverage, color: "--warn" }, { name: "Baseline A", v: p.A.coverage, color: "--primary-2" }, { name: "D, disc found", v: p.D.coverageWithDisc, color: "--warn" }] }));
      return el;
    },
    claims() {
      const el = document.createElement("div");
      el.innerHTML = "<p class='muted small'>Click a claim to see how we say it.</p><div class='claims'>" +
        D.claims.map((c) => "<div class='claim " + c.level + "'><h4>" + c.claim + "<span class='verdict'>" +
          ({ ok: "holds", warn: "partly", no: "not yet" })[c.level] + "</span></h4><p>" + c.say + "</p></div>").join("") + "</div>";
      $$(".claim", el).forEach((c) => c.addEventListener("click", () => c.classList.toggle("open")));
      return el;
    }
  };
  function showTab(name) {
    $$("#resultTabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    const panel = $("#tabPanel"); panel.innerHTML = ""; panel.appendChild(TABS[name]());
  }
  $$("#resultTabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  showTab("test");

  /* ---------- slide 9: live demo, graded by the model behind this page ---------- */
  const served = location.protocol.startsWith("http");
  let lastFile = null, manualCentre = null, busy = false;
  function setModel(cls, msg) { $("#modelDot").className = "dot " + cls; $("#modelStatus").innerHTML = msg; }
  function checkModel() {
    if (!served) {
      setModel("bad", "Live grading is off: this page was opened as a file. Start it with <code>python website/start_review.py</code>");
      return;
    }
    fetch("/api/status", { cache: "no-store" }).then((r) => r.json()).then((st) => {
      if (st.ready) setModel("ok", "Model ready on the " + st.device + (st.gpu_name ? " (" + st.gpu_name + ")" : "") +
        (st.n_calib ? " · calibrated on " + st.n_calib + " photos" : " · no calibration file"));
      else if (st.loading) { setModel("warn", "Loading the model…"); setTimeout(checkModel, 1500); }
      else setModel("bad", "The model didn't load: " + (st.error || "unknown error"));
    }).catch(() => setModel("bad", "Can't reach the server. Start it with <code>python website/start_review.py</code>"));
  }
  checkModel();

  function drawResultChart(svg, heads, band, iv) {
    svg.innerHTML = "";
    const X = (v) => 30 + Math.max(0, Math.min(1, v)) * 460;
    svgEl("line", { x1: X(0), x2: X(1), y1: 95, y2: 95, stroke: css("--line"), "stroke-width": 2 }, svg);
    for (let t = 0; t <= 10; t++) {
      svgEl("line", { x1: X(t / 10), x2: X(t / 10), y1: 91, y2: 99, stroke: css("--muted") }, svg);
      text(svg, X(t / 10) - 8, 114, (t / 10).toFixed(1), { fill: css("--muted"), "font-size": 11 });
    }
    svgEl("rect", { x: X(REFER), y: 8, width: X(1) - X(REFER), height: 80, fill: css("--bad"), opacity: 0.07 }, svg);
    svgEl("line", { x1: X(REFER), x2: X(REFER), y1: 6, y2: 95, stroke: css("--bad"), "stroke-width": 2, "stroke-dasharray": "5 4" }, svg);
    text(svg, X(REFER) + 5, 18, "referral line 0.6", { fill: css("--bad"), "font-size": 11, "font-weight": 700 });
    if (iv && iv[0] != null) {
      svgEl("rect", { x: X(iv[0]), y: 52, width: Math.max(2, X(iv[1]) - X(iv[0])), height: 22, fill: css("--accent"), opacity: 0.3, stroke: css("--accent"), "stroke-width": 2 }, svg);
      text(svg, X(iv[0]), 86, "90% interval " + fmt(iv[0]) + " – " + fmt(iv[1]), { fill: css("--primary"), "font-size": 11, "font-weight": 700 });
    }
    if (band && band[0] != null) {
      svgEl("rect", { x: X(band[0]), y: 30, width: Math.max(2, X(band[1]) - X(band[0])), height: 14, fill: css("--primary"), opacity: 0.85 }, svg);
      text(svg, X(band[0]), 26, "band " + fmt(Math.max(0, band[0])) + " – " + fmt(Math.min(1, band[1])), { fill: css("--primary"), "font-size": 11, "font-weight": 700 });
    }
    (heads || []).forEach((v, i) => { if (v != null) svgEl("circle", { cx: X(v), cy: 37, r: 6, fill: css(EXPERT_VARS[i]), stroke: "#fff", "stroke-width": 1.5 }, svg); });
  }

  const OUTCOME = { "refer": "bad", "no referral": "ok", "borderline: review": "warn", "unusable": "" };
  function showResult(r) {
    $("#resultEmpty").hidden = true; $("#resultBody").hidden = false;
    if (r.photo) {
      $("#dropEmpty").hidden = true; $("#photoFig").hidden = false;
      $("#photoImg").src = r.photo; $("#photoImg").dataset.size = r.photo_size || 1280;
    }
    if (r.overlay) { $("#overlayImg").src = r.overlay; $("#overlayImg").parentElement.hidden = false; }
    else $("#overlayImg").parentElement.hidden = true;
    const b = $("#outcomeBadge");
    b.className = "badge big-badge " + (OUTCOME[r.outcome] || "");
    b.textContent = r.outcome ? r.outcome.charAt(0).toUpperCase() + r.outcome.slice(1) : "Unusable";
    const good = r.ok && r.disc_found;
    const clip = (v) => Math.max(0, Math.min(1, v));
    $("#rBand").textContent = good ? fmt(clip(r.band[0])) + " – " + fmt(clip(r.band[1])) : "–";
    $("#rInterval").textContent = good ? fmt(r.interval[0]) + " – " + fmt(r.interval[1]) : "–";
    $("#rSpread").textContent = good && r.head_spread != null ? fmt(r.head_spread) : "–";
    $("#rTime").textContent = r.seconds != null ? r.seconds.toFixed(1) + " s" : "–";
    drawResultChart($("#resultSvg"), good ? r.head_cdr : [], good ? r.band : null, good ? r.interval : null);
    $("#headChips").innerHTML = "";
    if (good) r.head_cdr.forEach((c, i) => {
      const chip = document.createElement("span");
      chip.className = "chip"; chip.style.color = css(EXPERT_VARS[i]);
      chip.textContent = "Head " + (i + 1) + " · " + (c == null ? "–" : fmt(c));
      $("#headChips").appendChild(chip);
    });
    const notes = [];
    if (r.message) notes.push(r.message);
    if (good) notes.push("Disc centre from the " + (r.centre_source === "manual" ? "position you clicked" : r.centre_source) + ". " +
      "Camera: " + r.camera + ". A wide interval means the five experts would likely disagree on this eye, so it goes to review.");
    $("#resultNote").textContent = notes.join(" ");
    $("#autoCentre").disabled = !manualCentre;
  }

  function analyse() {
    if (!lastFile || busy) return;
    if (!served) { checkModel(); showResult({ ok: false, outcome: "unusable", message: "Live grading needs the page to be opened with python website/start_review.py." }); return; }
    busy = true;
    $("#resultCard").classList.add("busy");
    setModel("warn", "Grading the photo…");
    const q = new URLSearchParams();
    if ($("#cameraSel").value) q.set("camera", $("#cameraSel").value);
    if (manualCentre) { q.set("x", manualCentre[0].toFixed(1)); q.set("y", manualCentre[1].toFixed(1)); }
    fetch("/api/analyse?" + q.toString(), { method: "POST", body: lastFile, headers: { "Content-Type": "application/octet-stream" } })
      .then((r) => r.json())
      .then((r) => { showResult(r); })
      .catch((e) => showResult({ ok: false, outcome: "unusable", message: "The server didn't answer (" + e.message + "). Is the PowerShell window still open?" }))
      .finally(() => { busy = false; $("#resultCard").classList.remove("busy"); checkModel(); });
  }
  function takeFile(f) {
    if (!f) return;
    lastFile = f; manualCentre = null; $("#clickMark").hidden = true;
    analyse();
  }
  $("#pickPhoto").addEventListener("click", (e) => { e.stopPropagation(); $("#photoInput").click(); });
  $("#photoInput").addEventListener("change", (e) => { takeFile(e.target.files[0]); e.target.value = ""; });
  const dz = $("#dropZone");
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("over"); }));
  dz.addEventListener("drop", (e) => takeFile(e.dataTransfer.files[0]));
  dz.addEventListener("dblclick", () => $("#photoInput").click());
  $("#photoImg").addEventListener("click", (e) => {
    const img = e.currentTarget, rect = img.getBoundingClientRect();
    const size = +img.dataset.size || 1280;
    const fx = (e.clientX - rect.left) / rect.width, fy = (e.clientY - rect.top) / rect.height;
    manualCentre = [fx * size, fy * size];
    const m = $("#clickMark"); m.hidden = false; m.style.left = (fx * 100) + "%"; m.style.top = (fy * 100) + "%";
    analyse();
  });
  $("#autoCentre").addEventListener("click", () => { manualCentre = null; $("#clickMark").hidden = true; analyse(); });
  $("#cameraSel").addEventListener("change", analyse);

  let ticks = {};
  try { ticks = JSON.parse(localStorage.getItem("es-checklist") || "{}"); } catch (e) { ticks = {}; }
  function drawChecklist() {
    $("#checklist").innerHTML = "";
    D.checklist.forEach((c, i) => {
      const li = document.createElement("li");
      li.textContent = c; li.classList.toggle("done", !!ticks[i]);
      li.addEventListener("click", () => { ticks[i] = !ticks[i]; try { localStorage.setItem("es-checklist", JSON.stringify(ticks)); } catch (e) {} drawChecklist(); });
      $("#checklist").appendChild(li);
    });
  }
  $("#resetChecklist").addEventListener("click", () => { ticks = {}; try { localStorage.removeItem("es-checklist"); } catch (e) {} drawChecklist(); });
  drawChecklist();

  /* ---------- slide 11: roadmap ---------- */
  D.roadmap.forEach((s, i) => {
    const b = document.createElement("button");
    b.className = s.done ? "done" : "";
    b.innerHTML = "<b>" + s.name + "</b><span>" + s.when + "<br>" + s.review + "</span>";
    b.addEventListener("click", () => {
      $$("#roadmap button").forEach((x) => x.classList.remove("active")); b.classList.add("active");
      $("#roadmapDetail").innerHTML = "<ul class='points'>" + s.items.map((x) => "<li>" + x + "</li>").join("") + "</ul>";
    });
    $("#roadmap").appendChild(b);
    if (i === 1) setTimeout(() => b.click(), 0);
  });
})();
