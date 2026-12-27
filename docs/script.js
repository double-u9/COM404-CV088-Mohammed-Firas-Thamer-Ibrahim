(function () {
  "use strict";

  /* ---------- small seeded random ---------- */
  function rng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6d2b79f5) >>> 0;
      var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ---------- hero mosaic: a generated 28x28 pink/purple pattern ---------- */
  var mosaic = document.getElementById("mosaic");
  if (mosaic && mosaic.getContext) {
    var ctx = mosaic.getContext("2d");
    var r = rng(404);
    var img = ctx.createImageData(28, 28);
    var nuclei = [];
    for (var n = 0; n < 16; n++) nuclei.push([r() * 28, r() * 28, 1 + r() * 1.8]);
    for (var y = 0; y < 28; y++) {
      for (var x = 0; x < 28; x++) {
        var wave = Math.sin(x * 0.45 + y * 0.2) * 0.5 + Math.sin(y * 0.38 - x * 0.12) * 0.5;
        var k = 0.55 + 0.25 * wave + (r() - 0.5) * 0.18;
        var cr = 236 - 40 * k, cg = 170 - 70 * k, cb = 205 - 30 * k;
        for (var j = 0; j < nuclei.length; j++) {
          var dx = x - nuclei[j][0], dy = y - nuclei[j][1];
          var d = Math.sqrt(dx * dx + dy * dy);
          if (d < nuclei[j][2]) { cr = 92 + r() * 20; cg = 58 + r() * 14; cb = 140 + r() * 20; }
        }
        var i = (y * 28 + x) * 4;
        img.data[i] = cr; img.data[i + 1] = cg; img.data[i + 2] = cb; img.data[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  /* ---------- LBP lab (mirrors lbp_riu2_codes in src/features.py, P=8, R=1) ---------- */
  var PRESETS = {
    spot:  [[60, 60, 60], [60, 200, 60], [60, 60, 60]],
    edge:  [[40, 120, 200], [40, 120, 200], [40, 120, 200]],
    flat:  [[128, 128, 128], [128, 128, 128], [128, 128, 128]],
    noise: [[200, 40, 180], [30, 120, 210], [190, 20, 170]]
  };
  var grid = PRESETS.edge.map(function (row) { return row.slice(); });
  var cellsEl = document.getElementById("cells");
  var ring = document.getElementById("ring");
  var binsEl = document.getElementById("bins");
  if (!cellsEl || !ring || !binsEl) return;

  function samples(g) {
    var out = [];
    for (var p = 0; p < 8; p++) {
      var a = (2 * Math.PI * p) / 8;
      var sx = 1 + Math.cos(a), sy = 1 - Math.sin(a);
      // Round away tiny float noise so exact grid points land on their pixel.
      sx = Math.round(sx * 1e9) / 1e9; sy = Math.round(sy * 1e9) / 1e9;
      var x0 = Math.floor(sx), y0 = Math.floor(sy);
      var x1 = Math.min(x0 + 1, 2), y1 = Math.min(y0 + 1, 2);
      var dx = sx - x0, dy = sy - y0;
      var top = g[y0][x0] * (1 - dx) + g[y0][x1] * dx;
      var bottom = g[y1][x0] * (1 - dx) + g[y1][x1] * dx;
      out.push({ v: top * (1 - dy) + bottom * dy, a: a });
    }
    return out;
  }

  function lbp(g) {
    var s = samples(g), c = g[1][1];
    var bits = s.map(function (o) { return o.v >= c - 1e-5 ? 1 : 0; });
    var trans = 0, ones = 0;
    for (var p = 0; p < 8; p++) {
      if (bits[p] !== bits[(p + 7) % 8]) trans++;
      ones += bits[p];
    }
    return { s: s, bits: bits, trans: trans, ones: ones, code: trans <= 2 ? ones : 9 };
  }

  var cellBtns = [];
  for (var rr = 0; rr < 3; rr++) {
    for (var cc = 0; cc < 3; cc++) {
      (function (row, col) {
        var b = document.createElement("button");
        b.type = "button";
        b.className = "cell" + (row === 1 && col === 1 ? " center" : "");
        b.setAttribute("role", "gridcell");
        function bump(delta) {
          var v = grid[row][col] + delta;
          if (v > 255) v = 0;
          if (v < 0) v = 255;
          grid[row][col] = v;
          clearPreset();
          render();
        }
        b.addEventListener("click", function () { bump(32); });
        var lastTouch = 0;
        b.addEventListener("contextmenu", function (e) {
          e.preventDefault();
          if (Date.now() - lastTouch > 1500) bump(-32); // touch long press is handled below
        });
        b.addEventListener("keydown", function (e) {
          if (e.key === "ArrowUp") { e.preventDefault(); bump(16); }
          else if (e.key === "ArrowDown") { e.preventDefault(); bump(-16); }
        });
        // long press on touch screens makes the cell darker
        var timer = null, longFired = false;
        b.addEventListener("touchstart", function () {
          lastTouch = Date.now();
          longFired = false;
          timer = setTimeout(function () { longFired = true; bump(-32); }, 480);
        }, { passive: true });
        b.addEventListener("touchend", function (e) {
          clearTimeout(timer);
          if (longFired) e.preventDefault();
        });
        b.addEventListener("touchmove", function () { clearTimeout(timer); }, { passive: true });
        cellsEl.appendChild(b);
        cellBtns.push({ el: b, row: row, col: col });
      })(rr, cc);
    }
  }

  for (var bi = 0; bi < 10; bi++) {
    var d = document.createElement("div");
    d.textContent = bi;
    if (bi === 9) { d.className = "nu"; d.title = "9 collects every non-uniform pattern"; }
    binsEl.appendChild(d);
  }

  var presetBtns = document.querySelectorAll("[data-preset]");
  function clearPreset() {
    presetBtns.forEach(function (b) { b.setAttribute("aria-pressed", "false"); });
  }
  presetBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      grid = PRESETS[b.dataset.preset].map(function (row) { return row.slice(); });
      clearPreset();
      b.setAttribute("aria-pressed", "true");
      render();
    });
    b.setAttribute("aria-pressed", b.dataset.preset === "edge" ? "true" : "false");
  });

  var NS = "http://www.w3.org/2000/svg";
  function el(name, attrs, text) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function render() {
    var res = lbp(grid);
    cellBtns.forEach(function (c) {
      var v = grid[c.row][c.col];
      c.el.style.background = "rgb(" + v + "," + v + "," + v + ")";
      c.el.style.color = v > 140 ? "#2a2140" : "#fff";
      c.el.textContent = v;
      c.el.setAttribute("aria-label",
        (c.row === 1 && c.col === 1 ? "Centre" : "Row " + (c.row + 1) + ", column " + (c.col + 1)) +
        ", grey level " + v + ". Activate to brighten.");
    });

    while (ring.firstChild) ring.removeChild(ring.firstChild);
    // faint pixel grid behind the circle
    for (var gy = 0; gy < 3; gy++) {
      for (var gx = 0; gx < 3; gx++) {
        var v = grid[gy][gx];
        ring.appendChild(el("rect", {
          x: 110 + (gx - 1) * 66 - 33, y: 110 + (gy - 1) * 66 - 33, width: 66, height: 66,
          fill: "rgb(" + v + "," + v + "," + v + ")", opacity: 0.28, stroke: "#d9c9b5"
        }));
      }
    }
    ring.appendChild(el("circle", { cx: 110, cy: 110, r: 66, fill: "none", stroke: "#4b3a8c", "stroke-dasharray": "3 4" }));
    res.s.forEach(function (o, p) {
      var px = 110 + 66 * Math.cos(o.a), py = 110 - 66 * Math.sin(o.a);
      ring.appendChild(el("line", { x1: 110, y1: 110, x2: px, y2: py, stroke: "#4b3a8c", "stroke-opacity": 0.25 }));
      ring.appendChild(el("circle", {
        cx: px, cy: py, r: 12,
        fill: res.bits[p] ? "#4b3a8c" : "#fff", stroke: "#4b3a8c", "stroke-width": 2
      }));
      ring.appendChild(el("text", {
        x: px, y: py + 4, "text-anchor": "middle", "font-size": 12, "font-weight": 700,
        fill: res.bits[p] ? "#fff" : "#4b3a8c"
      }, res.bits[p]));
      var lx = 110 + 94 * Math.cos(o.a), ly = 110 - 94 * Math.sin(o.a) + 4;
      ring.appendChild(el("text", { x: lx, y: ly, "text-anchor": "middle", "font-size": 10.5, fill: "#5b4f6e" }, Math.round(o.v)));
    });
    ring.appendChild(el("circle", { cx: 110, cy: 110, r: 17, fill: "#d9668f" }));
    ring.appendChild(el("text", { x: 110, y: 114, "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: "#fff" }, grid[1][1]));

    document.getElementById("bits").textContent = res.bits.join("");
    document.getElementById("trans").textContent = res.trans;
    document.getElementById("kind").textContent = res.trans <= 2 ? "uniform" : "non-uniform";
    document.getElementById("code").textContent = res.code;
    document.getElementById("why").textContent = res.trans <= 2
      ? "Two or fewer changes make it uniform, so the code is simply the number of 1s: " + res.ones + "."
      : res.trans + " changes is too many to be uniform, so it goes in the catch-all bin 9.";
    var kids = binsEl.children;
    for (var k = 0; k < kids.length; k++) kids[k].classList.toggle("on", k === res.code);
  }
  render();

  /* ---------- descriptor strip (illustrative heights) ---------- */
  var strip = document.getElementById("strip");
  if (strip) {
    var rs = rng(58);
    var lbpH = [0.22, 0.35, 0.5, 0.62, 0.7, 0.66, 0.55, 0.45, 0.38, 0.9];
    function bump(i, mu, sd) { return Math.exp(-((i - mu) * (i - mu)) / (2 * sd * sd)); }
    var groups = [
      { cls: "lbp", n: 10, h: function (i) { return lbpH[i]; } },
      { cls: "r", n: 16, h: function (i) { return 0.08 + 0.85 * bump(i, 12, 2.2) + rs() * 0.05; } },
      { cls: "g", n: 16, h: function (i) { return 0.08 + 0.8 * bump(i, 8, 2.6) + rs() * 0.05; } },
      { cls: "b", n: 16, h: function (i) { return 0.08 + 0.82 * bump(i, 11, 2.0) + rs() * 0.05; } }
    ];
    groups.forEach(function (gr, gi) {
      for (var i = 0; i < gr.n; i++) {
        var bar = document.createElement("i");
        bar.className = gr.cls + (i === 0 && gi > 0 ? " gap" : "");
        bar.style.height = Math.round(Math.min(1, gr.h(i)) * 100) + "%";
        strip.appendChild(bar);
      }
    });
  }

  /* ---------- gentle reveal ---------- */
  var targets = document.querySelectorAll(".block h2, .block .sub, .panel, .card, .fig, .table-wrap, .term, .classes, .files-list");
  if ("IntersectionObserver" in window && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
      });
    }, { rootMargin: "0px 0px -8% 0px" });
    targets.forEach(function (t) { t.classList.add("reveal"); io.observe(t); });
  }
})();
