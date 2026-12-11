/* Retention Lab dashboard: hash router + five views. Data comes from the FastAPI /api/* routes. */
(function () {
  "use strict";
  const { h, lineChart, dotWhisker, hbar, stackedHbar, columns, chartCard, table, fmtLongDate } = window.Charts;
  const view = document.getElementById("view");

  // ------------------------------------------------------------------ data
  const memo = new Map();
  function api(path) {
    if (memo.has(path)) return memo.get(path);
    const p = fetch(path).catch(() => {
      const err = new Error("Can't reach the API server. Check that it is running, then try again.");
      err.network = true;
      throw err;
    }).then(async (r) => {
      if (!r.ok) {
        let msg = r.statusText;
        try {
          const d = (await r.json()).detail;
          // FastAPI validation errors arrive as a list of {loc, msg}; show their messages
          if (Array.isArray(d)) msg = d.map((x) => x.msg || String(x)).join("; ");
          else if (d) msg = String(d);
        } catch (e) { /* not JSON */ }
        const err = new Error(msg);
        err.status = r.status;
        throw err;
      }
      return r.json();
    });
    memo.set(path, p);
    p.catch(() => memo.delete(path));
    return p;
  }

  // ------------------------------------------------------------------ formatting
  const isNum = (v) => typeof v === "number" && isFinite(v);
  const pct = (v, d = 0) => (isNum(v) ? `${(v * 100).toFixed(d)}%` : "–");
  const pp = (v, d = 1) => (isNum(v) ? `${(v * 100).toFixed(d)} pp` : "–");
  const num = (v, d = 0) => (isNum(v) ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "–");
  const money = (v, d = 0) => (isNum(v) ? `${v < 0 ? "−" : ""}$${Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d })}` : "–");
  const signed = (v, d = 1) => (isNum(v) ? `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}` : "–");
  const cap = (s) => (s ? String(s).charAt(0).toUpperCase() + String(s).slice(1) : "");
  const MODEL_COLORS = {
    xgboost: "var(--series-1)",
    logistic_regression: "var(--series-2)",
    random_forest: "var(--series-3)",
    usage_drop_rule: "var(--series-4)",
  };

  // ------------------------------------------------------------------ building blocks
  function setTitle(title, sub) {
    document.getElementById("page-title").textContent = title;
    document.getElementById("page-sub").textContent = sub || "";
    document.title = `${title} · Retention Lab`;
  }
  function hero(label, value, unit, note, extra) {
    return h("section", { class: "card hero" },
      h("div", { class: "label", text: label }),
      h("div", { class: "value" }, value, unit ? h("small", { text: unit }) : null),
      extra || null,
      note ? h("div", { class: "note", text: note }) : null);
  }
  // Decorative line icons for figure tiles, picked from the tile's label (static markup only).
  const ICONS = {
    users: '<circle cx="8" cy="7" r="3"/><path d="M2.5 17c.8-3 3-4.5 5.5-4.5s4.7 1.5 5.5 4.5"/><path d="M13.5 4.2a3 3 0 0 1 0 5.6M15.5 12.8c1.2.6 2 1.9 2.4 4.2"/>',
    card: '<rect x="2.5" y="4.5" width="15" height="11" rx="2"/><path d="M2.5 8.5h15M6 12.5h3"/>',
    gauge: '<path d="M3 14a7 7 0 1 1 14 0"/><path d="M10 14l3.5-4"/><circle cx="10" cy="14" r="1.2"/>',
    target: '<circle cx="10" cy="10" r="7"/><circle cx="10" cy="10" r="3.5"/><circle cx="10" cy="10" r=".8"/>',
    flask: '<path d="M8 3v5l-4.5 8h13L12 8V3M7 3h6"/><path d="M5.5 12.5h9"/>',
    coin: '<circle cx="10" cy="10" r="7"/><path d="M12.3 7.6c-.5-.8-1.3-1.1-2.3-1.1-1.3 0-2.3.7-2.3 1.7 0 2.4 4.8 1.2 4.8 3.7 0 1-1 1.7-2.5 1.7-1.1 0-2-.4-2.5-1.2M10 5v1.5M10 13.5V15"/>',
    calendar: '<rect x="3" y="4.5" width="14" height="12" rx="2"/><path d="M3 8.5h14M7 2.5v3M13 2.5v3"/>',
    wave: '<path d="M2 10h3l2-5 4 10 2-5h5"/>',
    scale: '<path d="M10 3v14M5 17h10M4 7h12M4 7l-2 5a2.5 2.5 0 0 0 4 0zM16 7l-2 5a2.5 2.5 0 0 0 4 0z"/>',
    split: '<path d="M10 3v5M10 8l-5 5v4M10 8l5 5v4"/>',
    spark: '<path d="M3 15l4-5 3 3 7-8"/>',
  };
  function iconFor(label) {
    const l = label.toLowerCase();
    const pick = [
      [/billing|dunning|payment/, "card"], [/cutoff|risk|position/, "gauge"], [/experiment|arm|assign|random/, "split"],
      [/value|\$|cost|net|break/, "coin"], [/churner|hits|precision|reached|found/, "target"], [/drift|psi|stab/, "wave"],
      [/calibrat|honest/, "scale"], [/week|monday|days/, "calendar"], [/account|scored|enrol|treated/, "users"],
    ].find(([re]) => re.test(l));
    return pick ? pick[1] : "spark";
  }
  function icon(name) {
    const el = h("span", { class: "tile-ico", "aria-hidden": "true" });
    el.innerHTML = `<svg viewBox="0 0 20 20">${ICONS[name] || ICONS.spark}</svg>`;
    return el;
  }
  function tile(label, value, unit, sub) {
    return h("section", { class: "card tile" },
      h("div", { class: "tile-top" }, h("div", { class: "label", text: label }), icon(iconFor(label))),
      h("div", { class: "value" }, value, unit ? h("small", { text: unit }) : null),
      sub ? (typeof sub === "string" ? h("div", { class: "sub", text: sub }) : h("div", { class: "sub" }, sub)) : null);
  }
  function card(title, subtitle, ...children) {
    return h("section", { class: "card" },
      h("div", { class: "card-head" }, h("div", {}, h("h2", { text: title }), subtitle ? h("p", { text: subtitle }) : null)),
      ...children);
  }
  function status(kind, text, large) {
    return h("span", { class: `status ${kind}${large ? " lg" : ""}`, text });
  }
  function meter(p) {
    return h("div", { class: "meter", title: `${pct(p, 1)} chance the paid subscription ends within 30 days` },
      h("div", { class: "meter-track" }, h("div", { class: "meter-fill", style: { width: `${Math.min(100, p * 100)}%` } })),
      h("span", { class: "meter-val", text: pct(p) }));
  }
  function reasonChips(reasons) {
    return h("div", { class: "chips" }, (reasons || []).map((r, i) => h("span", { class: `chip${i === 0 ? " lead" : ""}`, text: r })));
  }
  function renewalText(d) {
    if (!isNum(d)) return "–";
    if (d < 0) return `overdue ${-d}d`;
    if (d === 0) return "today";
    return `in ${d}d`;
  }
  function errorView(e) {
    const msg = e.message || String(e);
    const badInput = e.status === 400 || e.status === 422;
    // The pipeline hint helps when the server failed, the page itself broke on partial artifacts
    // (no HTTP status), or the server says a file is missing. The regex only reads 404s, whose
    // messages never echo free text from the address, so a URL cannot switch the hint on.
    const artifactHint = !e.network && (!e.status || e.status >= 500 ||
      (e.status === 404 && /run the pipeline|run `churnlab/.test(msg)));
    const title = e.network ? "Server unreachable" : e.status === 404 ? "Not found" : badInput ? "Check the address" : "Something went wrong";
    setTitle(title, "");  // don't leave the previous page's heading above the error
    // a link to the address you are already on fires no hashchange, so skip it there
    const atLatestWeek = ["", "#", "#/", "#/week"].includes(location.hash);
    return h("div", { class: "error" },
      h("h2", { text: title }),
      h("p", { class: "muted", text: msg }),
      artifactHint
        ? h("p", { class: "small muted" }, "Artifacts come from the pipeline: run ", h("code", { text: "make all" }), " (or the ", h("code", { text: "churnlab" }), " stages) first.")
        : null,
      h("p", { class: "error-actions" },
        // retrying a bad address cannot help; anything else may be transient
        badInput ? null : h("button", { class: "btn", type: "button", text: "Try again", onclick: () => route() }),
        atLatestWeek ? null : h("a", { href: "#/week", text: "Back to this week's call list" })));
  }
  function safeDecode(s) {
    try { return decodeURIComponent(s); } catch (e) { return s; }
  }
  function badRequest(message) {
    const err = new Error(message);
    err.status = 422;
    return err;
  }

  // ------------------------------------------------------------------ motion
  // Cards rise into view as they scroll in; figures count up; charts draw once their card is visible.
  // Everything here is skipped when the reader asks for reduced motion.
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const motionOK = () => !reducedMotion.matches;
  const NUM_RE = /\d[\d,]*(?:\.\d+)?/g;

  // Wrap a figure's first numeric text so it can count up. Screen readers get the final text only.
  function prepareCount(el) {
    if (el._count || !motionOK()) return;
    const tn = [...el.childNodes].find((n) => n.nodeType === 3 && /\d/.test(n.nodeValue));
    if (!tn) return;
    const final = tn.nodeValue;
    const tokens = final.match(NUM_RE).map((t) => ({
      v: parseFloat(t.replace(/,/g, "")), d: (t.split(".")[1] || "").length, comma: t.includes(","),
    }));
    const frame = (k) => {
      let i = 0;
      return final.replace(NUM_RE, () => {
        const t = tokens[i++], x = t.v * k;
        return t.comma ? x.toLocaleString("en-US", { minimumFractionDigits: t.d, maximumFractionDigits: t.d }) : x.toFixed(t.d);
      });
    };
    const vis = h("span", { class: "countup", "aria-hidden": "true", text: frame(0) });
    tn.replaceWith(h("span", { class: "sr-only", text: final }), vis);
    el._count = { vis, frame, final };
  }
  function startCount(el) {
    const c = el._count;
    if (!c) return;
    const t0 = performance.now(), dur = 1300;
    cancelAnimationFrame(c.raf);
    const step = (now) => {
      const p = Math.min(1, (now - t0) / dur);
      c.vis.textContent = p >= 1 ? c.final : c.frame(1 - Math.pow(1 - p, 3));
      if (p < 1) c.raf = requestAnimationFrame(step);
    };
    c.raf = requestAnimationFrame(step);
  }

  const seen = "IntersectionObserver" in window
    ? new IntersectionObserver((entries) => {
      for (const e of entries) if (e.isIntersecting) { seen.unobserve(e.target); reveal(e.target); }
    }, { threshold: 0.12, rootMargin: "0px 0px -32px 0px" })
    : null;
  function reveal(card) {
    card.classList.add("inview");
    card.querySelectorAll(".hero .value, .tile .value").forEach(startCount);
    if (card.classList.contains("carousel")) card.dispatchEvent(new Event("carousel:shown"));
  }
  function animateView(root) {
    const cards = root.querySelectorAll(".card, .toolbar, .callout");
    if (!motionOK() || !seen) { cards.forEach(reveal); return; }
    cards.forEach((c) => {
      c.querySelectorAll(".hero .value, .tile .value").forEach(prepareCount);
      // cards side by side in a grid arrive one after another
      const grid = c.parentElement && c.parentElement.classList.contains("grid") ? c.parentElement : null;
      c.style.setProperty("--reveal-delay", grid ? `${[...grid.children].indexOf(c) * 80}ms` : "0ms");
      c.classList.add("reveal");
      c.addEventListener("transitionend", function done(ev) {
        if (ev.target !== c || ev.propertyName !== "opacity") return;
        c.classList.remove("reveal");  // back to the normal hover transitions
        c.removeEventListener("transitionend", done);
      });
      seen.observe(c);
    });
  }

  // A soft light that follows the pointer across cards (pointer devices only).
  // The glow is a small layer of its own (.spot-layer, added on first hover) moved with a transform at
  // most once per frame: no restyle or repaint of the card. The carousel keeps its fixed glow.
  if (matchMedia("(hover: hover)").matches) {
    let spot = null, sx = 0, sy = 0, raf = 0;
    document.addEventListener("pointermove", (e) => {
      const c = e.target.closest && e.target.closest(".card");
      if (!c || c.classList.contains("carousel")) return;
      spot = c; sx = e.clientX; sy = e.clientY;
      if (raf) return;
      raf = requestAnimationFrame(() => {
        raf = 0;
        if (!spot._glow) {
          spot._glow = h("i");
          spot.prepend(h("span", { class: "spot-layer", "aria-hidden": "true" }, spot._glow));
        }
        const r = spot.getBoundingClientRect();
        spot._glow.style.transform = `translate3d(${Math.round(sx - r.left)}px, ${Math.round(sy - r.top)}px, 0)`;
      });
    }, { passive: true });
  }

  // ------------------------------------------------------------------ highlights carousel
  // Auto-advances every 7 s; pauses on hover, on focus and with its pause button; swipe or arrow keys
  // move it by hand. With reduced motion it never advances on its own.
  const ICON_PREV = '<svg viewBox="0 0 20 20"><path d="M12 4l-6 6 6 6"/></svg>';
  const ICON_NEXT = '<svg viewBox="0 0 20 20"><path d="M8 4l6 6-6 6"/></svg>';
  const ICON_PAUSE = '<svg viewBox="0 0 20 20"><path d="M7 4v12M13 4v12"/></svg>';
  const ICON_PLAY = '<svg viewBox="0 0 20 20"><path d="M6 4l10 6-10 6z"/></svg>';
  function carousel(label) {
    const DUR = 7000;
    const slides = [];
    let idx = 0, timer = null, warm = null, hover = false, userPaused = !motionOK(), shown = false;
    const iconBtn = (cls, aria, svgMarkup) => { const b = h("button", { class: `car-btn ${cls}`, type: "button", "aria-label": aria }); b.innerHTML = svgMarkup; return b; };
    const track = h("div", { class: "car-track", "aria-live": "off" });
    const dots = h("div", { class: "car-dots", role: "group", "aria-label": "Choose a highlight" });
    const counter = h("span", { class: "car-count" });
    const prev = iconBtn("car-prev", "Previous highlight", ICON_PREV);
    const next = iconBtn("car-next", "Next highlight", ICON_NEXT);
    const pause = iconBtn("car-pause", "", "");
    const fill = h("span", { class: "car-progress-fill" });
    const photos = h("div", { class: "car-photos", "aria-hidden": "true" });
    const root = h("section", { class: "card carousel", "aria-roledescription": "carousel", "aria-label": label },
      photos,
      h("div", { class: "car-shade", "aria-hidden": "true" }),
      h("div", { class: "car-aurora", "aria-hidden": "true" }, h("i"), h("i"), h("i")),
      track,
      h("div", { class: "car-foot" }, dots, h("div", { class: "car-ctrls" }, counter, prev, pause, next)),
      h("div", { class: "car-progress", "aria-hidden": "true" }, fill));

    const running = () => !userPaused && !hover && slides.length > 1 && document.contains(root);
    function sync() {
      slides.forEach((s, i) => {
        const on = i === idx;
        s.el.classList.toggle("active", on);
        s.photo.classList.toggle("active", on);
        if (on) s.photo.classList.add("load");  // its picture downloads only once it is shown
        s.el.setAttribute("aria-label", `${i + 1} of ${slides.length}`);
        s.el.inert = !on;
        s.dot.setAttribute("aria-current", on ? "true" : "false");
      });
      counter.textContent = `${String(idx + 1).padStart(2, "0")} / ${String(slides.length).padStart(2, "0")}`;
      root.classList.toggle("single", slides.length < 2);
      pause.innerHTML = userPaused ? ICON_PLAY : ICON_PAUSE;
      pause.setAttribute("aria-label", userPaused ? "Play the highlights" : "Pause the highlights");
      track.setAttribute("aria-live", running() ? "off" : "polite");
    }
    function schedule() {
      clearTimeout(timer);
      clearTimeout(warm);
      fill.classList.remove("run");
      void fill.offsetWidth;  // restart the progress line
      if (running()) {
        fill.style.animationDuration = `${DUR}ms`;
        fill.classList.add("run");
        timer = setTimeout(() => { if (document.contains(root)) go(idx + 1); }, DUR);
        // fetch the next slide's picture a few seconds before it is due
        warm = setTimeout(() => { const n = slides[(idx + 1) % slides.length]; if (n) n.photo.classList.add("load"); }, DUR - 3500);
      }
      track.setAttribute("aria-live", running() ? "off" : "polite");
    }
    function go(i) {
      if (!slides.length) return;
      idx = (i + slides.length) % slides.length;
      sync();
      if (shown) startCount(slides[idx].stat);
      schedule();
    }
    function add(s) {
      const stat = h("div", { class: "car-stat value" }, s.stat, s.unit ? h("small", { text: s.unit }) : null);
      prepareCount(stat);
      const el = h("div", { class: "car-slide", role: "group", "aria-roledescription": "slide" },
        h("div", { class: "car-kicker" }, h("span", { class: "car-tag", text: s.tag }), s.kicker ? h("span", { text: s.kicker }) : null),
        h("div", { class: "car-body" }, stat,
          h("div", { class: "car-copy" },
            h("p", { class: "car-text", text: s.text }),
            s.href ? h("a", { class: "car-cta", href: s.href }, s.cta, h("span", { "aria-hidden": "true", text: " →" })) : null)));
      const n = slides.length;
      const dot = h("button", { type: "button", class: "car-dot", "aria-label": `Show highlight ${n + 1}: ${s.tag}` });
      dot.addEventListener("click", () => go(n));
      // the picture for a slide is chosen in app.css by its data-photo name (url() there resolves next to the stylesheet)
      const photo = h("div", { class: "car-photo", "data-photo": s.photo || "none" });
      photos.appendChild(photo);
      slides.push({ el, stat, dot, photo });
      track.appendChild(el);
      dots.appendChild(dot);
      sync();
      if (slides.length === 2) schedule();  // a second slide makes it a carousel
    }

    prev.addEventListener("click", () => go(idx - 1));
    next.addEventListener("click", () => go(idx + 1));
    pause.addEventListener("click", () => { userPaused = !userPaused; sync(); schedule(); });
    root.addEventListener("mouseenter", () => { hover = true; schedule(); });
    root.addEventListener("mouseleave", () => { hover = false; schedule(); });
    root.addEventListener("focusin", () => { hover = true; schedule(); });
    root.addEventListener("focusout", (e) => { if (!root.contains(e.relatedTarget)) { hover = false; schedule(); } });
    root.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") { e.preventDefault(); go(idx - 1); }
      if (e.key === "ArrowRight") { e.preventDefault(); go(idx + 1); }
    });
    let x0 = null;
    root.addEventListener("pointerdown", (e) => { if (e.pointerType === "touch") x0 = e.clientX; });
    root.addEventListener("pointerup", (e) => {
      if (x0 === null) return;
      const dx = e.clientX - x0;
      x0 = null;
      if (Math.abs(dx) > 45) go(idx + (dx < 0 ? 1 : -1));
    });
    // the first slide counts up when the carousel scrolls into view
    root.addEventListener("carousel:shown", () => { shown = true; if (slides[idx]) startCount(slides[idx].stat); schedule(); });
    return { el: root, add };
  }

  function weekHighlights(week, data, randomExpected) {
    const s = data.summary;
    const car = carousel("Lab highlights");
    const topAcct = data.accounts[0];
    car.add({
      tag: "This week", kicker: `Scoring Monday ${fmtLongDate(week)}`, photo: "week",
      stat: `${(s.expected_churners_in_list / randomExpected).toFixed(1)}×`, unit: "vs a random list",
      text: `${num(s.expected_churners_in_list, 1)} expected churners in this week's ${s.k} calls, against ${num(randomExpected, 1)} on a random list of the same size.`,
      href: topAcct ? `#/account/${topAcct.account_id}?w=${week}` : null,
      cta: topAcct ? `Open the top account, ${topAcct.account_id}` : null,
    });
    // the other pages' headline results arrive in the background and join the rotation
    Promise.allSettled([api("/api/models"), api("/api/experiment"), api("/api/monitoring")]).then(([m, e, mo]) => {
      if (m.status === "fulfilled") {
        const d = m.value, k = d.k;
        const ops = Object.fromEntries((d.ops || []).map((o) => [o.model, o]));
        const nWeeks = d.weekly.length / d.models.length;
        if (ops.xgboost && ops.usage_drop_rule) {
          car.add({
            tag: "Model performance", kicker: `Synthetic ranking backtest · ${nWeeks} test weeks`, photo: "models",
            stat: `${num(ops.xgboost.voluntary_per_k, 1)} vs ${num(ops.usage_drop_rule.voluntary_per_k, 1)}`, unit: `per ${k} call slots`,
            text: `Future voluntary churners on the XGBoost list vs the tuned usage-drop rule, with dunning accounts routed to billing for both. A list, not a save: the experiment tests whether calls help.`,
            href: "#/models", cta: "See model performance",
          });
        }
        const leak = d.leaky_demo || [];
        const honest = leak.find((x) => x.feature_set === "honest features");
        const leaky = leak.find((x) => x.feature_set !== "honest features");
        if (honest && leaky) {
          car.add({
            tag: "Leakage audit", kicker: "Checked, not assumed", photo: "leakage",
            stat: `${num(honest.test_precision_at_k, 2)} → ${num(leaky.test_precision_at_k, 2)}`, unit: `precision@${k}`,
            text: `What three realistic leaky columns would do to the headline number. Features are rebuilt point-in-time and checked against production, so the honest figure is the one reported.`,
            href: "#/models", cta: "See the audit",
          });
        }
      }
      if (e.status === "fulfilled") {
        const d = e.value, econ = d.economics, itt = d.itt;
        const [word, ...why] = String(d.decision.verdict || "").split(":");
        car.add({
          tag: "Retention experiment", kicker: "Simulated · pre-registered", photo: "experiment",
          stat: money(econ.net_value_per_contact, 2), unit: "net per assigned account",
          text: `Churn fell ${pp(itt.reduction)} (95% CI ${pp(itt.ci_low)} to ${pp(itt.ci_high)}) against a ${pp(econ.break_even_reduction)} break-even. Verdict: ${word.trim().toLowerCase()}${why.length ? ", " + why.join(":").trim() : "."}`,
          href: "#/experiment", cta: "See the readout",
        });
      }
      if (mo.status === "fulfilled") {
        const d = mo.value, w = d.weeks, t = d.thresholds, k = d.k || 100;
        const stable = w.filter((x) => x.status === "stable").length;
        const maxPsi = Math.max(...w.map((x) => x.score_psi));
        const realized = w.filter((x) => isNum(x.realized_precision_at_k));
        const meanPrec = realized.reduce((a, x) => a + x.realized_precision_at_k, 0) / (realized.length || 1);
        car.add({
          tag: "Monitoring", kicker: `${w.length} weeks after training`, photo: "monitoring",
          stat: `${stable}`, unit: `of ${w.length} weeks stable`,
          text: `Score drift peaked at PSI ${num(maxPsi, 3)}, ${maxPsi < t.watch ? "under" : "past"} the ${t.watch} watch line. Realized precision@${k} averaged ${pct(meanPrec, 1)} once labels closed.`,
          href: "#/monitoring", cta: "See monitoring",
        });
      }
    });
    return car.el;
  }

  /* Sortable table. columns: [{key,label,num,sort,render(row)->node|string}] */
  function dataTable(columns, rows, { onRow, rowLabel, initialSort } = {}) {
    let sortKey = initialSort ? initialSort.key : null;
    let dir = initialSort ? initialSort.dir : 1;
    const tbody = h("tbody");
    let drawn = false;
    const ths = columns.map((c) => {
      const th = h("th", { class: [c.num ? "num" : "", c.sort ? "sortable" : ""].join(" ").trim() || null, scope: "col", text: c.label });
      if (c.sort) {
        th.tabIndex = 0;
        const go = () => {
          if (sortKey === c.key) dir = -dir; else { sortKey = c.key; dir = c.sortDir || 1; }
          draw();
        };
        th.addEventListener("click", go);
        th.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
      }
      return th;
    });
    const draw = () => {
      ths.forEach((th, i) => th.setAttribute("aria-sort", columns[i].key === sortKey ? (dir > 0 ? "ascending" : "descending") : "none"));
      const sorted = rows.slice();
      if (sortKey) {
        const col = columns.find((c) => c.key === sortKey);
        const val = col.sortValue || ((r) => r[sortKey]);
        sorted.sort((a, b) => {
          const va = val(a), vb = val(b);
          if (va === null || va === undefined) return 1;
          if (vb === null || vb === undefined) return -1;
          return (va > vb ? 1 : va < vb ? -1 : 0) * dir;
        });
      }
      if (drawn) tbody.classList.add("redraw");  // a re-sort skips the bars' entrance animation
      drawn = true;
      tbody.replaceChildren(...sorted.map((r) => {
        const tr = h("tr", onRow ? { class: "clickable", tabindex: 0, "aria-label": rowLabel ? rowLabel(r) : null } : {},
          columns.map((c) => {
            const content = c.render ? c.render(r) : r[c.key];
            const td = h("td", { class: c.cls || (c.num ? "num" : null) });
            if (content instanceof Node) td.appendChild(content);
            else td.textContent = content === null || content === undefined ? "–" : String(content);
            return td;
          }));
        if (onRow) {
          tr.addEventListener("click", () => onRow(r));
          tr.addEventListener("keydown", (e) => { if (e.key === "Enter") onRow(r); });
        }
        return tr;
      }));
      if (!sorted.length) tbody.replaceChildren(h("tr", {}, h("td", { colspan: columns.length, class: "empty", text: "No accounts match." })));
    };
    draw();
    return h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ths)), tbody));
  }

  // ------------------------------------------------------------------ view: this week's list
  async function viewWeek(r) {
    const weeks = await api("/api/weeks");
    const week = r.params.get("w") || weeks.latest;
    const data = await api(`/api/week/${week}`);
    const s = data.summary;
    const randomExpected = (s.expected_churners_all / s.accounts_scored) * s.k;
    setTitle("This week's call list", `Scoring Monday ${fmtLongDate(week)} · top ${s.k} accounts by 30-day churn risk`);

    // filter row: the week picker scopes everything below it
    const select = h("select", { id: "week-select" });
    const groups = {};
    for (const w of weeks.weeks.slice().reverse()) {
      const g = w.block || "gap";
      (groups[g] = groups[g] || []).push(w.week);
    }
    const groupNames = { experiment: "Experiment period", test: "Test weeks (held out)", val: "Validation weeks", train: "Training weeks", gap: "Gap weeks (between splits)" };
    for (const g of ["experiment", "test", "val", "train", "gap"]) {
      if (!groups[g]) continue;
      const og = h("optgroup", { label: groupNames[g] });
      for (const w of groups[g]) og.appendChild(h("option", { value: w, text: fmtLongDate(w), selected: w === week }));
      select.appendChild(og);
    }
    select.addEventListener("change", () => { location.hash = `#/week?w=${select.value}`; });

    const search = h("input", { type: "search", placeholder: "Account id or reason…", "aria-label": "Filter the list" });
    const count = h("span", { class: "count" });
    const filters = h("div", { class: "filters toolbar" },
      h("label", { class: "field" }, "Scoring Monday", select),
      h("label", { class: "field" }, "Find in list", search),
      h("span", { class: "spacer" }), count);

    const closed = s.labels_closed;
    const heroNote = closed
      ? `Sum of calibrated probabilities. Labels have closed: ${s.actual_churners_in_list} of these ${s.k} actually churned.`
      : "Sum of calibrated probabilities. Labels close 30 days after the Monday.";
    const top = Math.max(s.expected_churners_in_list, randomExpected, closed ? s.actual_churners_in_list : 0) || 1;
    const bar = (label, v, cls) => h("div", { class: "compare-row" },
      h("span", { text: label }),
      h("div", { class: "compare-track" }, h("div", { class: `compare-fill${cls ? " " + cls : ""}`, style: { width: `${(v / top) * 100}%` } })),
      h("span", { class: "compare-val", text: num(v, 1) }));
    const compare = h("div", { class: "compare", role: "img",
      "aria-label": `Expected churners: this list ${num(s.expected_churners_in_list, 1)}, a random list ${num(randomExpected, 1)}` },
      bar("This list", s.expected_churners_in_list), bar(`Random ${s.k}`, randomExpected, "muted"));
    const tiles = h("div", { class: "grid grid-hero" },
      hero(`Expected churners among this week's ${s.k} calls`, num(s.expected_churners_in_list, 1), `of ${s.k}`, heroNote, compare),
      tile("Accounts scored", num(s.accounts_scored), null, "Active, no pending cancellation"),
      tile("Routed to billing", num(s.routed_to_billing), null, "Renewal charge failing → dunning workflow, not a call"),
      tile("List cutoff", pct(s.list_cutoff), "risk", `The ${s.k}th account's 30-day churn probability`));

    const cols = [
      { key: "rank", label: "#", cls: "rank", sort: true, render: (a) => h("span", { class: `rank-badge${a.rank <= 3 ? " top" : ""}`, text: String(a.rank) }) },
      // plan rides under the id, leaving the reasons column room to stay on one or two lines
      { key: "account_id", label: "Account", cls: "acct", sort: true, render: (a) => h("div", { class: "acct-cell" },
        h("span", { text: String(a.account_id) }), h("span", { class: "pill-plan", text: `${a.plan} · ${a.billing_cycle}` })) },
      { key: "churn_probability", label: "30-day risk", sort: true, sortDir: -1, render: (a) => meter(a.churn_probability) },
      { key: "reasons", label: "Why now (model reasons)", cls: "reasons", render: (a) => reasonChips(a.reasons) },
      { key: "mrr", label: "MRR", num: true, sort: true, sortDir: -1, render: (a) => money(a.mrr) },
      { key: "days_until_renewal", label: "Renewal", num: true, sort: true, render: (a) => renewalText(a.days_until_renewal) },
      { key: "login_days_30", label: "Logins (30d)", num: true, sort: true, render: (a) => num(a.login_days_30) },
    ];
    if (closed) {
      cols.push({
        key: "outcome", label: "Outcome", sort: true, cls: "nowrap",
        render: (a) => a.outcome === "churned"
          ? h("span", { class: "outcome-churned", text: `Churned${a.churn_type ? " · " + a.churn_type : ""}` })
          : h("span", { class: "outcome-stayed", text: "Stayed" }),
      });
    }
    const tableHolder = h("div");
    const drawTable = () => {
      const q = search.value.trim().toLowerCase();
      const rows = q
        ? data.accounts.filter((a) => String(a.account_id).includes(q) || a.reasons.some((x) => x.toLowerCase().includes(q)) || a.plan.includes(q))
        : data.accounts;
      count.textContent = `Showing ${rows.length} of ${data.accounts.length} accounts`;
      if (tableHolder.firstChild) tableHolder.classList.add("redraw");  // typing: no entrance animation
      tableHolder.replaceChildren(dataTable(cols, rows, {
        initialSort: { key: "rank", dir: 1 },
        onRow: (a) => { location.hash = `#/account/${a.account_id}?w=${week}`; },
        rowLabel: (a) => `Rank ${a.rank}, account ${a.account_id}, risk ${pct(a.churn_probability)}`,
      }));
    };
    search.addEventListener("input", drawTable);
    drawTable();

    const listCard = card(
      "Call list",
      closed
        ? "Ranked by calibrated 30-day churn probability. This week's labels have closed, so the outcome column shows what happened. Select a row for the account's history."
        : "Ranked by calibrated 30-day churn probability. Reasons are the features that pushed this account's risk up the most (SHAP). Select a row for the account's history.",
      tableHolder);
    return h("div", { class: "stack" }, weekHighlights(week, data, randomExpected), filters, tiles, listCard);
  }

  // ------------------------------------------------------------------ view: account
  async function viewAccount(r) {
    if (!r.arg) {
      setTitle("Account lookup", "Risk history, reasons and experiment arm for one account");
      const weeks = await api("/api/weeks");
      const latest = await api(`/api/week/${weeks.latest}`);
      const input = h("input", { inputmode: "numeric", placeholder: "e.g. 42395", "aria-label": "Account id" });
      const hint = h("span", { class: "small muted", role: "status" });
      const form = h("form", { class: "filters", onsubmit: (e) => {
        e.preventDefault();
        const v = input.value.trim();
        if (/^\d+$/.test(v)) location.hash = `#/account/${v}`;
        else hint.textContent = v ? "Account ids are whole numbers, e.g. 42395." : "";
      } },
        h("label", { class: "field" }, "Account id", input), h("button", { class: "btn", type: "submit", text: "Open account" }), hint);
      const top = latest.accounts.slice(0, 8).map((a) =>
        h("a", { class: "chip lead", href: `#/account/${a.account_id}`, text: `#${a.rank} · ${a.account_id} · ${pct(a.churn_probability)}` }));
      return h("div", { class: "stack" },
        card("Find an account", "Open any account id to see its weekly risk, what drives it, and whether it is in the experiment.", form),
        card(`Top of this week's list (${fmtLongDate(weeks.latest)})`, null, h("div", { class: "chips" }, top)));
    }

    const id = safeDecode(r.arg);  // tolerate %31%32 (=12) and a stray "%"
    if (!/^\d+$/.test(id)) throw badRequest(`"${id}" is not an account id: ids are whole numbers, e.g. 42395.`);
    const hist = await api(`/api/accounts/${id}/history`);
    const week = r.params.get("w") && hist.history.some((x) => x.week === r.params.get("w")) ? r.params.get("w") : hist.last_week;
    const detail = await api(`/accounts/${id}?week=${week}`);
    const pr = hist.profile;
    setTitle(`Account ${id}`, `Active on ${hist.history.length} scoring Mondays · ${fmtLongDate(hist.first_week)} to ${fmtLongDate(hist.last_week)}`);

    const statusChip = hist.churned
      ? status("critical", `Churned${hist.churn_type ? " · " + hist.churn_type : ""} (within 30 days of ${fmtLongDate(hist.last_week)})`)
      : status("good", "Active");
    const head = h("section", { class: "card" },
      h("div", { class: "account-head" },
        h("h2", { text: `Account ${id}` }),
        statusChip,
        h("div", { class: "chips" },
          [pr.plan && cap(pr.plan) + " plan", pr.billing_cycle && cap(pr.billing_cycle), pr.industry && cap(pr.industry), pr.company_size && `${pr.company_size} employees`, pr.region]
            .filter(Boolean).map((t) => h("span", { class: "chip", text: t })))));

    const idx = hist.history.findIndex((x) => x.week === week);
    const prev = idx >= 4 ? hist.history[idx - 4].churn_probability : null;
    const delta = prev !== null ? detail.churn_probability - prev : null;
    const deltaEl = delta !== null
      ? h("span", { class: delta > 0 ? "delta-bad" : "delta-good", text: `${signed(delta * 100, 1)} pts vs 4 weeks earlier` })
      : null;
    const tiles = h("div", { class: "grid grid-hero" },
      hero(`30-day churn risk on ${fmtLongDate(week)}`, pct(detail.churn_probability, 1), null, null,
        h("div", {}, deltaEl, h("div", { style: { marginTop: "10px" } }, reasonChips((detail.reasons || "").split("; ").filter(Boolean))))),
      tile("Call-list position", detail.in_dunning ? "Billing" : `#${num(detail.call_list_rank)}`, null,
        detail.in_dunning ? "Renewal charge failing: routed to the dunning workflow" : `of ${num(detail.eligible_accounts)} accounts scored that Monday`),
      tile("Experiment arm", hist.experiment ? cap(hist.experiment.arm) : "Not enrolled", null,
        hist.experiment ? `Assigned ${fmtLongDate(hist.experiment.assigned_week)} · sticky for life` : "Never in an eligible weekly cohort"),
      tile("Account value", money(pr.mrr), "/ month", `${num(pr.seats)} seats · tenure ${num(pr.tenure_days)} days`));

    const goWeek = (i) => { location.hash = `#/account/${id}?w=${hist.history[i].week}`; };
    const riskCard = chartCard({
      title: "Risk over time",
      subtitle: "Calibrated 30-day churn probability on each scoring Monday. Select a point to see that week's reasons.",
      draw: (el) => lineChart(el, {
        series: [{ label: "risk", tipLabel: "30-day risk", color: "var(--series-1)", values: hist.history.map((x) => ({ x: x.week, y: x.churn_probability })) }],
        yFormat: (v) => pct(v, 1), tickFormat: (v) => pct(v), endLabel: 0, height: 240,
        ariaLabel: `Risk history for account ${id}`,
        extraRows: (i) => {
          const x = hist.history[i];
          const rows = [{ value: num(x.login_days_30), label: "login days (30d)" }, { value: num(x.open_tickets), label: "open tickets" }];
          if (x.in_dunning) rows.push({ value: "In dunning", label: "renewal charge failing" });
          if (x.outcome) rows.push({ value: cap(x.outcome), label: "within 30 days" });
          return rows;
        },
        onClick: goWeek,
      }),
      tableColumns: [
        { key: "week", label: "Monday", fmt: (v) => fmtLongDate(v) },
        { key: "churn_probability", label: "30-day risk", num: true, fmt: (v) => pct(v, 1) },
        { key: "login_days_30", label: "Login days (30d)", num: true },
        { key: "open_tickets", label: "Open tickets", num: true },
        { key: "in_dunning", label: "In dunning", fmt: (v) => (v ? "yes" : "no") },
        { key: "outcome", label: "Outcome (30d)", fmt: (v) => cap(v) },
      ],
      tableRows: hist.history.slice().reverse(),
    });
    const activityCard = chartCard({
      title: "Product activity",
      subtitle: "Days with at least one login in the 30 days before each Monday.",
      draw: (el) => lineChart(el, {
        series: [{ label: "login days", tipLabel: "login days (30d)", color: "var(--series-1)", values: hist.history.map((x) => ({ x: x.week, y: x.login_days_30 })) }],
        yMax: 30, height: 200, endLabel: 0, ariaLabel: `Login days for account ${id}`,
      }),
      tableColumns: [{ key: "week", label: "Monday", fmt: (v) => fmtLongDate(v) }, { key: "login_days_30", label: "Login days (30d)", num: true }],
      tableRows: hist.history.slice().reverse(),
    });
    return h("div", { class: "stack" }, head, tiles, h("div", { class: "grid grid-2" }, riskCard, activityCard));
  }

  // ------------------------------------------------------------------ view: models
  async function viewModels() {
    const d = await api("/api/models");
    const k = d.k;
    const ops = Object.fromEntries((d.ops || []).map((o) => [o.model, o]));
    const nTest = d.weekly.length / d.models.length;
    const ox = ops.xgboost, orule = ops.usage_drop_rule;
    setTitle("Model performance", `Ranking backtest on synthetic data · ${nTest} test Mondays, ${fmtLongDate(d.test_weeks[0])} to ${fmtLongDate(d.test_weeks[1])}${ox && ox.forward_weeks ? ` · ${ox.forward_weeks} later forward-check Mondays` : ""} · ${k} call slots per week`);

    if (!ox || !orule) {
      return h("div", { class: "stack" }, card("Re-run training", "This bundle predates the operational comparison. Run `churnlab train` and `churnlab evaluate`."));
    }
    const sel = d.selected && ops[d.selected] ? d.selected : "xgboost";
    const h2h = (d.selected_vs_runner_up || {}).all;
    const ci = (lo, hi) => (isNum(lo) ? `95% CI ${signed(lo, 1)} to ${signed(hi, 1)}` : "");

    const tiles = h("div", { class: "grid grid-hero" },
      hero(`Future voluntary churners per ${k} call slots`, num(ox.voluntary_per_k, 1), `vs ${num(orule.voluntary_per_k, 1)}`,
        `XGBoost list vs ${num(orule.voluntary_per_k, 1)} for the tuned usage-drop rule, in a synthetic ranking backtest. Accounts in dunning go to billing for every list. These are churners on the list, not customers reached or saved: the experiment tests that.`),
      tile("Extra voluntary churners per week", signed(ox.vs_rule, 1), "vs rule",
        `${ci(ox.vs_rule_lo, ox.vs_rule_hi)}, contiguous-week block bootstrap · better in ${ox.vs_rule_weeks_better ?? "–"} of ${nTest} weeks`),
      tile(`Forward check: ${ox.forward_weeks || "later"} later Mondays`, `${num(ox.forward_per_k, 1)} vs ${num(orule.forward_per_k, 1)}`, null,
        `Frozen models scored on the experiment-period weeks, never used for fitting · ${ci(ox.forward_vs_rule_lo, ox.forward_vs_rule_hi)}`),
      tile("Selected on validation", ops[sel].label, null,
        h2h && d.runner_up && ops[d.runner_up]
          ? `vs ${ops[d.runner_up].label}: ${signed(h2h.mean_diff, 1)} per week over ${h2h.n_weeks} test + forward weeks (${ci(h2h.ci_low_conservative, h2h.ci_high_conservative)})`
          : null));

    // every candidate, same eligibility: paired difference against the rule, with a period switch
    const roleColor = (m) => (m === sel ? "var(--series-1)" : m === "usage_drop_rule" ? "var(--series-4)" : "var(--muted-mark)");
    const cands = ["xgboost", "random_forest", "mlp_torch", "decision_tree", "logistic_regression"].filter((m) => ops[m]);
    let period = "test";
    const diffBody = h("div");
    const periods = { test: `Test (${nTest} summer Mondays)`, forward: `Forward (${ox.forward_weeks || ""} later Mondays)` };
    const pBtns = Object.keys(periods).map((p) => {
      const b = h("button", { type: "button", "aria-pressed": String(p === period), text: periods[p] });
      b.addEventListener("click", () => { period = p; pBtns.forEach((x) => x.setAttribute("aria-pressed", String(x === b))); drawDiff(); });
      return b;
    });
    const drawDiff = () => {
      const key = period === "test" ? "vs_rule" : "forward_vs_rule";
      const rows = cands.slice().sort((a, b) => ops[b][key] - ops[a][key]).map((m) => ({
        label: ops[m].label, est: ops[m][key], lo: ops[m][`${key}_lo`], hi: ops[m][`${key}_hi`], color: roleColor(m),
        tip: [{ value: num(ops[m][period === "test" ? "voluntary_per_k" : "forward_per_k"], 1), label: `voluntary churners per ${k}` },
          { value: `${ops[m][period === "test" ? "vs_rule_weeks_better" : "forward_weeks_better"] ?? "–"}`, label: "weeks better than the rule" }],
      }));
      diffBody.replaceChildren();
      dotWhisker(diffBody, { rows, format: (v) => signed(v, 1), tickFormat: (v) => signed(v, 0), refs: [{ x: 0, zero: true }], ariaLabel: `Extra voluntary churners per week vs the rule, ${period}` });
    };
    const diffCard = h("section", { class: "card" },
      h("div", { class: "card-head" },
        h("div", {}, h("h2", { text: "Extra voluntary churners per week vs the rule" }),
          h("p", { text: `Every model on the same list: top ${k} of non-dunning accounts, hit = voluntary churner. Paired by week; the 95% interval is the widest of the iid and 2-, 4- and 6-week block bootstraps, because adjacent Mondays share accounts and outcome windows.` }))),
      h("div", { class: "seg", role: "group", "aria-label": "Period", style: { marginBottom: "6px" } }, pBtns),
      diffBody);
    requestAnimationFrame(drawDiff);

    // weekly voluntary hits across test + forward weeks
    const ow = d.ops_weekly || [];
    const shown = ["xgboost", "random_forest", "logistic_regression", "usage_drop_rule"].filter((m) => ops[m]);
    const weeksList = [...new Set(ow.map((w) => w.week))].sort();
    const val = (m, w) => { const r = ow.find((x) => x.model === m && x.week === w); return r ? r.hits_at_k : null; };
    const weeklyCard = chartCard({
      title: `Voluntary churners in each week's callable top ${k}`,
      subtitle: `Summer test weeks, then the later experiment-period weeks scored by the frozen models. Seasonality moves every list together; the gap between lists is what the comparison measures.`,
      draw: (el) => lineChart(el, {
        series: shown.map((m) => ({ label: ops[m].label, color: MODEL_COLORS[m], values: weeksList.map((w) => ({ x: w, y: val(m, w) })) })),
        yFormat: (v) => num(v, 0), height: 280, ariaLabel: "Weekly voluntary churners on each list",
      }),
      tableColumns: [{ key: "week", label: "Monday", fmt: (v) => fmtLongDate(v) }, ...shown.map((m) => ({ key: m, label: ops[m].label, num: true }))],
      tableRows: weeksList.map((w) => Object.assign({ week: w }, ...shown.map((m) => ({ [m]: val(m, w) })))),
    });

    const order = ["xgboost", "random_forest", "mlp_torch", "decision_tree", "logistic_regression", "usage_drop_rule"].filter((m) => ops[m]);
    const inv = d.raw_list_involuntary;
    const modelTable = card("All candidates, same eligibility",
      `Selection uses the validation column only; test and forward are reported once. Raw hits count any churn including accounts in dunning and are for reference${inv ? `: ${num(inv.involuntary)} of XGBoost's ${num(inv.raw_hits)} raw test hits were involuntary (failing renewal charges a call cannot fix)` : ""}.`,
      dataTable([
        { key: "label", label: "Model", render: (o) => h("span", {}, o.model === sel ? h("strong", { text: o.label }) : o.label,
          o.model === sel ? h("span", {}, " ", h("span", { class: "chip lead", text: "selected" })) : null,
          o.model === "xgboost" ? h("span", {}, " ", h("span", { class: "chip", text: "production" })) : null) },
        { key: "v", label: `Validation per ${k}`, num: true, sort: true, sortDir: -1, sortValue: (o) => o.val_per_k, render: (o) => num(o.val_per_k, 1) },
        { key: "t", label: `Test per ${k}`, num: true, sort: true, sortDir: -1, sortValue: (o) => o.voluntary_per_k, render: (o) => num(o.voluntary_per_k, 1) },
        { key: "f", label: `Forward per ${k}`, num: true, sort: true, sortDir: -1, sortValue: (o) => o.forward_per_k, render: (o) => num(o.forward_per_k, 1) },
        { key: "pr", label: "PR-AUC (voluntary)", num: true, sort: true, sortDir: -1, sortValue: (o) => o.pr_auc, render: (o) => num(o.pr_auc, 3) },
        { key: "raw", label: `Raw hits per ${k}`, num: true, sort: true, sortDir: -1, sortValue: (o) => o.raw_hits_per_k, render: (o) => num(o.raw_hits_per_k, 1) },
      ], order.map((m) => ops[m])));

    const roles = d.date_roles || [];
    const rolesCard = !roles.length ? null : card("What each date block is used for", "One job per block, so no claim mixes a fitting period with a test.",
      table([
        { key: "block", label: "Block", fmt: (v) => cap(v === "val" ? "validation" : v) },
        { key: "first", label: "From", fmt: (v) => fmtLongDate(v) },
        { key: "last", label: "To", fmt: (v) => fmtLongDate(v) },
        { key: "Mondays", label: "Mondays", num: true },
        { key: "used for", label: "Used for" },
      ], roles));

    const pit = d.point_in_time || [];
    const gaps = d.split_gaps || [];
    const leak = d.leaky_demo || [];
    const honest = leak.find((x) => x.feature_set === "honest features");
    const leaky = leak.find((x) => x.feature_set !== "honest features");
    const leakCard = card("Leakage audit", "Checked, not assumed. The evaluation report has the full tables.",
      h("div", { class: "grid grid-3" },
        h("div", { class: "stack", style: { gap: "8px" } },
          h("strong", { text: "Point-in-time recomputation" }),
          h("p", { class: "prose", text: "Future events deleted, features rebuilt; they must match production exactly." }),
          h("div", { class: "chips" }, pit.map((x) => status(x.passed ? "good" : "critical", `${Charts.fmtShortDate(String(x.scoring_date).slice(0, 10))}: ${x.passed ? "match" : "MISMATCH"}`)))),
        h("div", { class: "stack", style: { gap: "8px" } },
          h("strong", { text: "Gaps between splits" }),
          h("p", { class: "prose", text: `Each block starts after the previous block's ${30}-day label windows close.` }),
          h("div", { class: "chips" }, gaps.map((g) => status(g.passed ? "good" : "critical", `${g.earlier_block} → ${g.later_block}: ${g.gap_days} days`)))),
        h("div", { class: "stack", style: { gap: "8px" } },
          h("strong", { text: "What a leak would look like" }),
          h("p", { class: "prose" },
            `Adding three realistic leaky columns lifts raw precision@${k} from `,
            h("strong", { text: honest ? num(honest.test_precision_at_k, 2) : "–" }), " to ",
            h("strong", { text: leaky ? num(leaky.test_precision_at_k, 2) : "–" }), " and ROC-AUC from ",
            h("strong", { text: honest ? num(honest.test_roc_auc, 2) : "–" }), " to ",
            h("strong", { text: leaky ? num(leaky.test_roc_auc, 2) : "–" }),
            ". Too good to be true is the signature."))));

    return h("div", { class: "stack" }, tiles, h("div", { class: "grid grid-2" }, diffCard, weeklyCard), modelTable, rolesCard, leakCard);
  }

  // ------------------------------------------------------------------ view: experiment
  async function viewExperiment() {
    const d = await api("/api/experiment");
    const ds = d.design, itt = d.itt, econ = d.economics, adj = d.adjusted, cace = d.cace;
    setTitle("Retention experiment", `Account-level randomized test of proactive outreach · ${ds.planned_enrollment_weeks} weeks · single pre-registered readout`);
    const verdict = d.decision.verdict || "";
    const kind = verdict.startsWith("SCALE") ? "good" : verdict.startsWith("STOP") ? "critical" : "warning";
    const word = verdict.split(":")[0];

    const notice = h("div", { class: "callout" },
      status("neutral", "Simulation"),
      h("div", {}, "No real customers were contacted. Outcomes are drawn from a labeled simulation with a known true effect (",
        h("strong", { text: pp(d.true_effect_simulated) }), "), to show how the experiment is analysed and decided."));

    const ac = d.assignment_check;
    const tiles = h("div", { class: "grid grid-hero" },
      hero("Net value per assigned account", money(econ.net_value_per_contact, 2), null,
        `95% CI ${money(econ.net_value_ci[0], 2)} to ${money(econ.net_value_ci[1], 2)}. $${num(econ.cost_per_contact)} is charged per outreach attempt, reached or not. Scale if the lower bound is above $0, stop if the upper bound is below $0, otherwise iterate.`,
        h("div", {}, status(kind, word, true))),
      tile("Churn reduction (intent-to-treat)", pp(itt.reduction), null,
        `95% CI ${pp(itt.ci_low)} to ${pp(itt.ci_high)} · p = ${num(itt.p_value, 3)} · break-even ${pp(econ.break_even_reduction)}`),
      tile("Cost per cancellation prevented", money(econ.cost_per_save), null,
        `vs ${money(econ.value_per_save)} value per save · CI ${money(econ.cost_per_save_ci[0])} to ${econ.cost_per_save_ci[1] === null ? "unbounded" : money(econ.cost_per_save_ci[1])}`),
      tile("Accounts randomized", `${num(itt.n_t)} / ${num(itt.n_c)}`, null,
        ac ? h("span", {}, "treatment / control · ", ac.all_checks_pass
          ? `counts match the design in ${ac.weeks_matching} of ${ac.weeks} weeks; one assignment and one outcome per account`
          : status("critical", "assignment check failed"))
          : h("span", {}, "treatment / control · ", d.srm.srm_detected ? status("critical", `SRM p = ${num(d.srm.p_value, 3)}`) : `no sample-ratio mismatch (p = ${num(d.srm.p_value, 2)})`)));

    const est = [
      { label: "Intent-to-treat (Newcombe)", est: itt.reduction, lo: itt.ci_low, hi: itt.ci_high, tip: [{ value: `${pct(itt.churn_control, 1)} → ${pct(itt.churn_treatment, 1)}`, label: "control → treatment churn" }] },
      { label: "Covariate-adjusted (Lin, HC2)", est: adj.reduction, lo: adj.ci_low, hi: adj.ci_high, tip: [{ value: pct(adj.variance_reduction, 1), label: "variance reduction" }] },
      { label: "Per reached account (CACE)", est: cace.cace_reduction, lo: cace.cace_ci_low, hi: cace.cace_ci_high, color: "var(--muted-mark)", tip: [{ value: pct(cace.reach_rate), label: "of treated accounts reached" }] },
    ];
    const effectCard = chartCard({
      title: "Effect on 30-day churn vs break-even",
      subtitle: "Reduction in churn rate, percentage points. The decision uses the intent-to-treat estimate; the per-reached-account effect is secondary.",
      draw: (el) => dotWhisker(el, {
        rows: est, format: (v) => pp(v), tickFormat: (v) => `${(v * 100).toFixed(0)} pp`,
        refs: [{ x: 0, zero: true }, { x: econ.break_even_reduction, label: `break-even ${pp(econ.break_even_reduction)}` }, { x: d.true_effect_simulated, label: `true simulated effect ${pp(d.true_effect_simulated)}` }],
        ariaLabel: "Effect estimates with 95% confidence intervals",
      }),
      tableColumns: [{ key: "label", label: "Estimator" }, { key: "est", label: "Reduction", num: true, fmt: (v) => pp(v, 2) }, { key: "lo", label: "CI low", num: true, fmt: (v) => pp(v, 2) }, { key: "hi", label: "CI high", num: true, fmt: (v) => pp(v, 2) }],
      tableRows: est,
    });

    // heterogeneity with a breakdown switch
    const segNames = { risk_tier: "Risk tier", plan: "Plan", payment_issue: "Payment issue", has_open_ticket: "Open ticket" };
    let seg = "risk_tier";
    const hteBody = h("div");
    const segBtns = Object.keys(segNames).filter((k) => d.hte[k]).map((k) => {
      const b = h("button", { type: "button", "aria-pressed": String(k === seg), text: segNames[k] });
      b.addEventListener("click", () => { seg = k; segBtns.forEach((x) => x.setAttribute("aria-pressed", String(x === b))); drawHte(); });
      return b;
    });
    const drawHte = () => {
      const rows = (d.hte[seg] || []).slice().sort((a, b) => a.churn_control - b.churn_control).map((x) => ({ label: cap(String(x.segment)), est: x.reduction, lo: x.ci_low, hi: x.ci_high, tip: [{ value: num(x.n), label: "accounts" }, { value: `${pct(x.churn_control, 1)} → ${pct(x.churn_treatment, 1)}`, label: "control → treatment" }] }));
      hteBody.replaceChildren();
      dotWhisker(hteBody, { rows, format: (v) => pp(v), tickFormat: (v) => `${(v * 100).toFixed(0)} pp`, refs: [{ x: 0, zero: true }, { x: econ.break_even_reduction, label: "break-even" }], ariaLabel: "Effect by segment" });
    };
    const hteCard = h("section", { class: "card" },
      h("div", { class: "card-head" },
        h("div", {}, h("h2", { text: "Where it might work (exploratory)" }), h("p", { text: "Effect by pre-treatment segment, ordered by control-group churn. Hypotheses for the next test, not conclusions: with several segments, one 'significant' difference is expected by chance." }))),
      h("div", { class: "seg", role: "group", "aria-label": "Breakdown", style: { marginBottom: "6px" } }, segBtns),
      hteBody);
    requestAnimationFrame(drawHte);

    const neededPace = ds.n_treatment / ds.planned_enrollment_weeks;
    const enrollCard = chartCard({
      title: "Enrollment per week (treatment arm)",
      subtitle: `${num(itt.n_t)} treated over ${d.enrollment.length} weeks against ${num(ds.n_treatment)} needed for 80% power. The never-re-enrolled pool thinned after launch.`,
      draw: (el) => columns(el, {
        values: d.enrollment.map((e) => ({ x: e.week, y: e.treatment, tip: [{ value: num(e.control), label: "control" }] })),
        label: "treated accounts", color: "var(--series-1)", format: (v) => num(v),
        refs: [{ y: ds.expected_treated_per_week, label: `dry-run forecast ${num(ds.expected_treated_per_week)}/wk` }, { y: neededPace, label: `pace needed ${num(neededPace)}/wk` }],
        ariaLabel: "Treated accounts enrolled per week",
      }),
      tableColumns: [{ key: "week", label: "Monday", fmt: (v) => fmtLongDate(v) }, { key: "treatment", label: "Treatment", num: true }, { key: "control", label: "Control", num: true }],
      tableRows: d.enrollment,
    });

    const designCard = card("Pre-registered design", "Fixed before any outcome was generated.",
      h("dl", { class: "kv" },
        h("dt", { text: "Unit" }), h("dd", { text: "Account, sticky salted-hash assignment, 1:1 within each weekly cohort" }),
        h("dt", { text: "Eligibility" }), h("dd", { text: `Calibrated risk ≥ ${pct(d.risk_threshold)}, never assigned, not in dunning` }),
        h("dt", { text: "Baseline churn" }), h("dd", { text: `${pct(ds.baseline_churn, 1)} (from the pre-launch dry run)` }),
        h("dt", { text: "Minimum worthwhile effect" }), h("dd", { text: `${pp(ds.mde_reduction, 0)} (break-even ${pp(ds.break_even_reduction)} at $15 per assigned account, $600 per save)` }),
        h("dt", { text: "Sample size" }), h("dd", { text: `${num(ds.n_treatment)} per arm · α ${ds.alpha}, ${pct(ds.power)} power against zero (not against break-even)` }),
        h("dt", { text: "Primary analysis" }), h("dd", { text: "Intent-to-treat difference in 30-day churn, Newcombe 95% CI, single readout" }),
        h("dt", { text: "Guardrails" }), h("dd", {},
          ac ? status(ac.all_checks_pass ? "good" : "critical", ac.all_checks_pass ? "Assignment reconciled" : "Assignment check failed") : null, " ",
          status("warning", "Complaint rate: not measured"),
          h("span", { class: "small" }, " (the synthetic world has no complaint outcome)"))));

    const mc = d.monte_carlo, pk = d.peeking;
    const trustCard = chartCard({
      title: "Why not peek every week?",
      subtitle: `Under a true null effect, stopping at the first weekly p < 0.05 (${pk.n_looks} looks) declares a false win far more often than the single planned readout.`,
      draw: (el) => hbar(el, {
        rows: [
          { label: "Single planned readout", value: pk.false_positive_rate_final_look_only },
          { label: "Stop at first weekly p < 0.05", value: pk.false_positive_rate_any_weekly_look },
        ],
        format: (v) => pct(v, 1), max: Math.max(0.25, pk.false_positive_rate_any_weekly_look * 1.1), valueLabel: "false-positive rate", ariaLabel: "False positive rates",
      }),
      tableColumns: [{ key: "k", label: "Check" }, { key: "v", label: "Result", num: true }],
      tableRows: [
        { k: "False wins, single readout", v: pct(pk.false_positive_rate_final_look_only, 1) },
        { k: "False wins, weekly peeking", v: pct(pk.false_positive_rate_any_weekly_look, 1) },
        { k: "Monte Carlo bias (ITT)", v: pp(mc.unadj.bias, 2) },
        { k: "Monte Carlo 95% CI coverage", v: pct(mc.unadj.ci_coverage, 1) },
        { k: "Significant vs zero at the true effect", v: pct(mc.unadj.power, 0) },
        ...(mc.decision_rule ? [{ k: "Rule says SCALE at the true effect", v: pct(mc.decision_rule.p_scale, 0) }] : []),
      ],
      extra: h("p", { class: "prose small", style: { marginTop: "10px" } },
        `Peeking rates from ${pk.n_sims} null runs` +
        (pk.mc_se_at_alpha != null ? ` (simulation error about ±${(100 * 1.96 * pk.mc_se_at_alpha).toFixed(1)} pp around a nominal 5%)` : "") +
        `. Estimator check over ${mc.n_sims} redraws at the true effect: bias ${pp(mc.unadj.bias, 2)}, CI coverage ${pct(mc.unadj.ci_coverage, 1)}, significant vs zero ${pct(mc.unadj.power, 0)}${mc.decision_rule ? `, but SCALE only ${pct(mc.decision_rule.p_scale, 0)}` : ""}.`),
    });

    const dp = d.decision_power || [];
    const planned = d.decision_power_planned_n;
    const powerCard = !dp.length ? null : chartCard({
      title: "Can this trial say SCALE? Power for the decision rule",
      subtitle: `Share of 20,000 simulated trials per row at the achieved ${num(itt.n_t)} / ${num(itt.n_c)} accounts, by true effect. SCALE needs the lower 95% bound above the ${pp(econ.break_even_reduction)} break-even, not above zero.${planned ? ` At the planned ${num(ds.n_treatment)} per arm and a true ${pp(ds.mde_reduction, 0)}, P(scale) is ${pct(planned.p_scale, 0)}.` : ""}`,
      draw: (el) => stackedHbar(el, {
        keys: [{ label: "Stop", color: "var(--series-2)" }, { label: "Iterate", color: "var(--muted-mark)" }, { label: "Scale", color: "var(--series-1)" }],
        rows: dp.map((r) => ({ label: `true ${r.true_reduction_pp.toFixed(r.true_reduction_pp % 1 ? 1 : 0)} pp`, parts: [r.p_stop, r.p_iterate, r.p_scale], strong: Math.abs(r.true_reduction_pp - 100 * ds.mde_reduction) < 1e-6 })),
        ariaLabel: "Probability of stop, iterate and scale by true effect",
      }),
      tableColumns: [
        { key: "true_reduction_pp", label: "True reduction", fmt: (v) => `${v} pp` },
        { key: "p_scale", label: "Scale", num: true, fmt: (v) => pct(v, 1) },
        { key: "p_iterate", label: "Iterate", num: true, fmt: (v) => pct(v, 1) },
        { key: "p_stop", label: "Stop", num: true, fmt: (v) => pct(v, 1) },
        { key: "p_significant_vs_zero", label: "CI excludes 0", num: true, fmt: (v) => pct(v, 1) },
        { key: "n_per_arm_for_80pct_scale", label: "n per arm for 80% scale", num: true, fmt: (v) => (isNum(v) ? num(v) : "never") },
        { key: "enrollment_weeks_needed", label: "Weeks at observed pace", num: true, fmt: (v) => (isNum(v) ? num(v) : "never") },
      ],
      tableRows: dp,
      extra: h("p", { class: "prose small", style: { marginTop: "10px" } },
        `Proving profit needs the effect to clear break-even by a margin the sample can resolve. At ~${num(d.observed_treated_per_week)} treated per week, a 3 pp effect would need years of enrollment; this design can confirm only effects of about 5 pp or more, or stop a program that does nothing. The Table view has the sample sizes.`),
    });

    const nt = d.calibration_near_threshold || [];
    const cal = d.calibration || {};
    const calCard = !nt.length ? null : card("Frozen model on later weeks: is the risk calibrated where it is used?",
      `Calibrator fitted on the summer test weeks; checked on the experiment-period weeks it never saw. Call list: ${num(cal.topk_actual_per_week, 1)} actual vs ${num(cal.topk_expected_per_week, 1)} expected churners per week (ratio ${num(cal.topk_actual_over_expected, 2)}).`,
      table([
        { key: "group", label: "Accounts" },
        { key: "account_weeks", label: "Account-weeks", num: true, fmt: (v) => num(v) },
        { key: "predicted", label: "Predicted", num: true, fmt: (v) => pct(v, 1) },
        { key: "actual", label: "Actual", num: true, fmt: (v) => pct(v, 1) },
        { key: "actual / predicted", label: "Actual / predicted", num: true, fmt: (v) => num(v, 2) },
      ], nt));

    return h("div", { class: "stack" }, notice, tiles, h("div", { class: "grid grid-2" }, effectCard, hteCard), powerCard, h("div", { class: "grid grid-2" }, enrollCard, designCard), trustCard, calCard);
  }

  // ------------------------------------------------------------------ view: monitoring
  async function viewMonitoring() {
    const d = await api("/api/monitoring");
    const w = d.weeks, t = d.thresholds, k = d.k || 100;
    const last = w[w.length - 1];
    const stable = w.filter((x) => x.status === "stable").length;
    setTitle("Monitoring", `${w.length} weeks after training · drift (PSI) against the training period and realized precision once labels close`);
    const kindOf = (s) => (s === "stable" ? "good" : s === "watch" ? "warning" : "critical");
    const maxScorePsi = Math.max(...w.map((x) => x.score_psi));
    const realized = w.filter((x) => isNum(x.realized_precision_at_k));
    const meanPrec = realized.reduce((a, x) => a + x.realized_precision_at_k, 0) / (realized.length || 1);

    function watchNote(rows) {
      const flagged = rows.filter((x) => x.status !== "stable");
      if (!flagged.length) return "No week crossed a drift threshold";
      const months = [...new Set(flagged.map((x) => Charts.fmtMonthYear(x.week)))];
      const drivers = [...new Set(flagged.map((x) => x.most_drifted_feature))];
      const prec = flagged.map((x) => x.realized_precision_at_k).filter(isNum);
      const precText = prec.length ? ` · precision@100 ${pct(Math.min(...prec))}–${pct(Math.max(...prec))} in those weeks` : "";
      return `${months.join(", ")} · driven by ${drivers.join(", ")}${precText}`;
    }
    const tiles = h("div", { class: "grid grid-hero" },
      hero("Weeks with stable inputs and scores", `${stable}`, `of ${w.length}`,
        `PSI below ${t.watch} on the score and every alerted input. Tenure drifts by construction as the customer base ages, so it is shown but not alerted on.`,
        h("div", {}, status(kindOf(last.status), `Latest (${fmtLongDate(last.week)}): ${last.status}`))),
      tile("Largest score drift", num(maxScorePsi, 3), "PSI", `Watch at ${t.watch}, act at ${t.act}`),
      tile("Realized precision@100", pct(meanPrec, 1), null, `Mean over ${realized.length} weeks with closed labels`),
      tile("Weeks on watch", `${w.length - stable}`, null, watchNote(w)));

    const psiCard = (key, title, subtitle, extra) => chartCard({
      title, subtitle,
      draw: (el) => lineChart(el, {
        series: [{ label: key, tipLabel: "PSI", color: "var(--series-1)", values: w.map((x) => ({ x: x.week, y: x[key] })) }],
        refs: [{ y: t.watch, label: `watch ${t.watch}` }, { y: t.act, label: `act ${t.act}` }],
        yFormat: (v) => num(v, 3), tickFormat: (v) => num(v, 2), yMax: 0.3, height: 230, ariaLabel: title,
        extraRows: extra,
      }),
      tableColumns: [{ key: "week", label: "Monday", fmt: (v) => fmtLongDate(v) }, { key, label: "PSI", num: true, fmt: (v) => num(v, 3) }].concat(key === "max_feature_psi" ? [{ key: "most_drifted_feature", label: "Feature" }] : []),
      tableRows: w.slice().reverse(),
    });
    const precCard = chartCard({
      title: "Realized precision@100 vs base rate",
      subtitle: "Share of each week's top 100 that churned, once the 30-day window closed, next to the share of all accounts that churned.",
      draw: (el) => lineChart(el, {
        series: [
          { label: "Precision@100 (top of list)", color: "var(--series-1)", values: w.map((x) => ({ x: x.week, y: x.realized_precision_at_k })) },
          { label: "Base rate (all accounts)", color: "var(--series-2)", values: w.map((x) => ({ x: x.week, y: x.base_rate })) },
        ],
        yFormat: (v) => pct(v, 1), tickFormat: (v) => pct(v), height: 230, ariaLabel: "Realized precision and base rate",
      }),
      tableColumns: [{ key: "week", label: "Monday", fmt: (v) => fmtLongDate(v) }, { key: "realized_precision_at_k", label: "Precision@100", num: true, fmt: (v) => pct(v, 1) }, { key: "base_rate", label: "Base rate", num: true, fmt: (v) => pct(v, 2) }],
      tableRows: w.slice().reverse(),
    });
    const calWeeks = w.filter((x) => isNum(x.call_list_expected));
    const calCard = !calWeeks.length ? null : chartCard({
      title: "Calibration on the call list",
      subtitle: `Actual vs expected churners among each week's ${k} calls, once labels close. Judged on 4-week sums (one week holds ~20 churners, so weekly noise is about ±20%); outside 0.8–1.25 means recalibrate.`,
      draw: (el) => lineChart(el, {
        series: [
          { label: "Actual churners", color: "var(--series-1)", values: calWeeks.map((x) => ({ x: x.week, y: x.call_list_actual })) },
          { label: "Expected (sum of probabilities)", color: "var(--series-2)", values: calWeeks.map((x) => ({ x: x.week, y: x.call_list_expected })) },
        ],
        yFormat: (v) => num(v, 1), tickFormat: (v) => num(v, 0), height: 230, ariaLabel: "Actual vs expected churners on the call list",
        extraRows: (i) => isNum(calWeeks[i].call_list_ratio_4w) ? [{ value: num(calWeeks[i].call_list_ratio_4w, 2), label: "actual / expected, 4 weeks" }] : [],
      }),
      tableColumns: [
        { key: "week", label: "Monday", fmt: (v) => fmtLongDate(v) },
        { key: "call_list_actual", label: "Actual", num: true },
        { key: "call_list_expected", label: "Expected", num: true, fmt: (v) => num(v, 1) },
        { key: "call_list_ratio_4w", label: "Actual / expected (4 wk)", num: true, fmt: (v) => num(v, 2) },
        { key: "calibration_status", label: "Calibration" },
      ],
      tableRows: calWeeks.slice().reverse(),
    });
    const statusTable = card("Weekly status", null, dataTable([
      { key: "week", label: "Monday", sort: true, sortDir: -1, render: (x) => fmtLongDate(x.week) },
      { key: "status", label: "Status", render: (x) => status(kindOf(x.status), cap(x.status)) },
      { key: "score_psi", label: "Score PSI", num: true, sort: true, sortDir: -1, render: (x) => num(x.score_psi, 3) },
      { key: "max_feature_psi", label: "Max input PSI", num: true, sort: true, sortDir: -1, render: (x) => num(x.max_feature_psi, 3) },
      { key: "most_drifted_feature", label: "Most drifted input" },
      { key: "tenure_psi", label: "Tenure PSI (not alerted)", num: true, render: (x) => num(x.tenure_psi, 3) },
      { key: "realized_precision_at_k", label: "Precision@100", num: true, sort: true, sortDir: -1, render: (x) => pct(x.realized_precision_at_k, 0) },
      { key: "call_list_ratio_4w", label: "Calibration (4 wk)", num: true, sort: true, render: (x) => isNum(x.call_list_ratio_4w)
        ? h("span", {}, status(x.calibration_status === "ok" ? "good" : "warning", num(x.call_list_ratio_4w, 2)))
        : "–" },
    ], w, { initialSort: { key: "week", dir: -1 } }));

    return h("div", { class: "stack" }, tiles,
      h("div", { class: "grid grid-2" },
        psiCard("score_psi", "Score drift", "Population stability of the model's scores vs training."),
        psiCard("max_feature_psi", "Largest input drift", "The most-shifted alerted input each week (hover for which one).", (i) => [{ value: w[i].most_drifted_feature, label: "most drifted" }])),
      calCard ? h("div", { class: "grid grid-2" }, precCard, calCard) : precCard, statusTable);
  }

  // ------------------------------------------------------------------ router
  const routes = { week: viewWeek, account: viewAccount, models: viewModels, experiment: viewExperiment, monitoring: viewMonitoring };
  function parseHash() {
    const raw = location.hash.replace(/^#\/?/, "");
    const [path, q] = raw.split("?");
    const parts = (path || "").split("/").filter(Boolean);
    const name = routes[parts[0]] ? parts[0] : "week";
    return { name, arg: parts[1], params: new URLSearchParams(q || "") };
  }
  let lastName = null;
  let token = 0;
  // The first view waits (alongside its data) for the three fonts, so it is laid out once with them rather
  // than again when each one arrives: on a slow phone that second layout costs more than a second. The
  // wait ends at the latest 3 s after the page started loading, so a missing font never holds the page.
  let fontsReady = document.fonts && document.fonts.load
    ? Promise.race([
      Promise.all(["600 16px Inter", "800 40px Roboto", '600 12px "JetBrains Mono"'].map((f) => document.fonts.load(f))),
      new Promise((r) => setTimeout(r, Math.max(0, 3000 - performance.now()))),
    ]).catch(() => {})
    : null;
  async function route() {
    const r = parseHash();
    const mine = ++token;
    document.querySelectorAll(".nav a").forEach((a) => {
      if (a.dataset.route === r.name) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    view.classList.add("loading"); // keep the previous frame while data loads
    Charts.hideTip();
    try {
      const node = await routes[r.name](r);
      if (fontsReady) { await fontsReady; fontsReady = null; }
      if (mine !== token) return;
      view.replaceChildren(node);
      animateView(view);
      view.classList.remove("enter");
      void view.offsetWidth;  // restart the fade-in for each new page
      view.classList.add("enter");
    } catch (e) {
      if (mine !== token) return;
      view.replaceChildren(errorView(e));
    } finally {
      if (mine === token) view.classList.remove("loading");
    }
    if (lastName !== r.name) window.scrollTo({ top: 0 });
    lastName = r.name;
  }
  window.addEventListener("hashchange", route);

  // global account search + theme toggle
  document.getElementById("account-search").addEventListener("submit", (e) => {
    e.preventDefault();
    const v = document.getElementById("account-input").value.trim();
    if (/^\d+$/.test(v)) location.hash = `#/account/${v}`;
  });
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* private mode */ }
  });

  // ------------------------------------------------------------------ sidebar: collapse to icons, drag to resize
  // The head script in index.html applies the saved state before first paint; this keeps it in step.
  const SIDE_MIN = 248, SIDE_MAX = 400, SIDE_DEFAULT = 256, RAIL = 72;
  const SNAP = 150;  // dragged narrower than this, the sidebar collapses to the icon rail
  const html = document.documentElement;
  const sideToggle = document.getElementById("side-toggle");
  const resizer = document.getElementById("side-resizer");
  const wide = matchMedia("(min-width: 861px)");
  const shell = document.querySelector(".shell");
  const ambient = document.querySelector(".ambient");
  const clampSide = (w) => Math.round(Math.min(SIDE_MAX, Math.max(SIDE_MIN, w)));
  const isCollapsed = () => html.dataset.side === "collapsed";
  let sideW = clampSide(parseFloat(html.style.getPropertyValue("--side-w-user")) || SIDE_DEFAULT);
  function setSide(w, collapsed) {
    sideW = clampSide(w);  // the expanded width, kept while collapsed so expanding returns to it
    html.style.setProperty("--side-w-user", `${sideW}px`);
    if (collapsed) html.dataset.side = "collapsed";
    else delete html.dataset.side;
    const label = collapsed ? "Expand sidebar" : "Collapse sidebar";
    sideToggle.setAttribute("aria-expanded", String(!collapsed));
    sideToggle.setAttribute("aria-label", label);
    sideToggle.dataset.label = `${label} ( [ )`;
    resizer.setAttribute("aria-valuenow", String(collapsed ? SIDE_MIN : sideW));
    resizer.setAttribute("aria-valuetext", collapsed ? "collapsed to icons" : `${sideW} pixels`);
  }
  function saveSide() {
    try { localStorage.setItem("sidebar", JSON.stringify({ w: sideW, collapsed: isCollapsed() })); } catch (e) { /* private mode */ }
  }
  const toggleSide = () => { setSide(sideW, !isCollapsed()); saveSide(); Charts.hideTip(); };
  setSide(sideW, isCollapsed());
  sideToggle.addEventListener("click", toggleSide);
  document.addEventListener("keydown", (e) => {
    if (e.key !== "[" || e.ctrlKey || e.metaKey || e.altKey || !wide.matches) return;
    const t = e.target;
    if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
    e.preventDefault();
    toggleSide();
  });
  resizer.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || !wide.matches) return;
    e.preventDefault();
    resizer.setPointerCapture(e.pointerId);
    html.classList.add("side-dragging");
    const startX = e.clientX, startW = isCollapsed() ? RAIL : sideW;
    let x = startX, frame = 0;
    // While dragging, the width goes straight onto the three things that use it. Changing --side-w-user
    // on <html> would make the browser restyle every element on the page on every move.
    const live = [
      [shell, "gridTemplateColumns", (w) => `${w}px minmax(0, 1fr)`],
      [shell, "boxShadow", (w) => (wide.matches ? `inset ${w}px 0 0 var(--ink-2)` : "")],
      [ambient, "left", (w) => `${w}px`],
    ];
    const apply = () => {
      frame = 0;
      const w = startW + (x - startX);
      if ((w < SNAP) !== isCollapsed()) setSide(sideW, w < SNAP);  // crossing into or out of the rail
      if (w >= SNAP) {
        sideW = clampSide(w);
        for (const [el, prop, val] of live) el.style[prop] = val(sideW);
      } else for (const [el, prop] of live) el.style[prop] = "";
    };
    const move = (ev) => { x = ev.clientX; if (!frame) frame = requestAnimationFrame(apply); };
    const end = () => {
      if (frame) { cancelAnimationFrame(frame); apply(); }
      setSide(sideW, isCollapsed());  // hand the width back to the stylesheet
      for (const [el, prop] of live) el.style[prop] = "";
      html.classList.remove("side-dragging");
      resizer.removeEventListener("pointermove", move);
      resizer.removeEventListener("pointerup", end);
      resizer.removeEventListener("pointercancel", end);
      saveSide();
    };
    resizer.addEventListener("pointermove", move);
    resizer.addEventListener("pointerup", end);
    resizer.addEventListener("pointercancel", end);
  });
  resizer.addEventListener("dblclick", () => { setSide(SIDE_DEFAULT, false); saveSide(); });  // back to the default
  resizer.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 48 : 16;
    const now = isCollapsed() ? RAIL : sideW;
    let next;
    if (e.key === "ArrowLeft") next = now - step;
    else if (e.key === "ArrowRight") next = isCollapsed() ? sideW : now + step;
    else if (e.key === "Home") next = SIDE_MIN;
    else if (e.key === "End") next = SIDE_MAX;
    else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggleSide(); return; }
    else return;
    e.preventDefault();
    setSide(next < SIDE_MIN ? sideW : next, next < SIDE_MIN);  // past the minimum, it collapses
    saveSide();
  });

  route();
})();
