/* Small SVG chart kit for the dashboard (no dependencies).
 *
 * Rules it follows: one y-axis per chart; 2px lines, >=8px end dots with a 2px surface ring;
 * bars <=24px thick with a 4px rounded data end and a square baseline; hairline solid grid;
 * legend for >=2 series; selective direct labels; every chart has a hover/focus tooltip and a
 * table-view twin (see chartCard). Series colors are CSS variables, so the theme toggle
 * restyles charts without a redraw. All data strings go through textContent.
 */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";

  function svg(tag, attrs, parent) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === undefined || v === null) continue;
      if (k === "style") Object.assign(el.style, v);
      else if (k === "text") el.textContent = v;
      else el.setAttribute(k, v);
    }
    if (parent) parent.appendChild(el);
    return el;
  }

  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "style") Object.assign(el.style, v);
      else if (k === "text") el.textContent = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) {
      if (c === null || c === undefined || c === false) continue;
      el.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
    }
    return el;
  }

  // ------------------------------------------------------------------ scales & ticks
  function niceStep(span, count) {
    const raw = span / Math.max(count, 1);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const step = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
    return step * mag;
  }
  function niceTicks(min, max, count = 5) {
    if (!(max > min)) max = min + 1;
    const step = niceStep(max - min, count);
    const lo = Math.floor(min / step) * step;
    const hi = Math.ceil(max / step) * step;
    const ticks = [];
    for (let v = lo; v <= hi + step / 2; v += step) ticks.push(+v.toFixed(10));
    return ticks;
  }
  const parseDate = (s) => new Date(s + "T00:00:00");
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const fmtShortDate = (s) => { const d = parseDate(s); return `${MONTHS[d.getMonth()]} ${d.getDate()}`; };
  const fmtMonthYear = (s) => { const d = parseDate(s); return `${MONTHS[d.getMonth()]} '${String(d.getFullYear()).slice(2)}`; };
  const fmtLongDate = (s) => { const d = parseDate(s); return `${MONTHS[d.getMonth()]} ${d.getDate()}, ${d.getFullYear()}`; };

  // ------------------------------------------------------------------ tooltip
  const tip = () => document.getElementById("tooltip");
  function showTip(evtOrRect, head, rows) {
    const t = tip();
    t.replaceChildren();
    if (head) t.appendChild(h("div", { class: "tt-head", text: head }));
    for (const r of rows) {
      t.appendChild(
        h("div", { class: "tt-row" },
          r.color ? h("span", { class: "tt-key", style: { background: r.color } }) : null,
          h("span", { class: "tt-val", text: r.value }),
          r.label ? h("span", { class: "tt-lab", text: r.label }) : null)
      );
    }
    t.hidden = false;
    let x, y;
    if (evtOrRect.clientX !== undefined) { x = evtOrRect.clientX; y = evtOrRect.clientY; }
    else { x = evtOrRect.right; y = evtOrRect.top + evtOrRect.height / 2; }
    const tw = t.offsetWidth, th = t.offsetHeight;
    let left = x + 14, top = y - th / 2;
    if (left + tw > window.innerWidth - 8) left = x - tw - 14;
    top = Math.max(8, Math.min(top, window.innerHeight - th - 8));
    t.style.left = left + "px";
    t.style.top = top + "px";
  }
  function hideTip() { tip().hidden = true; }

  // ------------------------------------------------------------------ responsive mount
  function mount(el, draw) {
    let lastW = 0;
    const render = () => {
      const w = Math.max(280, Math.floor(el.clientWidth));
      if (w === lastW) return;
      if (lastW) el.classList.add("redraw");  // a resize redraws without the entrance animation
      lastW = w;
      el.replaceChildren();
      draw(w);
    };
    // While the sidebar is being dragged, wait until the width settles (CSS scales the old drawing meanwhile)
    // instead of redrawing every chart on every frame.
    let settle = 0;
    const ro = new ResizeObserver(() => {
      clearTimeout(settle);
      if (document.documentElement.classList.contains("side-dragging")) settle = setTimeout(render, 150);
      else render();
    });
    ro.observe(el);
    render();
  }

  function legend(items) {
    const ul = h("ul", { class: "legend" });
    for (const it of items) {
      const key =
        it.kind === "rect" ? h("span", { class: "key-rect", style: { background: it.color } })
        : it.kind === "ref" ? h("span", { class: "key-ref" })
        : h("span", { class: "key-line", style: { background: it.color } });
      ul.appendChild(h("li", {}, key, h("span", { text: it.label })));
    }
    return ul;
  }

  // ------------------------------------------------------------------ line chart
  /* o: {series:[{label,color,values:[{x:'YYYY-MM-DD',y}]}], height, yFormat, tickFormat,
   *     yMin, yMax, refs:[{y,label}], endLabel: index of series to label at its end,
   *     ariaLabel, extraRows(i) -> [{value,label}] } */
  function lineChart(container, o) {
    const wrap = h("div", { class: "chart" });
    if (o.series.length > 1 || (o.refs || []).some((r) => r.legend)) {
      const items = o.series.length > 1 ? o.series.map((s) => ({ label: s.label, color: s.color, kind: "line" })) : [];
      for (const r of o.refs || []) if (r.legend) items.push({ label: r.legend, kind: "ref" });
      container.appendChild(legend(items));
    }
    container.appendChild(wrap);
    const fmtY = o.yFormat || ((v) => String(v));
    const fmtTick = o.tickFormat || fmtY;
    const xsStr = o.series[0].values.map((v) => v.x);
    const xs = xsStr.map((s) => +parseDate(s));

    mount(wrap, (W) => {
      const H = o.height || 260;
      const m = { t: 16, r: o.endLabel !== undefined ? 64 : 18, b: 30, l: 48 };
      const all = [];
      for (const s of o.series) for (const v of s.values) if (v.y !== null && v.y !== undefined) all.push(v.y);
      for (const r of o.refs || []) all.push(r.y);
      const yMin = o.yMin !== undefined ? o.yMin : Math.min(0, ...all);
      const ticks = niceTicks(yMin, o.yMax !== undefined ? o.yMax : Math.max(...all) * 1.06, 5);
      const y0 = ticks[0], y1 = ticks[ticks.length - 1];
      const x0 = xs[0], x1 = xs[xs.length - 1];
      const sx = (t) => m.l + ((t - x0) / (x1 - x0 || 1)) * (W - m.l - m.r);
      const sy = (v) => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b);
      const root = svg("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: 0, "aria-label": o.ariaLabel || "line chart" }, wrap);

      for (const t of ticks) {
        svg("line", { class: t === y0 ? "axis-line" : "grid-line", x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t) }, root);
        svg("text", { x: m.l - 8, y: sy(t) + 4, "text-anchor": "end", text: fmtTick(t) }, root);
      }
      // x ticks: placed by time, not by index, so uneven gaps in the data never bunch the labels
      const maxTicks = Math.max(2, Math.floor((W - m.l - m.r) / 80));
      const spanDays = (x1 - x0) / 86400000;
      if (spanDays > 120) {
        const start = new Date(x0); start.setDate(1); start.setMonth(start.getMonth() + 1);
        const months = [];
        for (let d = new Date(start); +d <= x1; d.setMonth(d.getMonth() + 1)) months.push(new Date(d));
        const every = Math.max(1, Math.ceil(months.length / maxTicks));
        months.forEach((d, k) => {
          if (k % every) return;
          const X = sx(+d);
          const iso = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-01`;
          svg("line", { class: "grid-line", x1: X, x2: X, y1: H - m.b, y2: H - m.b + 4 }, root);
          svg("text", { x: X, y: H - m.b + 18, "text-anchor": "middle", text: (o.xFormat || fmtMonthYear)(iso) }, root);
        });
      } else {
        const nx = Math.min(xsStr.length, maxTicks);
        const step = (xsStr.length - 1) / (nx - 1 || 1);
        for (let k = 0; k < nx; k++) {
          const i = Math.round(k * step);
          const anchor = k === 0 ? "start" : k === nx - 1 ? "end" : "middle";
          svg("text", { x: sx(xs[i]), y: H - m.b + 18, "text-anchor": anchor, text: (o.xFormat || fmtShortDate)(xsStr[i]) }, root);
        }
      }
      for (const r of o.refs || []) {
        svg("line", { class: "ref-line", x1: m.l, x2: W - m.r, y1: sy(r.y), y2: sy(r.y) }, root);
        if (r.label) svg("text", { class: "ref-label", x: W - m.r, y: sy(r.y) - 5, "text-anchor": "end", text: r.label }, root);
      }
      o.series.forEach((s, si) => {
        let d = "", pen = false, last = null;
        s.values.forEach((v, i) => {
          if (v.y === null || v.y === undefined) { pen = false; return; }
          d += `${pen ? "L" : "M"}${sx(xs[i]).toFixed(1)},${sy(v.y).toFixed(1)}`;
          pen = true; last = i;
        });
        svg("path", { class: "series-line", d, pathLength: 1, style: { stroke: s.color, opacity: s.dim ? 0.9 : 1 } }, root);
        if (last !== null) {
          svg("circle", { class: "dot end-mark", cx: sx(xs[last]), cy: sy(s.values[last].y), r: 4, style: { fill: s.color } }, root);
          if (o.endLabel === si) {
            svg("text", { class: "val-label end-mark", x: sx(xs[last]) + 9, y: sy(s.values[last].y) + 4, text: fmtY(s.values[last].y) }, root);
          }
        }
      });

      // crosshair layer: snaps to the nearest x; the tooltip lists every series at that x
      const cross = svg("g", { style: { display: "none" } }, root);
      const vline = svg("line", { class: "crosshair", y1: m.t, y2: H - m.b }, cross);
      const dots = o.series.map((s) => svg("circle", { class: "dot", r: 4.5, style: { fill: s.color } }, cross));
      const showAt = (i, evt) => {
        cross.style.display = "";
        const X = sx(xs[i]);
        vline.setAttribute("x1", X); vline.setAttribute("x2", X);
        const rows = [];
        o.series.forEach((s, si) => {
          const v = s.values[i].y;
          if (v === null || v === undefined) { dots[si].style.display = "none"; return; }
          dots[si].style.display = "";
          dots[si].setAttribute("cx", X); dots[si].setAttribute("cy", sy(v));
          rows.push({ color: s.color, value: fmtY(v), label: o.series.length > 1 ? s.label : (s.tipLabel || ""), y: v });
        });
        rows.sort((a, b) => b.y - a.y);
        for (const r of o.refs || []) if (r.tip) rows.push({ value: fmtY(r.y), label: r.tip });
        if (o.extraRows) rows.push(...o.extraRows(i));
        const box = root.getBoundingClientRect();
        const pos = evt && evt.clientX !== undefined ? evt : { clientX: box.left + X, clientY: box.top + m.t + 40 };
        showTip(pos, fmtLongDate(xsStr[i]), rows);
      };
      const nearest = (px) => {
        let best = 0, bd = Infinity;
        xs.forEach((t, i) => { const dd = Math.abs(sx(t) - px); if (dd < bd) { bd = dd; best = i; } });
        return best;
      };
      const hit = svg("rect", { class: "hit", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b }, root);
      let cur = xs.length - 1;
      hit.addEventListener("pointermove", (e) => {
        const box = root.getBoundingClientRect();
        cur = nearest(e.clientX - box.left);
        showAt(cur, e);
      });
      hit.addEventListener("pointerleave", () => { cross.style.display = "none"; hideTip(); });
      if (o.onClick) hit.addEventListener("click", () => o.onClick(cur));
      root.addEventListener("focus", () => showAt(cur));
      root.addEventListener("blur", () => { cross.style.display = "none"; hideTip(); });
      root.addEventListener("keydown", (e) => {
        if (e.key === "ArrowLeft") cur = Math.max(0, cur - 1);
        else if (e.key === "ArrowRight") cur = Math.min(xs.length - 1, cur + 1);
        else if (e.key === "Enter" && o.onClick) return o.onClick(cur);
        else return;
        e.preventDefault();
        showAt(cur);
      });
    });
  }

  // ------------------------------------------------------------------ dot + whisker
  /* o: {rows:[{label,est,lo,hi,color,tip:[{value,label}]}], format, tickFormat, refs:[{x,label}],
   *     domain:[min,max], ariaLabel} */
  function dotWhisker(container, o) {
    const wrap = h("div", { class: "chart" });
    container.appendChild(wrap);
    const fmt = o.format || ((v) => String(v));
    mount(wrap, (W) => {
      const rowH = 46;
      const labelW = Math.min(240, Math.max(...o.rows.map((r) => r.label.length)) * 7 + 16);
      const refs = o.refs || [];
      const m = { t: refs.length ? 26 + 12 * Math.max(0, refs.length - 1) : 8, r: 78, b: 28, l: labelW };
      const H = m.t + o.rows.length * rowH + m.b;
      const vals = o.rows.flatMap((r) => [r.lo, r.hi, r.est]).concat(refs.map((r) => r.x));
      const dom = o.domain || [Math.min(0, ...vals), Math.max(...vals)];
      const ticks = niceTicks(dom[0], dom[1], 5);
      const x0 = ticks[0], x1 = ticks[ticks.length - 1];
      const sx = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
      const root = svg("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.ariaLabel || "estimates with confidence intervals" }, wrap);
      for (const t of ticks) {
        svg("line", { class: "grid-line", x1: sx(t), x2: sx(t), y1: m.t, y2: H - m.b }, root);
        svg("text", { x: sx(t), y: H - m.b + 18, "text-anchor": "middle", text: (o.tickFormat || fmt)(t) }, root);
      }
      refs.forEach((r, i) => {
        svg("line", { class: r.zero ? "axis-line" : "ref-line", x1: sx(r.x), x2: sx(r.x), y1: m.t - 4, y2: H - m.b }, root);
        if (r.label) {
          const X = sx(r.x);
          const anchor = X > W - m.r - 60 ? "end" : X < m.l + 60 ? "start" : "middle";
          svg("text", { class: "ref-label", x: X, y: m.t - 10 - 12 * (refs.length - 1 - i), "text-anchor": anchor, text: r.label }, root);
        }
      });
      o.rows.forEach((r, i) => {
        const cy = m.t + i * rowH + rowH / 2;
        const g = svg("g", { tabindex: 0, role: "listitem", "aria-label": `${r.label}: ${fmt(r.est)} (95% CI ${fmt(r.lo)} to ${fmt(r.hi)})` }, root);
        svg("text", { class: "row-label", x: 0, y: cy + 4, text: r.label }, g);
        const color = r.color || "var(--series-1)";
        const wh = svg("g", { class: "whisker", style: { transformOrigin: `${sx(r.est)}px ${cy}px`, animationDelay: `${i * 90}ms` } }, g);
        svg("line", { x1: sx(r.lo), x2: sx(r.hi), y1: cy, y2: cy, style: { stroke: color, strokeWidth: 2, strokeLinecap: "round" } }, wh);
        for (const v of [r.lo, r.hi]) svg("line", { x1: sx(v), x2: sx(v), y1: cy - 5, y2: cy + 5, style: { stroke: color, strokeWidth: 2, strokeLinecap: "round" } }, wh);
        const dot = svg("circle", { class: "dot end-mark", cx: sx(r.est), cy, r: 5.5, style: { fill: color } }, g);
        svg("text", { class: "val-label end-mark", x: sx(r.hi) + 10, y: cy + 4, text: fmt(r.est) }, g);
        const band = svg("rect", { class: "bar-hit", x: 0, y: cy - rowH / 2, width: W, height: rowH }, g);
        const rows = [{ color, value: fmt(r.est), label: "estimate" }, { value: `${fmt(r.lo)} to ${fmt(r.hi)}`, label: "95% CI" }, ...(r.tip || [])];
        const on = (e) => { dot.classList.add("mark-hover"); showTip(e && e.clientX !== undefined ? e : g.getBoundingClientRect(), r.label, rows); };
        const off = () => { dot.classList.remove("mark-hover"); hideTip(); };
        band.addEventListener("pointermove", on);
        band.addEventListener("pointerleave", off);
        g.addEventListener("focus", () => on());
        g.addEventListener("blur", off);
      });
    });
  }

  // ------------------------------------------------------------------ horizontal bars
  /* o: {rows:[{label,value,color,tip}], format, max, ariaLabel} */
  function hbar(container, o) {
    const wrap = h("div", { class: "chart" });
    container.appendChild(wrap);
    const fmt = o.format || ((v) => String(v));
    mount(wrap, (W) => {
      const rowH = 38, thick = 18;
      const labelW = Math.min(220, Math.max(...o.rows.map((r) => r.label.length)) * 7 + 16);
      const m = { t: 4, r: 64, b: 4, l: labelW };
      const H = m.t + o.rows.length * rowH + m.b;
      const max = o.max || Math.max(...o.rows.map((r) => r.value)) * 1.02;
      const sx = (v) => m.l + (v / max) * (W - m.l - m.r);
      const root = svg("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "list", "aria-label": o.ariaLabel || "bar chart" }, wrap);
      svg("line", { class: "axis-line", x1: m.l, x2: m.l, y1: m.t, y2: H - m.b }, root);
      o.rows.forEach((r, i) => {
        const y = m.t + i * rowH + (rowH - thick) / 2;
        const g = svg("g", { tabindex: 0, role: "listitem", "aria-label": `${r.label}: ${fmt(r.value)}` }, root);
        svg("text", { class: "row-label", x: 0, y: y + thick / 2 + 4, text: r.label }, g);
        const x1 = sx(r.value), x0 = m.l + 1;
        const rr = Math.min(4, Math.max(0, x1 - x0));
        const d = `M${x0},${y}H${x1 - rr}Q${x1},${y} ${x1},${y + rr}V${y + thick - rr}Q${x1},${y + thick} ${x1 - rr},${y + thick}H${x0}Z`;
        const bar = svg("path", { class: "bar-h", d, style: { fill: r.color || "var(--series-1)", animationDelay: `${i * 110}ms` } }, g);
        svg("text", { class: "val-label end-mark", x: x1 + 8, y: y + thick / 2 + 4, text: fmt(r.value) }, g);
        const band = svg("rect", { class: "bar-hit", x: 0, y: m.t + i * rowH, width: W, height: rowH }, g);
        const rows = [{ color: r.color || "var(--series-1)", value: fmt(r.value), label: o.valueLabel || "" }, ...(r.tip || [])];
        const on = (e) => { bar.classList.add("mark-hover"); showTip(e && e.clientX !== undefined ? e : g.getBoundingClientRect(), r.label, rows); };
        const off = () => { bar.classList.remove("mark-hover"); hideTip(); };
        band.addEventListener("pointermove", on);
        band.addEventListener("pointerleave", off);
        g.addEventListener("focus", () => on());
        g.addEventListener("blur", off);
      });
    });
  }

  // ------------------------------------------------------------------ columns
  /* o: {values:[{x:'YYYY-MM-DD',y,tip}], color, format, tickFormat, refs:[{y,label}], height, ariaLabel} */
  function columns(container, o) {
    const wrap = h("div", { class: "chart" });
    if ((o.refs || []).some((r) => r.legend)) {
      container.appendChild(legend([{ label: o.label || "value", color: o.color, kind: "rect" }, ...o.refs.filter((r) => r.legend).map((r) => ({ label: r.legend, kind: "ref" }))]));
    }
    container.appendChild(wrap);
    const fmt = o.format || ((v) => String(v));
    mount(wrap, (W) => {
      const H = o.height || 240;
      const hasRefLabels = (o.refs || []).some((r) => r.label);
      const m = { t: 16, r: hasRefLabels ? 132 : 18, b: 30, l: 44 };
      const all = o.values.map((v) => v.y).concat((o.refs || []).map((r) => r.y));
      const ticks = niceTicks(0, Math.max(...all) * 1.08, 5);
      const y1 = ticks[ticks.length - 1];
      const n = o.values.length;
      const band = (W - m.l - m.r) / n;
      const bw = Math.min(24, Math.max(3, band - 2));
      const sx = (i) => m.l + i * band + (band - bw) / 2;
      const sy = (v) => m.t + (1 - v / y1) * (H - m.t - m.b);
      const root = svg("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "list", "aria-label": o.ariaLabel || "column chart" }, wrap);
      for (const t of ticks) {
        svg("line", { class: t === 0 ? "axis-line" : "grid-line", x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t) }, root);
        svg("text", { x: m.l - 8, y: sy(t) + 4, "text-anchor": "end", text: (o.tickFormat || fmt)(t) }, root);
      }
      const every = Math.max(1, Math.ceil(n / Math.max(2, Math.floor((W - m.l - m.r) / 70))));
      o.values.forEach((v, i) => {
        if (i % every === 0) svg("text", { x: sx(i) + bw / 2, y: H - m.b + 18, "text-anchor": "middle", text: (o.xFormat || fmtShortDate)(v.x) }, root);
      });
      o.values.forEach((v, i) => {
        const x = sx(i), yb = sy(0), yt = sy(v.y);
        const rr = Math.min(4, Math.max(0, yb - yt), bw / 2);
        const d = `M${x},${yb}V${yt + rr}Q${x},${yt} ${x + rr},${yt}H${x + bw - rr}Q${x + bw},${yt} ${x + bw},${yt + rr}V${yb}Z`;
        const g = svg("g", { tabindex: 0, role: "listitem", "aria-label": `${fmtLongDate(v.x)}: ${fmt(v.y)}` }, root);
        const col = svg("path", { class: "bar-v", d, style: { fill: o.color || "var(--series-1)", animationDelay: `${i * 18}ms` } }, g);
        const hitR = svg("rect", { class: "bar-hit", x: m.l + i * band, y: m.t, width: band, height: H - m.t - m.b }, g);
        const rows = [{ color: o.color || "var(--series-1)", value: fmt(v.y), label: o.label || "" }, ...(v.tip || [])];
        const on = (e) => { col.classList.add("mark-hover"); showTip(e && e.clientX !== undefined ? e : g.getBoundingClientRect(), fmtLongDate(v.x), rows); };
        const off = () => { col.classList.remove("mark-hover"); hideTip(); };
        hitR.addEventListener("pointermove", on);
        hitR.addEventListener("pointerleave", off);
        g.addEventListener("focus", () => on());
        g.addEventListener("blur", off);
      });
      for (const r of o.refs || []) {
        svg("line", { class: "ref-line", x1: m.l, x2: W - m.r + 4, y1: sy(r.y), y2: sy(r.y) }, root);
        if (r.label) svg("text", { class: "ref-label", x: W - m.r + 8, y: sy(r.y) + 4, "text-anchor": "start", text: r.label }, root);
      }
    });
  }

  // ------------------------------------------------------------------ stacked horizontal bars
  /* Shares that add up to 1 per row. o: {keys:[{label,color}], rows:[{label,parts:[..],strong}],
   *     format, ariaLabel}. 2px surface gap between segments; direct % labels on wide segments. */
  function stackedHbar(container, o) {
    container.appendChild(legend(o.keys.map((k) => ({ label: k.label, color: k.color, kind: "rect" }))));
    const wrap = h("div", { class: "chart" });
    container.appendChild(wrap);
    const fmt = o.format || ((v) => `${Math.round(v * 100)}%`);
    mount(wrap, (W) => {
      const rowH = 30, thick = 18;
      const labelW = Math.min(200, Math.max(...o.rows.map((r) => r.label.length)) * 7 + 16);
      const m = { t: 4, r: 8, b: 22, l: labelW };
      const H = m.t + o.rows.length * rowH + m.b;
      const sx = (v) => m.l + v * (W - m.l - m.r);
      const root = svg("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "list", "aria-label": o.ariaLabel || "stacked bars" }, wrap);
      for (const t of [0, 0.25, 0.5, 0.75, 1]) {
        svg("line", { class: t === 0 ? "axis-line" : "grid-line", x1: sx(t), x2: sx(t), y1: m.t, y2: H - m.b }, root);
        svg("text", { x: sx(t), y: H - m.b + 16, "text-anchor": t === 0 ? "start" : t === 1 ? "end" : "middle", text: `${t * 100}%` }, root);
      }
      o.rows.forEach((r, i) => {
        const y = m.t + i * rowH + (rowH - thick) / 2;
        const desc = o.keys.map((k, j) => `${k.label} ${fmt(r.parts[j])}`).join(", ");
        const g = svg("g", { tabindex: 0, role: "listitem", "aria-label": `${r.label}: ${desc}` }, root);
        svg("text", { class: "row-label", x: 0, y: y + thick / 2 + 4, text: r.label, style: r.strong ? { fontWeight: 700 } : {} }, g);
        let acc = 0;
        const segs = [];
        r.parts.forEach((v, j) => {
          if (!(v > 0)) return;
          const x0 = sx(acc) + (acc > 0 ? 1 : 0), x1 = sx(acc + v) - (acc + v < 0.9999 ? 1 : 0);
          acc += v;
          if (x1 - x0 < 0.5) return;
          segs.push(svg("rect", { class: "bar-h", x: x0, y, width: x1 - x0, height: thick, rx: 2, style: { fill: o.keys[j].color, animationDelay: `${i * 60}ms` } }, g));
          if (x1 - x0 > 34) svg("text", { class: "seg-label", x: (x0 + x1) / 2, y: y + thick / 2 + 4, "text-anchor": "middle", text: fmt(v) }, g);
        });
        const band = svg("rect", { class: "bar-hit", x: 0, y: m.t + i * rowH, width: W, height: rowH }, g);
        const rows = o.keys.map((k, j) => ({ color: k.color, value: fmt(r.parts[j]), label: k.label }));
        const on = (e) => { segs.forEach((s) => s.classList.add("mark-hover")); showTip(e && e.clientX !== undefined ? e : g.getBoundingClientRect(), r.label, rows); };
        const off = () => { segs.forEach((s) => s.classList.remove("mark-hover")); hideTip(); };
        band.addEventListener("pointermove", on);
        band.addEventListener("pointerleave", off);
        g.addEventListener("focus", () => on());
        g.addEventListener("blur", off);
      });
    });
  }

  // ------------------------------------------------------------------ table twin
  /* columns: [{key,label,num,fmt}] */
  function table(columns, rows) {
    const thead = h("thead", {}, h("tr", {}, columns.map((c) => h("th", { class: c.num ? "num" : null, text: c.label }))));
    const tbody = h("tbody", {}, rows.map((r) => h("tr", {}, columns.map((c) => {
      const v = r[c.key];
      return h("td", { class: c.num ? "num" : null, text: v === null || v === undefined ? "–" : c.fmt ? c.fmt(v, r) : String(v) });
    }))));
    return h("div", { class: "table-wrap" }, h("table", {}, thead, tbody));
  }

  /* A card holding one chart and its table view, with a Chart | Table toggle. */
  function chartCard({ title, subtitle, draw, tableColumns, tableRows, extra }) {
    const body = h("div", {});
    const card = h("section", { class: "card" });
    let mode = "chart";
    const btnChart = h("button", { type: "button", "aria-pressed": "true", text: "Chart" });
    const btnTable = h("button", { type: "button", "aria-pressed": "false", text: "Table" });
    const render = () => {
      body.replaceChildren();
      btnChart.setAttribute("aria-pressed", String(mode === "chart"));
      btnTable.setAttribute("aria-pressed", String(mode === "table"));
      if (mode === "chart") draw(body);
      else body.appendChild(table(tableColumns, tableRows));
    };
    btnChart.addEventListener("click", () => { mode = "chart"; render(); });
    btnTable.addEventListener("click", () => { mode = "table"; render(); });
    card.appendChild(
      h("div", { class: "card-head" },
        h("div", {}, h("h2", { text: title }), subtitle ? h("p", { text: subtitle }) : null),
        tableColumns ? h("div", { class: "card-tools" }, h("div", { class: "seg", role: "group", "aria-label": "View" }, btnChart, btnTable)) : null)
    );
    card.appendChild(body);
    if (extra) card.appendChild(extra);
    requestAnimationFrame(render);
    return card;
  }

  window.Charts = { h, lineChart, dotWhisker, hbar, stackedHbar, columns, table, chartCard, showTip, hideTip, fmtShortDate, fmtLongDate, fmtMonthYear };
})();
