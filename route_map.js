// Interactive route map (see route_map.py). Drag either end of the route to a major airport.
const NS = "http://www.w3.org/2000/svg";
const CLICK_SLOP = 4; // map units a pointer must move before it counts as a drag

function el(tag, attrs, parent, text) {
  const node = document.createElementNS(NS, tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
  if (text) node.textContent = text;
  parent.appendChild(node);
  return node;
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const { width, height, dots, airports, majors, rates } = data;
  const root = parentElement.querySelector(".map");
  root.replaceChildren();

  const route = { origin: data.origin, dest: data.dest };
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img",
    "aria-label": `Map of the route from ${airports[route.origin].city} to ${airports[route.dest].city}` }, root);
  const status = document.createElement("div");
  status.className = "status";
  root.appendChild(status);

  // On narrow screens, enlarge labels and touch targets so they stay usable
  const zoom = Math.min(2, Math.max(1, 520 / (root.clientWidth || width)));

  for (const [x, y] of dots) el("circle", { cx: x, cy: y, r: 2, class: "dot" }, svg);
  const majorDots = {};
  for (const code of majors) {
    const { x, y } = airports[code];
    majorDots[code] = el("circle", { cx: x, cy: y, r: 3.5 * Math.sqrt(zoom), class: "major" }, svg);
  }
  const arc = el("path", { class: "arc" }, svg);
  const ends = {};
  for (const end of ["origin", "dest"]) {
    const g = el("g", { class: "end", "data-end": end }, svg);
    ends[end] = {
      g,
      hit: el("circle", { r: 22 * zoom, class: "hit" }, g),
      knob: el("circle", { r: 7 * Math.sqrt(zoom), class: "knob" }, g),
      label: el("text", { class: "label", "font-size": 17 * zoom }, g),
    };
  }

  // pointer: where the dragged end is being held; otherwise ends sit on their airports
  function draw(dragging, pointer) {
    const at = {};
    for (const end of ["origin", "dest"]) at[end] = end === dragging && pointer ? pointer : airports[route[end]];
    const { origin: a, dest: b } = at;
    const rise = Math.hypot(b.x - a.x, b.y - a.y) * 0.28;
    arc.setAttribute("d", `M${a.x} ${a.y} Q${(a.x + b.x) / 2} ${Math.max((a.y + b.y) / 2 - rise, 6)} ${b.x} ${b.y}`);
    for (const end of ["origin", "dest"]) {
      const { hit, knob, label } = ends[end];
      const p = at[end], other = at[end === "origin" ? "dest" : "origin"];
      for (const c of [hit, knob]) { c.setAttribute("cx", p.x); c.setAttribute("cy", p.y); }
      // Label on the side facing away from the route, unless that would leave the map
      const room = 60 * zoom;
      const right = p.x > width - room ? false : p.x < room ? true : p.x >= other.x;
      label.setAttribute("x", p.x + (right ? 13 : -13) * Math.sqrt(zoom));
      label.setAttribute("y", p.y + 6 * zoom);
      label.setAttribute("text-anchor", right ? "start" : "end");
      label.textContent = route[end];
    }
    for (const code of majors) {
      majorDots[code].classList.toggle("target", Boolean(dragging) && route[dragging] === code);
    }
    if (dragging) {
      const rate = rates[`${route.origin}-${route.dest}`];
      status.textContent = `${airports[route.origin].city} to ${airports[route.dest].city}: ` +
        (rate ? `${Math.round(rate[0] * 100)}% of ${rate[1].toLocaleString("en-US")} flights arrived late`
              : "no direct flights in our data");
    } else {
      status.textContent = "Drag either end of the route to another major airport.";
    }
  }

  function toMap(event) {
    const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    return { x: Math.min(width, Math.max(0, p.x)), y: Math.min(height, Math.max(0, p.y)) };
  }

  let drag = null;
  function finish(keep) {
    if (!drag) return;
    const { end, moved, original } = drag;
    drag = null;
    svg.classList.remove("dragging");
    if (!keep || !moved) route[end] = original;
    draw();
    if (route[end] !== original) setTriggerValue("route", { origin: route.origin, dest: route.dest });
  }

  for (const end of ["origin", "dest"]) {
    const { g } = ends[end];
    // Touching a handle drags it; touching anywhere else on the map still scrolls the page
    g.addEventListener("touchstart", (event) => event.preventDefault(), { passive: false });
    g.addEventListener("pointerdown", (event) => {
      if (drag || event.button !== 0) return;
      event.preventDefault();
      g.setPointerCapture(event.pointerId);
      drag = { end, start: toMap(event), moved: false, original: route[end], id: event.pointerId };
      svg.classList.add("dragging");
    });
    g.addEventListener("pointermove", (event) => {
      if (!drag || drag.end !== end || event.pointerId !== drag.id) return;
      const p = toMap(event);
      drag.moved ||= Math.hypot(p.x - drag.start.x, p.y - drag.start.y) > CLICK_SLOP;
      if (!drag.moved) return;
      const other = route[end === "origin" ? "dest" : "origin"];
      const distance = (code) => Math.hypot(airports[code].x - p.x, airports[code].y - p.y);
      route[end] = [...majors, drag.original].filter((code) => code !== other)
        .reduce((best, code) => (distance(code) < distance(best) ? code : best));
      draw(end, p);
    });
    g.addEventListener("pointerup", (event) => { if (drag && event.pointerId === drag.id) finish(true); });
    g.addEventListener("pointercancel", () => finish(false));
  }
  const onKey = (event) => { if (event.key === "Escape") finish(false); };
  document.addEventListener("keydown", onKey);

  draw();
  return () => document.removeEventListener("keydown", onKey);
}
