/* EpiNexus front end. Talks to the Flask routes in app.py. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (p) => (p == null ? "–" : (p * 100).toFixed(p < 0.1 ? 1 : 0) + "%");
  const TIER = { 0: "Basic", 1: "State", 2: "Central" };
  const TYPE = { restaurant: "Restaurant", distributor: "Distributor", farm: "Farm", dish: "Dish", ingredient: "Ingredient", unknown: "Node" };
  
  async function api(path, opts = {}) {
    const isForm = opts.body instanceof FormData;
    const res = await fetch(path, { headers: isForm ? {} : { "Content-Type": "application/json" }, credentials: "same-origin", ...opts,
      body: opts.body ? (isForm ? opts.body : JSON.stringify(opts.body)) : undefined });
    let data = {};
    try { data = await res.json(); } catch (_) { /* empty body */ }
    if (!res.ok) { const err = new Error(data.error || `Request failed (${res.status})`); err.status = res.status; err.field = data.field; throw err; }
    return data;
  }

  let toastT;
  function toast(msg) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(toastT); toastT = setTimeout(() => (t.hidden = true), 2800); }

  function riskColor(x) {
    const low = getComputedStyle(document.documentElement).getPropertyValue("--risk-low").trim().split(",").map(Number);
    const stops = [[0, low], [0.35, [242, 193, 78]], [0.65, [224, 102, 47]], [1, [179, 32, 42]]];
    x = Math.max(0, Math.min(1, x || 0));
    let i = 0; while (i < stops.length - 2 && x > stops[i + 1][0]) i++;
    const [a, ca] = stops[i], [b, cb] = stops[i + 1], k = (x - a) / (b - a);
    return `rgb(${ca.map((v, j) => Math.round(v + (cb[j] - v) * k)).join(",")})`;
  }
  function timeAgo(iso) {
    const d = new Date(iso); const s = (Date.now() - d.getTime()) / 1000;
    if (isNaN(s)) return "";
    if (s < 60) return "just now"; if (s < 3600) return Math.round(s / 60) + " min ago";
    return Math.round(s / 3600) + " h ago";
  }
  const fmtTime = (iso) => {
    const dateOnly = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(iso || ""));
    if (dateOnly) return new Date(Number(dateOnly[1]), Number(dateOnly[2]) - 1, Number(dateOnly[3])).toLocaleDateString([], { day: "numeric", month: "short", year: "numeric" });
    const d = new Date(iso); return isNaN(d) ? "" : d.toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  };
  const sevPill = (s) => { s = Number(s) || 0; const c = s >= 8 ? "p-crit" : s >= 5 ? "p-warn" : "p-mute"; return `<span class="pill ${c}">Severity ${s}/10</span>`; };

  /* ================================================= meta / status */
  let META = { restaurants: [], dishes: [], model_trained: false, llm: { ready: false } };
  async function loadMeta() {
    try { META = await api("/api/meta"); } catch (_) { /* keep defaults */ }
    const dot = $("#model-dot"), llmOk = !!(META.llm && META.llm.ready), ok = META.model_trained && llmOk;
    dot.classList.toggle("ok", ok); dot.classList.toggle("bad", !ok);
    dot.title = `GNN: ${META.model_trained ? "trained model loaded" : "no checkpoint"} · Chat LLM: ${llmOk ? (META.llm.model + " via " + META.llm.backend) : (META.llm?.detail || "not available")}`;
    const warn = $("#llm-warning");
    if (warn) { warn.hidden = llmOk; warn.textContent = llmOk ? "" : `The chatbot's language model isn't running yet: ${META.llm?.detail || ""}`; }
    renderChips();
  }

  /* ================================================= chatbot (LLM runs the conversation on the server) */
  const chat = { missing: null, busy: false };
  const thread = $("#thread");
  const symLabel = (s) => String(s).replace(/_/g, " ");

  function addMsg(role, html, cls = "") {
    const el = document.createElement("div");
    el.className = `msg ${role} ${cls}`; el.innerHTML = html;
    thread.appendChild(el); thread.scrollTop = thread.scrollHeight;
    return el;
  }
  function resetChat() { chat.missing = null; api("/api/chat/reset", { method: "POST" }).catch(() => {}); }

  function suggestions() {
    const next = chat.missing && chat.missing[0];
    if (next === "restaurant_name") return META.restaurants.map((r) => r.name);
    if (next === "location") return ["Pune", "Mumbai", "Baner", "Kothrud"];
    if (next === "dish") return [...META.dishes, "I'm not sure"];
    const r = META.restaurants;
    return [
      `I had paneer curry at ${r[0]?.name || "Green Bowl Cafe"} last night and now I'm vomiting`,
      `The garden salad at ${r[2]?.name || "Grand Meridian Hotel"} gave me stomach cramps and fever`,
      "Something I ate yesterday made me sick",
    ];
  }
  function renderChips() {
    $("#chips").innerHTML = suggestions().map((s) => `<button type="button">${esc(s)}</button>`).join("");
  }

  function filedCard(reply, c) {
    const ing = (c.inferred_ingredients || []).map((i) => esc(i.name)).join(", ") || "Unknown";
    return `<b>${esc(reply || "Thanks. Your complaint has been sent to the food safety team.")}</b>
      <div class="filed">
        <dl class="kv">
          <dt>Restaurant</dt><dd>${esc(c.restaurant_name || "Not given")}</dd>
          <dt>Location</dt><dd>${esc(c.location || "Not given")}</dd>
          <dt>Registration</dt><dd class="mono">${esc(c.registration_id || "Not in registry")}</dd>
          <dt>Dish</dt><dd>${esc(c.dish || "Not given")}</dd>
          <dt>Ingredients</dt><dd>${ing}</dd>
          <dt>Symptoms</dt><dd>${esc((c.symptoms || []).map(symLabel).join(", ") || "None reported")}</dd>
          <dt>Severity</dt><dd>${sevPill(c.severity)}</dd>
          <dt>Consumed</dt><dd>${c.consumed_at ? esc(fmtTime(c.consumed_at)) : "Not stated"}</dd>
          <dt>Reported</dt><dd>${esc(fmtTime(c.reported_at))}</dd>
        </dl>
      </div>`;
  }

  async function send(text, billFile = null) {
    text = text.trim(); if ((!text && !billFile) || chat.busy) return;
    addMsg("user", esc(text || `Uploaded bill image: ${billFile.name}`));
    chat.busy = true; $("#composer .send").disabled = true;
    const typing = addMsg("bot", "Thinking…", "typing");
    try {
      let body = { message: text };
      if (billFile) { body = new FormData(); body.append("message", text); body.append("bill_image", billFile); }
      const r = await api("/api/chat", { method: "POST", body });
      typing.remove();
      if (r.status === "asking") { chat.missing = r.missing; addMsg("bot", esc(r.reply)); }
      else if (r.status === "filed") { chat.missing = null; addMsg("bot", filedCard(r.reply, r.complaint), "wide"); }
    } catch (e) {
      typing.remove();
      if (e.status === 401) { leaveApp("Your session ended. Sign in again."); return; }
      addMsg("bot", esc(e.message));
      if (e.status === 503) loadMeta();
    } finally {
      chat.busy = false; $("#composer .send").disabled = false; renderChips();
    }
  }

  const billInput = $("#bill-image");
  $("#pick-bill").addEventListener("click", () => billInput.click());
  billInput.addEventListener("change", () => {
    const name = billInput.files[0]?.name || "";
    $("#bill-name").textContent = name ? `Bill image selected: ${name}` : "";
    $("#bill-name").hidden = !name;
  });
  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const v = $("#chat-input").value, file = billInput.files[0] || null;
    $("#chat-input").value = ""; billInput.value = ""; $("#bill-name").hidden = true; autoGrow(); send(v, file);
  });
  const input = $("#chat-input");
  function autoGrow() { input.style.height = "auto"; input.style.height = Math.min(120, input.scrollHeight) + "px"; }
  input.addEventListener("input", autoGrow);
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); } });
  $("#chips").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) send(b.textContent); });

  /* ================================================= sign-in, roles, views */
  const auth = { mode: "login", role: "user", user: null };
  const ROLE_LABEL = { user: "Customer", admin: "Admin · food safety officer" };

  function setRole(role) {
    auth.role = role;
    document.querySelectorAll(".role-pick button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.role === role)));
    syncAuthForm();
  }
  function setMode(mode) { auth.mode = mode; syncAuthForm(); $("#auth-error").hidden = true; }
  function syncAuthForm() {
    const reg = auth.mode === "register";
    $("#auth-title").textContent = reg ? "Create your account" : "Sign in";
    $("#auth-sub").textContent = reg ? "One account per Gmail address." : "Choose how you're signing in.";
    $("#row-name").hidden = !reg;
    $("#row-code").hidden = !(reg && auth.role === "admin");
    $("#pass-hint").hidden = !reg;
    $("#pass-label").textContent = reg ? "Create an EpiNexus password" : "EpiNexus password";
    $("#f-pass").autocomplete = reg ? "new-password" : "current-password";
    $("#auth-submit").textContent = reg ? (auth.role === "admin" ? "Create admin account" : "Create account") : (auth.role === "admin" ? "Sign in as admin" : "Sign in");
    $("#switch-text").textContent = reg ? "Already have an account?" : "New to EpiNexus?";
    $("#switch-mode").textContent = reg ? "Sign in" : "Create an account";
  }
  document.querySelector(".role-pick").addEventListener("click", (e) => { const b = e.target.closest("button[data-role]"); if (b) setRole(b.dataset.role); });
  $("#switch-mode").onclick = () => setMode(auth.mode === "login" ? "register" : "login");
  $("#show-pass").onclick = () => { const i = $("#f-pass"); const show = i.type === "password"; i.type = show ? "text" : "password"; $("#show-pass").textContent = show ? "Hide" : "Show"; };

  function showAuthError(msg, field) {
    const el = $("#auth-error"); el.textContent = msg; el.hidden = false;
    document.querySelectorAll("#auth-form input").forEach((i) => i.removeAttribute("aria-invalid"));
    const map = { email: "#f-email", password: "#f-pass", admin_code: "#f-code" };
    if (map[field]) { $(map[field]).setAttribute("aria-invalid", "true"); $(map[field]).focus(); }
  }

  $("#auth-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("#auth-submit"); btn.disabled = true;
    const body = { email: $("#f-email").value, password: $("#f-pass").value, role: auth.role };
    if (auth.mode === "register") { body.name = $("#f-name").value; body.admin_code = $("#f-code").value; }
    try {
      const r = await api(auth.mode === "register" ? "/api/auth/register" : "/api/auth/login", { method: "POST", body });
      $("#f-pass").value = ""; enterApp(r.user);
      if (auth.mode === "register") toast("Account created. Welcome to EpiNexus.");
    } catch (err) { showAuthError(err.message, err.field); }
    finally { btn.disabled = false; }
  });

  async function setupGoogle() {
    let cfg; try { cfg = await api("/api/auth/config"); } catch (_) { return; }
    if (!cfg.google_client_id) return;
    const s = document.createElement("script"); s.src = "https://accounts.google.com/gsi/client"; s.async = true;
    s.onload = () => {
      /* global google */
      google.accounts.id.initialize({ client_id: cfg.google_client_id, callback: async (resp) => {
        try {
          const r = await api("/api/auth/google", { method: "POST", body: { credential: resp.credential, role: auth.role, admin_code: $("#f-code").value } });
          enterApp(r.user);
        } catch (err) {
          if (err.field === "admin_code") { setMode("register"); }
          showAuthError(err.message, err.field);
        }
      } });
      google.accounts.id.renderButton($("#google-btn"), { theme: "outline", size: "large", shape: "pill", text: "continue_with", width: 360 });
      $("#google-wrap").hidden = false;
    };
    document.head.appendChild(s);
  }

  function enterApp(user) {
    auth.user = user;
    const isAdmin = user.role === "admin";
    $("#auth-view").hidden = true; $("#appbar").hidden = false;
    $("#chat-view").hidden = isAdmin; $("#admin-view").hidden = !isAdmin;
    $("#who-name").textContent = user.name || user.email;
    $("#who-role").textContent = ROLE_LABEL[user.role] || user.role;
    $("#avatar").textContent = (user.name || user.email || "?").trim().charAt(0).toUpperCase();
    $("#sub").textContent = isAdmin ? "Food safety officer console" : "Report a food problem";
    document.title = isAdmin ? "EpiNexus · Admin" : "EpiNexus";
    if (isAdmin) openTab(currentTab);
    else if (!thread.children.length) addMsg("bot", `Hello${user.name ? " " + esc(user.name.split(" ")[0]) : ""}, how can I help you? If something you ate made you or someone else unwell, tell me where you ate, what you had and how you're feeling.`);
    loadMeta();
  }
  function leaveApp(message) {
    auth.user = null;
    $("#auth-view").hidden = false; $("#appbar").hidden = true; $("#chat-view").hidden = true; $("#admin-view").hidden = true;
    $("#node-sheet").hidden = true; thread.innerHTML = ""; chat.missing = null;
    document.title = "EpiNexus";
    if (message) showAuthError(message); else $("#auth-error").hidden = true;
  }
  $("#btn-logout").onclick = async () => { try { await api("/api/auth/logout", { method: "POST" }); } catch (_) {} leaveApp(); };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#node-sheet").hidden = true; });

  /* ================================================= admin tabs */
  let currentTab = "overview";
  $("#tabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-tab]"); if (b) openTab(b.dataset.tab); });
  function openTab(name) {
    currentTab = name;
    document.querySelectorAll("#tabs button").forEach((b) => (b.dataset.tab === name ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current")));
    ["overview", "graph", "complaints", "edges"].forEach((t) => ($("#tab-" + t).hidden = t !== name));
    ({ overview: renderOverview, graph: renderGraph, complaints: renderComplaints, edges: renderEdges })[name]().catch(handleAdminError);
  }
  function handleAdminError(e) {
    if (e.status === 401 || e.status === 403) { leaveApp("Your session ended. Sign in again."); return; }
    toast(e.message);
  }

  /* ---------- overview ---------- */
  async function renderOverview() {
    const d = await api("/api/admin/overview");
    const top = d.combined[0];
    const ml = d.most_likely;
    const maxP = top ? top.probability : 1;
    const path = ml ? [ml, ...ml.supplies_from] : [];
    $("#tab-overview").innerHTML = `
      <div class="kpis">
        <div class="kpi hl"><div class="eyebrow">Complaints · 24 h</div><div class="v">${d.complaints_24h}</div><div class="d">Cleared automatically after 24 hours</div></div>
        <div class="kpi"><div class="eyebrow">Top probability</div><div class="v">${top ? pct(top.probability) : "–"}</div><div class="d">Normalised across ${d.combined.length} candidate nodes</div></div>
        <div class="kpi"><div class="eyebrow">Model</div><div class="v" style="font-size:20px;padding-top:4px">${d.model.trained ? "HAN loaded" : "Not trained"}</div><div class="d mono">${esc(d.model.checkpoint)}</div></div>
      </div>
      <div class="grid-2">
        <div class="card">
          <div class="card-h"><h2>Most likely problem</h2></div>
          <div class="card-b">
            ${ml ? `<div class="problem">
              <div class="head">
                <div>
                  <span class="eyebrow">${esc(TYPE[ml.type] || ml.type)} · ${esc(ml.location || "")}</span>
                  <h3>${esc(ml.name)}</h3>
                  <span class="mono muted" style="font-size:12px">${esc(ml.registration_id || "")}</span>
                </div>
                <div class="big" style="color:${riskColor(1)}">${pct(ml.probability)}</div>
              </div>
              <div class="chiprow">
                <span class="pill p-accent">Ranked first in ${ml.complaints_ranked_first} of ${d.complaints_24h} complaints</span>
                ${ml.violation_flag > 0.02 ? `<span class="pill p-flag">Violation flag ${ml.violation_flag.toFixed(2)}</span>` : ""}
                ${ml.inspection?.improvement_notice ? `<span class="pill p-crit">Improvement notice</span>` : ""}
              </div>
              ${path.length > 1 ? `<div class="sec"><span class="eyebrow">Supply path</span><div class="path">${path.map((n, i) => `${i ? '<span class="arrow">→</span>' : ""}<span>${esc(n.name)}</span>`).join("")}</div></div>` : ""}
              ${ml.serves_restaurants?.length ? `<div class="sec"><span class="eyebrow">Supplies these restaurants</span><div class="chiprow">${ml.serves_restaurants.map((r) => `<span class="pill p-mute">${esc(r.name)}</span>`).join("")}</div></div>` : ""}
              <button class="btn small" data-node="${esc(ml.id)}" style="justify-self:start">Open node details</button>
            </div>` : `<p class="empty">No complaints in the last 24 hours yet. File one from the chatbot to see a result.</p>`}
          </div>
        </div>
        <div class="card">
          <div class="card-h"><h2>Aggregated result</h2><span class="muted" style="font-size:12.5px">All complaints, normalised</span></div>
          <div class="card-b">
            ${d.combined.length ? `<ol class="rank">${d.combined.map((r, i) => `<li><button data-node="${esc(r.id)}">
              <span class="n">${i + 1}</span>
              <span><span class="name">${esc(r.name)}</span> <span class="meta">${esc(TYPE[r.type] || r.type)}</span>
                <div class="bar"><i style="width:${(r.probability / maxP) * 100}%;background:${riskColor(r.probability / maxP)}"></i></div></span>
              <span class="mono">${pct(r.probability)}</span></button></li>`).join("")}</ol>` : `<p class="empty">Nothing to aggregate yet.</p>`}
            <p class="hint">Each complaint's softmax map is averaged over the last 24 hours, corrected for node degree, then normalised so the values sum to 100%.</p>
            ${d.complaints_24h ? `<button class="btn small danger" id="clear-complaints" style="justify-self:start">Clear complaint history</button>` : ""}
          </div>
        </div>
      </div>`;
    const clr = $("#clear-complaints");
    if (clr) clr.onclick = async () => {
      if (clr.dataset.confirm !== "1") { clr.dataset.confirm = "1"; clr.textContent = "Tap again to clear"; return; }
      await api("/api/admin/clear-complaints", { method: "POST" }); toast("Complaint history cleared"); renderOverview().catch(handleAdminError);
    };
  }
  document.addEventListener("click", (e) => { const b = e.target.closest("[data-node]"); if (b && !$("#admin-view").hidden) openNode(b.dataset.node); });

  /* ---------- graph ---------- */
  const COLS = { ingredient: 0, dish: 1, restaurant: 2, distributor: 3, farm: 4 };
  const COL_TITLE = ["Ingredients", "Dishes", "Restaurants", "Distributors", "Farms"];
  async function renderGraph() {
    const g = await api("/api/admin/graph");
    const W = 1000, colX = [80, 270, 480, 700, 900];
    const byCol = [[], [], [], [], []];
    g.nodes.forEach((n) => { if (n.type in COLS) byCol[COLS[n.type]].push(n); });
    const maxRows = Math.max(...byCol.map((c) => c.length), 1);
    const H = 90 + maxRows * 120;
    const pos = {};
    byCol.forEach((col, ci) => { const step = (H - 110) / Math.max(1, col.length); col.forEach((n, i) => (pos[n.id] = { x: colX[ci], y: 80 + step * (i + 0.5) })); });
    const maxP = Math.max(...g.nodes.map((n) => n.probability || 0), 1e-9);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Supply graph">`;
    COL_TITLE.forEach((t, i) => (s += `<text class="colh" x="${colX[i]}" y="34" text-anchor="middle">${t}</text>`));
    for (const e of g.edges) {
      const a = pos[e.source], b = pos[e.target]; if (!a || !b) continue;
      let d;
      if (Math.abs(a.x - b.x) < 1) { const bx = a.x + 70; d = `M${a.x},${a.y} C${bx},${a.y} ${bx},${b.y} ${b.x},${b.y}`; }
      else { const mx = (a.x + b.x) / 2; d = `M${a.x},${a.y} C${mx},${a.y} ${mx},${b.y} ${b.x},${b.y}`; }
      const supply = e.relation === "buys_from";
      const stroke = supply ? (e.verified ? "var(--ink)" : "var(--muted)") : "var(--edge)";
      const w = supply ? (e.verified ? 2 : 1.6) : 1.3;
      const tip = `${e.source_name} ${e.relation.replace("_", " ")} ${e.target_name}${supply ? (e.verified ? ` · verified ${e.invoice_id || ""}` : ` · inferred, P = ${e.probability}`) : ""}`;
      s += `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${w}" stroke-dasharray="${e.verified ? "" : "5 4"}" opacity="${supply ? 0.9 : 0.8}"><title>${esc(tip)}</title></path>`;
    }
    for (const n of g.nodes) {
      const p = pos[n.id]; if (!p) continue;
      const rel = n.candidate ? (n.probability || 0) / maxP : 0;
      const r = n.candidate ? 12 + rel * 10 : 9;
      const fill = n.candidate ? riskColor(rel) : "var(--surface-2)";
      const flag = n.violation_flag || 0, rr = r + 5, circ = 2 * Math.PI * rr;
      s += `<g class="node" data-node="${esc(n.id)}" transform="translate(${p.x},${p.y})" tabindex="0" role="button" aria-label="${esc(n.name)}">`;
      s += `<title>${esc(n.name)}${n.candidate ? ` · P ${pct(n.probability)}` : ""}${flag > 0.02 ? ` · flag ${flag.toFixed(2)}` : ""}</title>`;
      if (flag > 0.02) {
        s += `<circle r="${rr}" fill="none" stroke="var(--flag-soft)" stroke-width="3.5"/>`;
        s += `<circle r="${rr}" fill="none" stroke="var(--flag)" stroke-width="3.5" stroke-linecap="round" stroke-dasharray="${(flag * circ).toFixed(1)} ${circ.toFixed(1)}" transform="rotate(-90)"/>`;
      }
      s += `<circle class="core" r="${r.toFixed(1)}" fill="${fill}" stroke="${n.candidate ? "var(--surface)" : "var(--line)"}" stroke-width="1.5"/>`;
      s += `<text class="lbl" y="${rr + 18}" text-anchor="middle">${esc(n.name)}</text>`;
      if (n.candidate) s += `<text class="lbl2" y="${rr + 33}" text-anchor="middle">${pct(n.probability)}${n.tier != null ? " · " + TIER[n.tier] : ""}</text>`;
      s += `</g>`;
    }
    s += "</svg>";
    $("#graph").innerHTML = s;
    $(".sw.scale").style.background = `linear-gradient(90deg,${[0, 0.2, 0.35, 0.5, 0.65, 0.8, 1].map(riskColor).join(",")})`;
  }
  $("#graph").addEventListener("keydown", (e) => { const g = e.target.closest(".node"); if (g && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); openNode(g.dataset.node); } });

  /* ---------- node drawer ---------- */
  const nodeSheet = $("#node-sheet");
  nodeSheet.addEventListener("click", (e) => { if (e.target === nodeSheet || e.target.closest("[data-close]")) nodeSheet.hidden = true; });
  async function openNode(id) {
    let d;
    try { d = await api("/api/admin/node/" + encodeURIComponent(id)); } catch (e) { handleAdminError(e); return; }
    const n = d.node, ins = n.inspection;
    const edgeRow = (e, sub, otherName) => `<div class="erow"><div><div class="t">${esc(otherName)}</div><div class="s">${esc(sub)}</div></div>
      ${e.relation === "buys_from" ? (e.verified ? `<span class="pill p-accent">${esc(e.invoice_id || "Verified")}</span>` : `<span class="pill p-flag">Inferred · P ${e.probability.toFixed(2)}</span>`) : ""}</div>`;
    const supplies = d.outgoing.filter((e) => e.relation === "buys_from");
    const buyers = d.incoming.filter((e) => e.relation === "buys_from");
    const other = [...d.outgoing.filter((e) => e.relation !== "buys_from"), ...d.incoming.filter((e) => e.relation !== "buys_from")];
    $("#node-drawer").innerHTML = `
      <div class="sheet-h"><div><span class="eyebrow">${esc(TYPE[n.type] || n.type)}${n.location ? " · " + esc(n.location) : ""}</span><h2>${esc(n.name)}</h2></div>
        <button type="button" class="icon-btn" data-close aria-label="Close">✕</button></div>
      <dl class="kv">
        <dt>Node ID</dt><dd class="mono">${esc(n.id)}</dd>
        ${n.registration_id ? `<dt>Licence</dt><dd class="mono">${esc(n.registration_id)}</dd>` : ""}
        ${n.tier != null ? `<dt>Registration tier</dt><dd>${TIER[n.tier] || n.tier}</dd>` : ""}
      </dl>
      ${n.probability != null ? `<div class="sec"><span class="eyebrow">Combined probability</span><div class="big-prob">${pct(n.probability)}</div></div>` : ""}
      <div class="sec"><span class="eyebrow">Violation flag</span>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap"><span class="pill p-flag">${(n.violation_flag || 0).toFixed(2)}</span>
        ${ins ? `<span class="pill ${ins.grade === "A" ? "p-ok" : ins.grade === "B" ? "p-warn" : "p-crit"}">Grade ${esc(ins.grade)}</span><span class="muted" style="font-size:13px">Inspected ${esc(ins.date)}</span>` : `<span class="muted" style="font-size:13px">No inspection record</span>`}</div>
        ${ins && ins.non_compliance_items?.length ? `<div class="chiprow">${ins.non_compliance_items.map((x) => `<span class="pill p-crit">${esc(x)}</span>`).join("")}</div>` : ""}
        ${ins?.improvement_notice ? `<p class="hint">Improvement notice issued.</p>` : ""}
        <p class="hint">Decays with time since inspection: α(100 − score)·e^(−λt) plus live non-compliance items.</p>
      </div>
      ${supplies.length ? `<div class="sec"><span class="eyebrow">Buys from</span>${supplies.map((e) => edgeRow(e, "Supplier", e.target_name)).join("")}</div>` : ""}
      ${buyers.length ? `<div class="sec"><span class="eyebrow">Sells to</span>${buyers.map((e) => edgeRow(e, "Buyer", e.source_name)).join("")}</div>` : ""}
      ${other.length ? `<div class="sec"><span class="eyebrow">Menu and ingredient links</span>${other.map((e) => edgeRow(e, e.relation.replace("_", " "), e.source === n.id ? e.target_name : e.source_name)).join("")}</div>` : ""}
      ${n.probability != null ? `<div class="sec"><span class="eyebrow">Complaints involving this node (24 h)</span>
        ${d.complaints.length ? d.complaints.map((c) => `<div class="erow"><div><div class="t">${esc(c.complaint.restaurant_name || "Unknown")} · ${esc(c.complaint.dish || "")}</div><div class="s">${esc(timeAgo(c.timestamp))} · ranked #${c.rank}</div></div><span class="mono">${pct(c.probability)}</span></div>`).join("") : `<p class="hint">None yet.</p>`}</div>` : ""}`;
    nodeSheet.hidden = false;
  }

  /* ---------- complaints ---------- */
  async function renderComplaints() {
    const d = await api("/api/admin/complaints");
    $("#tab-complaints").innerHTML = `<div class="card">
      <div class="card-h"><h2>Complaints</h2><span class="muted" style="font-size:12.5px">${d.complaints.length} in the last 24 hours, newest first</span></div>
      <div class="clist">${d.complaints.length ? d.complaints.map((r) => {
        const c = r.complaint || {}; const t = r.top_sources[0];
        return `<div class="citem">
          <div class="top">${sevPill(c.severity)}${(c.inferred_ingredients || []).some((i) => /paneer|milk|curd|cheese/i.test(i.name)) ? '<span class="pill p-warn">Dairy</span>' : ""}
            <span class="time">${esc(fmtTime(r.timestamp))} · ${esc(timeAgo(r.timestamp))}</span></div>
          <div class="rest">${esc(c.restaurant_name || "Unknown restaurant")} <span class="muted" style="font-weight:400">· ${esc(c.location || "")}</span></div>
          <div style="font-size:14px">${esc(c.dish || "Unknown dish")} → ${esc((c.symptoms || []).join(", ") || "no symptoms listed")}</div>
          ${t ? `<div class="chiprow"><span class="pill p-accent">Model's top source: ${esc(t.name)} · ${pct(t.probability)}</span></div>` : ""}
          <details class="json"><summary>Complaint JSON</summary><pre>${esc(JSON.stringify(c, null, 2))}</pre></details>
        </div>`; }).join("") : `<p class="empty">No complaints in the last 24 hours.</p>`}</div></div>`;
  }

  /* ---------- verified edges ---------- */
  async function renderEdges() {
    const g = await api("/api/admin/graph");
    const nodes = Object.fromEntries(g.nodes.map((n) => [n.id, n]));
    const buyers = g.nodes.filter((n) => n.type === "restaurant" || n.type === "distributor");
    const suppliers = g.nodes.filter((n) => n.type === "distributor" || n.type === "farm");
    const supply = g.edges.filter((e) => e.relation === "buys_from");
    const opt = (list) => list.map((n) => `<option value="${esc(n.id)}">${esc(n.name)} (${esc(TYPE[n.type])})</option>`).join("");
    $("#tab-edges").innerHTML = `
      <div class="card">
        <div class="card-h"><h2>Add a verified edge</h2><span class="muted" style="font-size:12.5px">From a B2B invoice</span></div>
        <form class="card-b" id="edge-form">
          <div class="form-grid">
            <label for="e-src">Buyer<select id="e-src">${opt(buyers)}</select></label>
            <label for="e-sup">Supplier<select id="e-sup">${opt(suppliers)}</select></label>
            <label for="e-lic">Supplier licence number<input id="e-lic" class="mono" placeholder="FSSAI-D-2001"></label>
            <label for="e-inv">Invoice ID<input id="e-inv" class="mono" placeholder="INV-006"></label>
          </div>
          <p class="form-error" id="edge-error" hidden></p>
          <button class="btn primary" type="submit" style="justify-self:start">Add verified edge to model</button>
          <p class="hint">The licence must match the supplier's registration ID. Verified edges are saved to verified_edges.json and used by every later prediction.</p>
        </form>
      </div>
      <div class="grid-2">
        <div class="card"><div class="card-h"><h2>Inferred links</h2><span class="muted" style="font-size:12.5px">No invoice yet</span></div>
          <div class="card-b">${supply.filter((e) => !e.verified).map((e) => `<div class="erow"><div><div class="t">${esc(e.source_name)} → ${esc(e.target_name)}</div><div class="s">Tier-aware prior · P ${e.probability.toFixed(2)}</div></div>
            <button class="btn small" data-verify="${esc(e.source)}|${esc(e.target)}">Verify</button></div>`).join("") || `<p class="hint">Every supply link is backed by an invoice.</p>`}</div></div>
        <div class="card"><div class="card-h"><h2>Verified supply edges</h2></div>
          <div class="card-b">${supply.filter((e) => e.verified).map((e) => `<div class="erow"><div><div class="t">${esc(e.source_name)} → ${esc(e.target_name)}</div><div class="s mono">${esc(e.supplier_licence || "")}</div></div><span class="pill p-accent">${esc(e.invoice_id || "Verified")}</span></div>`).join("")}</div></div>
      </div>`;
    const sup = $("#e-sup"), lic = $("#e-lic");
    const fillLic = () => (lic.value = nodes[sup.value]?.registration_id || "");
    sup.addEventListener("change", fillLic); fillLic();
    $("#tab-edges").onclick = (e) => {
      const b = e.target.closest("[data-verify]"); if (!b) return;
      const [s, t] = b.dataset.verify.split("|"); $("#e-src").value = s; sup.value = t; fillLic(); $("#e-inv").focus();
    };
    $("#edge-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const err = $("#edge-error"); err.hidden = true;
      try {
        const r = await api("/api/admin/edges", { method: "POST", body: { source_id: $("#e-src").value, supplier_id: sup.value, supplier_licence: lic.value, invoice_id: $("#e-inv").value } });
        toast(`Added ${r.edge.source_name} → ${r.edge.target_name}`); renderEdges().catch(handleAdminError);
      } catch (x) { if (x.status === 401) return handleAdminError(x); err.textContent = x.message; err.hidden = false; }
    });
  }

  /* ================================================= boot */
  syncAuthForm();
  setupGoogle();
  api("/api/auth/me").then((r) => (r.user ? enterApp(r.user) : null)).catch(() => {});
})();
