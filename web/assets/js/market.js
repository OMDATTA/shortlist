// Market view: skill demand, salaries, trends (Chart.js UMD loaded globally).
const $ = s => document.querySelector(s);
const C = ["#6a46d4", "#b7a4ee", "#c8963a", "#7d9a73", "#c27a8c", "#6b7891"];
const k$ = v => (v == null ? "–" : "$" + Math.round(v / 1000) + "k");
const pc = v => Math.round(v * 100) + "%";
let done = false;
const charts = {};

function draw(id, cfg) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart($("#" + id), cfg);
}
function base(extra = {}) {
  const css = getComputedStyle(document.documentElement);
  Chart.defaults.font.family = css.getPropertyValue("--font-body") || "system-ui";
  Chart.defaults.color = css.getPropertyValue("--color-text-muted");
  Chart.defaults.borderColor = css.getPropertyValue("--color-divider");
  return { responsive: true, maintainAspectRatio: false, animation: { duration: 300 }, plugins: { legend: { display: false } }, ...extra };
}
const opts = (sel, names, val) => { $(sel).innerHTML = names.map(n => `<option>${n}</option>`).join(""); if (val && names.includes(val)) $(sel).value = val; };

function ensureChart() {
  if (window.Chart) return Promise.resolve();
  return new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = new URL("../../vendor/chartjs/chart.umd.min.js", import.meta.url).href;
    s.onload = res; s.onerror = () => rej(new Error("the chart library failed to load"));
    document.head.appendChild(s);
  });
}

export async function renderMarket(state, getJSON) {
  if (done) return;
  done = true;
  try {
    await ensureChart();
    if (!state.market) state.market = await getJSON("market.json");
  } catch (e) { done = false; $("#mk-kpis").innerHTML = `<p class="err">Market data could not load: ${String(e.message).replace(/[<>&]/g, "")}. Refresh to try again.</p>`; return; }
  window.addEventListener("themechange",()=>{base();for(const chart of Object.values(charts))chart.update("none")});
  const network=(state.core || await getJSON("core.json")).cooc;
  const list=$("#related");
  for(const skill of Object.keys(network).sort()){
    const el=document.createElement("option");el.textContent=skill;list.append(el);
  }
  list.value="Python";
  list.onchange=()=>{
    const neighbors=$("#neighbors");neighbors.replaceChildren();
    for(const [skill,lift] of [...(network[list.value]||[])].sort((a,b)=>b[1]-a[1]).slice(0,10)){
      const button=document.createElement("button");button.className="chip";button.textContent=skill+" · "+lift.toFixed(2)+"×";
      button.disabled=!network[skill];button.onclick=()=>{list.value=skill;list.onchange();list.focus()};neighbors.append(button);
    }
  };
  list.onchange();
  const m = state.market, S = m.sources;
  const total = S.linkedin_2023.n + S.data_jobs_2023.n + S.tech_2026.n;
  $("#mk-n").textContent = total.toLocaleString();
  $("#mk-kpis").innerHTML = [
    [S.tech_2026.n.toLocaleString(), "2026 tech postings", `${S.tech_2026.with_usd_salary.toLocaleString()} with USD salary`],
    [S.data_jobs_2023.n.toLocaleString(), "2023 data-job postings", `${S.data_jobs_2023.with_salary.toLocaleString()} with salary`],
    [S.linkedin_2023.n.toLocaleString(), "LinkedIn 2023 postings", `${S.linkedin_2023.n_role_mapped.toLocaleString()} mapped to 30 roles`],
    [m.roles.length, "role profiles", "skills, salaries and embeddings"],
  ].map(([v, l, d]) => `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div><div class="d">${d}</div></div>`).join("");

  // --- top skills
  const drawSkills = () => {
    const src = $("#mk-source").value, pool = src === "tech" ? m.skills_tech : m.skills_li;
    const names = Object.keys(pool).filter(r => pool[r].length).sort();
    const cur = $("#mk-role").value || "Data Scientist";
    opts("#mk-role", names, names.includes(cur) ? cur : names[0]);
    const role = $("#mk-role").value, rows = pool[role];
    const n = src === "tech" ? m.roles.find(r => r.name === role)?.n.tech_2026 : m.roles.find(r => r.name === role)?.n.linkedin_2023;
    $("#mk-role-sub").textContent = `Share of ${n ? n.toLocaleString() + " " : ""}${role} postings that mention each skill.`;
    draw("ch-skills", { type: "bar", data: { labels: rows.map(r => r[0]), datasets: [{ data: rows.map(r => r[1]), backgroundColor: C[0], borderRadius: 4, maxBarThickness: 22 }] },
      options: base({ indexAxis: "y", scales: { x: { min: 0, max: 1, ticks: { callback: pc } }, y: { grid: { display: false } } }, plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => pc(c.raw) + " of postings" } } } }) });
  };
  drawSkills();

  // --- salary by level
  const LV = ["Entry", "Mid", "Senior", "Lead / Principal", "Manager", "Director+"];
  const drawLevel = () => {
    let role = m.roles.find(r => r.name === $("#mk-role").value);
    if (!role || !Object.keys(role.salary_by_level || {}).length) role = m.roles.find(r => r.name === "Data Scientist");
    const lv = LV.filter(l => role.salary_by_level[l]).concat(Object.keys(role.salary_by_level).filter(l => !LV.includes(l)));
    const d = lv.map(l => role.salary_by_level[l]);
    $("#mk-sal-sub").textContent = `${role.name}: median and interquartile range, USD per year (2026 snapshot).`;
    draw("ch-level", { type: "bar", data: { labels: lv, datasets: [
      { label: "25th–75th percentile", data: d.map(x => [x.p25, x.p75]), backgroundColor: "rgba(183,164,238,0.55)", borderRadius: 4, maxBarThickness: 46, grouped: false },
      { label: "Median", type: "line", data: d.map(x => x.median), borderColor: C[0], backgroundColor: C[0], showLine: false, pointRadius: 6, pointStyle: "rectRot" },
    ] }, options: base({ scales: { y: { ticks: { callback: k$ } }, x: { grid: { display: false } } }, plugins: { legend: { display: true, position: "bottom" }, tooltip: { callbacks: { label: c => Array.isArray(c.raw) ? `${k$(c.raw[0])}–${k$(c.raw[1])}` : "Median " + k$(c.raw) } } } }) });
  };
  drawLevel();
  $("#mk-source").addEventListener("change", drawSkills);
  $("#mk-role").addEventListener("change", () => { drawSkills(); drawLevel(); });

  // --- median salary by role
  const sal = m.roles.filter(r => r.salary_2026?.median && r.salary_2026.n >= 30).sort((a, b) => b.salary_2026.median - a.salary_2026.median);
  draw("ch-salary", { type: "bar", data: { labels: sal.map(r => r.name), datasets: [
    { label: "2026 snapshot", data: sal.map(r => r.salary_2026.median), backgroundColor: C[0], borderRadius: 3, maxBarThickness: 12 },
    { label: "LinkedIn 2023", data: sal.map(r => r.salary_2023?.n >= 15 ? r.salary_2023.median : null), backgroundColor: C[2], borderRadius: 3, maxBarThickness: 12 },
  ] }, options: base({ indexAxis: "y", scales: { x: { ticks: { callback: k$ } }, y: { grid: { display: false }, ticks: { autoSkip: false, font: { size: 11 } } } }, plugins: { legend: { display: true, position: "bottom" }, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${k$(c.raw)}` } } } }) });

  // --- trend
  const t = m.trend, keep = ["Python", "SQL", "AWS", "Azure", "Tableau", "Power BI", "Spark", "Snowflake"];
  draw("ch-trend", { type: "line", data: { labels: t.months, datasets: keep.filter(k => t.series[k]).map((k, i) => ({ label: k, data: t.series[k], borderColor: [...C, "#a0607a", "#4f7a8a"][i], backgroundColor: "transparent", tension: 0.3, pointRadius: 0, borderWidth: 2 })) },
    options: base({ interaction: { mode: "index", intersect: false }, scales: { y: { ticks: { callback: pc } }, x: { grid: { display: false } } }, plugins: { legend: { display: true, position: "bottom", labels: { boxWidth: 12 } }, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${pc(c.raw)}` } } } }) });

  // --- premium
  const premRoles = Object.keys(m.premium).filter(r => m.premium[r].skills.length >= 3);
  opts("#mk-prem-role", premRoles, "Data Scientist");
  const drawPrem = () => {
    const p = m.premium[$("#mk-prem-role").value];
    const rows = p.skills.slice().sort((a, b) => b.premium - a.premium).slice(0, 12);
    draw("ch-premium", { type: "bar", data: { labels: rows.map(r => r.skill), datasets: [{ data: rows.map(r => r.premium), backgroundColor: rows.map(r => (r.premium >= 0 ? C[0] : C[4])), borderRadius: 4, maxBarThickness: 18 }] },
      options: base({ indexAxis: "y", scales: { x: { ticks: { callback: v => (v >= 0 ? "+" : "−") + k$(Math.abs(v)) } }, y: { grid: { display: false } } }, plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => `${c.raw >= 0 ? "+" : "−"}${k$(Math.abs(c.raw))} vs base median ${k$(p.base_median)} (n=${rows[c.dataIndex].n})` } } } }) });
  };
  $("#mk-prem-role").addEventListener("change", drawPrem); drawPrem();

  // --- compare
  opts("#mk-cmp-role", Object.keys(m.compare), "Data Analyst");
  const drawCmp = () => {
    const rows = m.compare[$("#mk-cmp-role").value].slice(0, 12);
    draw("ch-compare", { type: "bar", data: { labels: rows.map(r => r.skill), datasets: [
      { label: "2023", data: rows.map(r => r.share_2023), backgroundColor: C[1], borderRadius: 3, maxBarThickness: 12 },
      { label: "2026", data: rows.map(r => r.share_2026), backgroundColor: C[0], borderRadius: 3, maxBarThickness: 12 },
    ] }, options: base({ indexAxis: "y", scales: { x: { ticks: { callback: pc } }, y: { grid: { display: false } } }, plugins: { legend: { display: true, position: "bottom" }, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${pc(c.raw)}` } } } }) });
  };
  $("#mk-cmp-role").addEventListener("change", drawCmp); drawCmp();

  // --- LLM share
  const llm = m.roles.filter(r => r.llm_share != null && r.n.tech_2026 >= 100).sort((a, b) => b.llm_share - a.llm_share);
  draw("ch-llm", { type: "bar", data: { labels: llm.map(r => r.name), datasets: [{ data: llm.map(r => r.llm_share), backgroundColor: llm.map((_, i) => (i < 5 ? C[0] : C[1])), borderRadius: 4, maxBarThickness: 16 }] },
    options: base({ indexAxis: "y", scales: { x: { ticks: { callback: pc } }, y: { grid: { display: false }, ticks: { autoSkip: false, font: { size: 11 } } } }, plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => pc(c.raw) + " of postings" } } } }) });
}
