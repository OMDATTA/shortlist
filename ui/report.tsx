import { createRoot, Root } from "react-dom/client";
import { useState } from "react";
type Row = {
  skill: string;
  priority: string;
  years: number;
  label: string;
  line: string;
  quote: string;
};
type Comparison = {
  rows: Row[];
  matched: number;
  shown: number;
  coverage: number | null;
  sufficient: boolean;
};
type Report = Comparison & {
  person: string;
  job: string;
  at: string;
  model: string;
  score: number | null;
  path: { s: string; h: number; pre: boolean }[];
  years: number;
  track: string;
  compare: (r: string, j: string) => Comparison;
  upload: (f: File) => Promise<string>;
};
function save(name: string, body: string, type = "text/plain") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([body], { type }));
  a.download = "shortlist-" + name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
}
function csv(name: string, rows: (string | number | null)[][]) {
  save(
    name + ".csv",
    rows
      .map((row) =>
        row
          .map((cell) => {
            let text = String(cell ?? "");
            if (/^\s*[=+\-@]/.test(text)) text = "'" + text;
            return '"' + text.replaceAll('"', '""') + '"';
          })
          .join(","),
      )
      .join("\r\n"),
    "text/csv",
  );
}
function Explore({ data: d }: { data: Report }) {
  const [draft, setDraft] = useState(""),
    [posts, setPosts] = useState(""),
    [error, setError] = useState("");
  const [jobs, setJobs] = useState<(Comparison & { title: string })[]>([]);
  const [query, setQuery] = useState(""),
    [sort, setSort] = useState("coverage");
  const other = draft.trim() ? d.compare(draft, d.job) : null;
  const visible = jobs
    .filter((j) => j.title.toLowerCase().includes(query.toLowerCase()))
    .sort((a, b) =>
      sort === "title"
        ? a.title.localeCompare(b.title)
        : (b.coverage ?? -1) - (a.coverage ?? -1),
    );
  async function read(files: FileList | null) {
    if (!files?.length) return;
    try {
      const list = Array.from(files);
      if (list.length > 10 || list.some((f) => f.size > 10485760))
        throw Error("Choose up to ten files of 10 MB each.");
      const text = (await Promise.all(list.map(d.upload))).join("\n---\n");
      if (text.length > 60000)
        throw Error("Reduce the total to 60,000 characters.");
      setPosts(text);
      setJobs([]);
      setError("");
    } catch (e) {
      setError(String(e));
      setJobs([]);
      setPosts("");
    }
  }
  return (
    <div className="grid-2">
      <div>
        <h3>Compare a second draft</h3>
        <p>
          Use the same target. Only include experience you can substantiate.
        </p>
        <textarea
          aria-label="Second draft"
          maxLength={60000}
          value={draft}
          placeholder="Paste revised résumé"
          onChange={(e) => setDraft(e.target.value)}
        />
        {other && (
          <>
            <p>
              Evidence index &nbsp;{" "}
              <b>
                {d.coverage} → {other.coverage}
              </b>{" "}
              / 100
            </p>
            <p>
              Demonstrated &nbsp; {d.shown} → {other.shown}
            </p>
            {other.rows.map(
              (r, i) =>
                r.label !== d.rows[i].label && (
                  <p key={r.skill}>
                    {r.skill} · {d.rows[i].label} → {r.label}
                  </p>
                ),
            )}
          </>
        )}
      </div>
      <div>
        <h3>Rank job descriptions</h3>
        <p>
          Paste up to ten postings separated by a line containing --- or select
          files.
        </p>
        <input
          type="file"
          multiple
          accept=".pdf,.docx,.md,.txt"
          aria-label="Upload job descriptions"
          onChange={(e) => read(e.target.files)}
        />
        <textarea
          aria-label="Additional jobs"
          maxLength={60000}
          placeholder="Job title on the first line"
          value={posts}
          onChange={(e) => {
            setPosts(e.target.value);
            setJobs([]);
            setError("");
          }}
        />
        <button
          disabled={!posts.trim()}
          onClick={() => {
            const list = posts
              .split(/^---\s*$/m)
              .map((x) => x.trim())
              .filter(Boolean);
            if (list.length > 10) {
              setError("Limit the list to ten jobs.");
              return;
            }
            setJobs(
              list.map((x) => ({
                title: x.split("\n")[0].slice(0, 80),
                ...d.compare(d.person, x),
              })),
            );
          }}
        >
          Compare jobs
        </button>
        {error && <p role="alert">{error}</p>}
        {jobs.length > 0 && (
          <>
            <input
              type="search"
              aria-label="Filter jobs"
              placeholder="Filter by title"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <select
              aria-label="Sort jobs"
              onChange={(e) => setSort(e.target.value)}
            >
              <option value="coverage">Evidence first</option>
              <option value="title">Title</option>
            </select>
            {visible.map((j, i) => (
              <p key={i}>
                <strong>{j.title}</strong> · {j.coverage ?? "No skills found"}{" "}
                {j.rows.length > 0 && "/ 100"}
                <br />
                {j.rows
                  .filter((r) => r.label === "Missing")
                  .slice(0, 3)
                  .map((r) => r.skill)
                  .join(", ")}
              </p>
            ))}
            <button
              onClick={() =>
                csv("jobs", [
                  ["Job", "Evidence index", "Demonstrated"],
                  ...visible.map((j) => [j.title, j.coverage, j.shown]),
                ])
              }
            >
              Save job CSV
            </button>
          </>
        )}
      </div>
    </div>
  );
}
function ReportView({ data: d }: { data: Report }) {
  const [tab, setTab] = useState("Evidence"),
    [filter, setFilter] = useState("All"),
    [redact, setRedact] = useState(true);
  const [done, setDone] = useState<string[]>([]);
  const [days, setDays] = useState(60);
  const lines = d.person
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  const actions = lines.filter((s) =>
    /\b(built|developed|trained|created|delivered|led|implemented|managed|improved|wrote|designed|worked|automated)\b/i.test(
      s,
    ),
  );
  const weak =
    actions.find((s) => !/\d/.test(s)) ||
    "Choose one project or responsibility.";
  const milestones = d.path.map((step, i) => ({
    ...step,
    week: Math.ceil(((i + 1) * days) / (7 * d.path.length)),
  }));
  const rows = d.rows.filter((r) => filter === "All" || r.label === filter);
  const clean = d.rows.map(({ skill, label, priority, years }) => ({
    skill,
    label,
    priority,
    years,
  }));
  const gaps = d.rows.filter((r) => r.label !== "Demonstrated").slice(0, 4);
  return (
    <>
      <div className="reporthead">
        <div>
          <small>MATCH REPORT · {d.at}</small>
          <h2 id="r-score">
            {d.coverage ?? "—"}
            <small> / 100 &nbsp; Evidence index</small>
          </h2>
        </div>
        <div>
          <strong>{d.shown} demonstrated</strong>
          <p>
            {d.matched} of {d.rows.length} skills mentioned positively
          </p>
        </div>
        <div>
          <strong>
            {d.score === null
              ? "Model score withheld"
              : "Model similarity · " + d.score + "/100"}
          </strong>
          <p>
            {d.score === null
              ? "Needs three matches including one demonstrated skill."
              : d.model + " · experimental, not a hiring probability"}
          </p>
        </div>
      </div>
      <details>
        <summary>How to interpret these numbers</summary>
        <p>
          Required skills weigh twice as much as listed skills. Preferred skills
          weigh half. An action earns full credit, a mention half and beginner
          wording a quarter. Other states earn zero. This rule of thumb measures
          written evidence only. The separate model estimates historical pair
          similarity. Review the text for errors.
        </p>
      </details>
      <div className="tools">
        {[
          "Evidence",
          "Résumé review",
          "Compare",
          "Roadmap",
          "Interview",
          "Export",
        ].map((t) => (
          <button key={t} aria-pressed={tab === t} onClick={() => setTab(t)}>
            {t}
          </button>
        ))}
      </div>
      {tab === "Evidence" && (
        <>
          <div className="spread">
            <h3>Requirement evidence</h3>
            <select
              aria-label="Filter evidence"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            >
              {["All", ...new Set(d.rows.map((r) => r.label))].map((x) => (
                <option key={x}>{x}</option>
              ))}
            </select>
          </div>
          <p>
            Select a skill to locate its source in your résumé. Expand a row to
            check the original requirement. Edit the documents above to correct
            a misreading.
          </p>
          <div className="matrix">
            {rows.map((r) => (
              <div className="evidence" key={r.skill}>
                <div>
                  <button
                    disabled={!r.line}
                    onClick={() => {
                      const a =
                        document.querySelector<HTMLTextAreaElement>("#resume")!;
                      const i = a.value.indexOf(r.line);
                      if (i >= 0) {
                        a.focus();
                        a.setSelectionRange(i, i + r.line.length);
                        a.scrollIntoView({ block: "center" });
                      }
                    }}
                  >
                    {r.skill}
                  </button>
                  <p>
                    {r.priority} {r.years ? "· " + r.years + " yrs" : ""}
                  </p>
                </div>
                <span data-label={r.label}>{r.label}</span>
                <details>
                  <summary>{r.line || "No supporting passage"}</summary>
                  <p>Posting · {r.quote}</p>
                </details>
              </div>
            ))}
          </div>
        </>
      )}
      {tab === "Résumé review" && (
        <>
          <h3>{d.track} review</h3>
          <p>
            {d.track === "Graduate"
              ? "Lead with applied coursework, internships and a project you can explain end to end."
              : "Show scope, ownership and outcomes for each role."}
          </p>
          <p>
            Estimated professional experience · {d.years} years. Education and
            internship ranges are excluded where detected.
          </p>
          <p>
            {actions.length} action lines ·{" "}
            {actions.filter((s) => /\d/.test(s)).length} with numbers ·{" "}
            {lines.length - new Set(lines).size} repeated lines ·{" "}
            {lines.filter((s) => s.split(/\s+/).length > 35).length} long lines
          </p>
          <h3>Revise a bullet</h3>
          <blockquote>{weak}</blockquote>
          <p>
            Try “Built [deliverable] with [tool] for [audience], resulting in
            [verified outcome].” Omit any detail you cannot verify.
          </p>
        </>
      )}
      <div hidden={tab !== "Compare"}>
        <Explore data={d} />
      </div>
      {tab === "Roadmap" && (
        <>
          <h3>Learning milestones</h3>
          <p>
            Target dates are adjustable. Use the linked resources and hour
            estimates below. Progress lasts for this analysis.
          </p>
          <select
            aria-label="Plan length"
            value={days}
            onChange={(e) => setDays(+e.target.value)}
          >
            {[30, 60, 90].map((n) => (
              <option key={n} value={n}>
                {n} days
              </option>
            ))}
          </select>
          {milestones.map((x) => (
            <label key={x.s}>
              <input
                type="checkbox"
                checked={done.includes(x.s)}
                onChange={(e) =>
                  setDone(
                    e.target.checked
                      ? [...done, x.s]
                      : done.filter((v) => v !== x.s),
                  )
                }
              />{" "}
              Week {x.week} · {x.s} · {x.h}h —{" "}
              {x.pre
                ? "Complete a guided exercise"
                : "Build and document a small working example"}
            </label>
          ))}
          <button
            onClick={() =>
              csv("roadmap", [
                ["Week", "Skill", "Hours", "Complete"],
                ...milestones.map((x) => [
                  x.week,
                  x.s,
                  x.h,
                  done.includes(x.s) ? "yes" : "no",
                ]),
              ])
            }
          >
            Save plan CSV
          </button>
        </>
      )}
      {tab === "Interview" && (
        <>
          <h3>Practice questions</h3>
          {gaps.map((r) => (
            <p key={r.skill}>
              How would you get started with {r.skill} for this requirement?
              What would you test first? <em>{r.quote}</em>
            </p>
          ))}
          {d.rows
            .filter((r) => r.label === "Demonstrated")
            .slice(0, 3)
            .map((r) => (
              <p key={r.skill}>
                Explain a trade-off you made with {r.skill}. How did you verify
                the outcome?
              </p>
            ))}
          <p>
            Describe a time a teammate challenged your approach. What evidence
            changed your mind?
          </p>
        </>
      )}
      {tab === "Export" && (
        <>
          <h3>Local report</h3>
          <p>
            Source excerpts can contain personal information. Printing always
            uses the summary without excerpts.
          </p>
          <label>
            <input
              type="checkbox"
              checked={redact}
              onChange={(e) => setRedact(e.target.checked)}
            />{" "}
            Omit all source excerpts
          </label>
          <button
            onClick={() =>
              save(
                "report.json",
                JSON.stringify(
                  {
                    at: d.at,
                    model: d.model,
                    similarity: d.score,
                    evidenceIndex: d.coverage,
                    requirements: redact ? clean : d.rows,
                  },
                  null,
                  2,
                ),
                "application/json",
              )
            }
          >
            JSON
          </button>
          <button
            onClick={() =>
              csv("evidence", [
                ["Skill", "State", "Priority", "Years", "Excerpt"],
                ...d.rows.map((r) => [
                  r.skill,
                  r.label,
                  r.priority,
                  r.years,
                  redact ? "" : r.line,
                ]),
              ])
            }
          >
            CSV
          </button>
          <button onClick={() => window.print()}>Print / Save PDF</button>
        </>
      )}
      <div className="printable">
        <h2>Shortlist · Evidence report</h2>
        <p>
          {d.at} · {d.coverage}/100 · {d.shown} demonstrated · Written evidence
          only
        </p>
        {clean.map((r) => (
          <p key={r.skill}>
            {r.skill} · {r.priority} · {r.label}
          </p>
        ))}
      </div>
    </>
  );
}
let root: Root | undefined;
export function mount(el: HTMLElement, data: Report) {
  root?.unmount();
  root = createRoot(el);
  root.render(<ReportView data={data} />);
}
export function reset() {
  root?.unmount();
  root = undefined;
}
export { mountWorkspace } from "./Workspace";
