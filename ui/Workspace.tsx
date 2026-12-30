import { useState, useRef, useLayoutEffect } from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";

type Props = { onUpload: (file: File) => void; onAnalyze: () => void };
const words = (text: string) =>
  text.trim() ? text.trim().split(/\s+/).length : 0;
const limit = (n: number) => Math.min(65, Math.max(35, Math.round(n)));

function Editor({ resume = false }: { resume?: boolean }) {
  const input = useRef<HTMLTextAreaElement>(null);
  const [count, setCount] = useState(0);
  const min = resume ? 30 : 15;
  const id = resume ? "resume" : "jd";
  useLayoutEffect(() => {
    const el = input.current!;
    const update = () => setCount(words(el.value));
    el.addEventListener("input", update);
    el.addEventListener("documentchange", update);
    return () => {
      el.removeEventListener("input", update);
      el.removeEventListener("documentchange", update);
    };
  }, []);
  return (
    <div className="paper" id={resume ? undefined : "jd-pane"}>
      <textarea
        ref={input}
        id={id}
        aria-label={resume ? "Resume text" : "Job description"}
        placeholder={
          resume
            ? "Paste your résumé or drop a file here…"
            : "Start with the job title, then paste the posting…"
        }
        spellCheck={false}
      />
      <div className="paper-meta">
        {resume ? (
          <p className="hint" id="resume-hint">
            PDF, DOCX, TXT or Markdown · 10 MB max
          </p>
        ) : (
          <p className="hint">Include required and preferred skills.</p>
        )}
        <span className="wordcount" data-ready={count >= min}>
          {count ? count.toLocaleString() + " words" : min + " words minimum"}
          {count > 0 && count < min ? " · " + (min - count) + " more" : ""}
        </span>
      </div>
    </div>
  );
}

function Workspace({ onUpload, onAnalyze }: Props) {
  const [split, setSplit] = useState(50);
  const [drag, setDrag] = useState(false);
  const frame = useRef<HTMLDivElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  return (
    <div
      ref={frame}
      className="workbench"
      style={{
        gridTemplateColumns:
          "minmax(0," + split + "fr) 16px minmax(0," + (100 - split) + "fr)",
      }}
      onKeyDown={(e) => {
        if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !e.repeat) {
          e.preventDefault();
          onAnalyze();
        }
      }}
    >
      <section
        aria-labelledby="resume-heading"
        className={"document" + (drag ? " dropping" : "")}
        onDragOver={(e) => {
          if (e.dataTransfer.types.includes("Files")) {
            e.preventDefault();
            setDrag(true);
          }
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null))
            setDrag(false);
        }}
        onDrop={(e) => {
          setDrag(false);
          if (e.dataTransfer.files.length) {
            e.preventDefault();
            onUpload(e.dataTransfer.files[0]);
          }
        }}
      >
        <div className="document-head">
          <h2 id="resume-heading">
            <svg aria-hidden="true" viewBox="0 0 24 24">
              <path d="M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h4" />
            </svg>
            Résumé
          </h2>
          <button className="upload" onClick={() => picker.current?.click()}>
            <svg aria-hidden="true" viewBox="0 0 24 24">
              <path d="M12 15V3m-5 5 5-5 5 5M4 14v6h16v-6" />
            </svg>
            Upload file
          </button>
          <input
            hidden
            ref={picker}
            id="file"
            type="file"
            accept=".pdf,.docx,.txt,.md"
            aria-label="Upload resume file"
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (f) onUpload(f);
            }}
          />
        </div>
        <Editor resume />
      </section>
      <div
        className="splitter"
        role="separator"
        tabIndex={0}
        aria-orientation="vertical"
        aria-label="Resize document panels"
        aria-valuemin={35}
        aria-valuemax={65}
        aria-valuenow={split}
        aria-valuetext={split + " percent résumé width"}
        title="Drag or use arrow keys · Double-click to reset"
        onDoubleClick={() => setSplit(50)}
        onPointerDown={(e) => {
          if (e.button === 0) e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
          const box = frame.current!.getBoundingClientRect();
          setSplit(
            limit((100 * (e.clientX - box.left - 8)) / (box.width - 16)),
          );
        }}
        onKeyDown={(e) => {
          const keys: Record<string, number> = {
            ArrowLeft: split - 5,
            ArrowRight: split + 5,
            Home: 35,
            End: 65,
            Enter: 50,
          };
          if (Object.hasOwn(keys, e.key)) {
            e.preventDefault();
            setSplit(limit(keys[e.key]));
          }
        }}
      />
      <section className="document" aria-labelledby="target-heading">
        <div className="document-head">
          <h2 id="target-heading">
            <svg aria-hidden="true" viewBox="0 0 24 24">
              <path d="M3 7h18v13H3zM8 7V4h8v3M3 12q9 4 18 0m-9 1v3" />
            </svg>
            Target role
          </h2>
          <div className="seg" role="group" aria-label="Target type">
            <button id="mode-jd" aria-pressed="true">
              Job description
            </button>
            <button id="mode-role" aria-pressed="false">
              Role profile
            </button>
          </div>
        </div>
        <Editor />
        <div id="role-pane" className="stack" hidden>
          <div className="field">
            <label htmlFor="role">Role</label>
            <select id="role" />
          </div>
          <div className="card tint" id="role-preview" />
        </div>
      </section>
    </div>
  );
}

// The existing local parser binds to the controls immediately after mount.
export function mountWorkspace(host: HTMLElement, props: Props) {
  const root = createRoot(host);
  flushSync(() => root.render(<Workspace {...props} />));
}
