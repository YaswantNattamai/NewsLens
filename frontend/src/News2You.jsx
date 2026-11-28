import { useEffect, useMemo, useState } from "react";
import { api } from "./api.js";
import { assignSourceColors } from "./sourceColors.js";
import SourceStamp from "./components/SourceStamp.jsx";
import LlmReportPanel from "./components/LlmReportPanel.jsx";

// News2You: search live news, then read everything the outlets reported as
// one article. The article is stitched from the outlets' own sentences (the
// coverage digest's "points"), grouped by theme in story order. No text is
// generated; every sentence carries the outlet it came from.

const SENTENCES_PER_PARAGRAPH = 3;

function stage(seconds) {
  if (seconds < 45) return "Searching the news and downloading articles…";
  if (seconds < 75) return "Keeping only the articles about the same story…";
  return "Analysing the coverage…";
}

function savedTheme() {
  try {
    const saved = localStorage.getItem("newslens-theme");
    if (saved === "dark" || saved === "light") return saved;
  } catch {}
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function headingFrom(keywords) {
  const text = keywords.join(", ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function paragraphs(points) {
  const out = [];
  for (let i = 0; i < points.length; i += SENTENCES_PER_PARAGRAPH) {
    out.push(points.slice(i, i + SENTENCES_PER_PARAGRAPH));
  }
  return out;
}

function Story({ query, digest, articles, sourceColors }) {
  const outlets = digest.sources;
  const urls = Object.fromEntries(articles.map((a) => [a.source, a]));
  return (
    <article className="n2y-article">
      <span className="eyebrow">Everything reported, sentence by sentence</span>
      <h1 className="n2y-headline">{query}</h1>
      <p className="n2y-byline">
        Compiled from {outlets.length} outlets:{" "}
        {outlets.map((s) => (
          <SourceStamp key={s} source={s} color={sourceColors[s]} lean={urls[s]?.lean} />
        ))}
      </p>
      <p className="n2y-note">
        Every sentence below is quoted from one of these articles and tagged with its outlet; nothing is rewritten
        or generated. Sentences are grouped by theme in the order the story unfolds. Dotted underlines mark sentences
        our classifier flagged as possibly biased.
      </p>

      {digest.themes.map((theme) => (
        <section key={theme.theme_id} className="n2y-section">
          <h2>{headingFrom(theme.keywords)}</h2>
          {paragraphs(theme.points).map((para, i) => (
            <p key={i}>
              {para.map((point, j) => (
                <span key={j}>
                  <span
                    className={point.flagged ? "n2y-flagged" : undefined}
                    title={point.flagged ? "Flagged by the classifier as possibly biased" : undefined}
                  >
                    {point.sentence}
                  </span>
                  {point.reported_by.map((s) => (
                    <sup key={s} className="n2y-src" style={{ color: sourceColors[s] }}>{s}</sup>
                  ))}{" "}
                </span>
              ))}
            </p>
          ))}
        </section>
      ))}

      <section className="n2y-section n2y-sources">
        <h2>Original articles</h2>
        <ul>
          {articles.map((a) => (
            <li key={a.source}>
              <SourceStamp source={a.source} color={sourceColors[a.source]} lean={a.lean} />{" "}
              <a href={a.url} target="_blank" rel="noreferrer">{a.url}</a>
            </li>
          ))}
        </ul>
      </section>
    </article>
  );
}

export default function News2You() {
  const [theme] = useState(savedTheme);
  useEffect(() => { document.documentElement.dataset.theme = theme; }, [theme]);
  useEffect(() => { document.title = "News2You — NewsLens"; }, []);

  const [query, setQuery] = useState("");
  const [state, setState] = useState({ status: "idle" }); // idle | working | done | error
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    if (state.status !== "working") return;
    const started = Date.now();
    const timer = setInterval(() => setElapsed(Math.round((Date.now() - started) / 1000)), 1000);
    return () => clearInterval(timer);
  }, [state.status]);

  async function search(e, refresh = false) {
    e?.preventDefault();
    const q = query.trim();
    if (!q) return;
    setElapsed(0);
    setState({ status: "working", query: q });
    try {
      const { event_id } = await api.liveEvent(q, refresh);
      const [digest, articles] = await Promise.all([api.digest(event_id), api.articles(event_id)]);
      setState({ status: "done", query: q, digest, articles, report: null, reportLoading: true });
      // The AI report takes longer; show the compiled article first.
      const report = await api.llmReport(event_id).catch((err) => ({ method: "error", message: err.message }));
      setState((prev) => (prev.query === q ? { ...prev, report, reportLoading: false } : prev));
    } catch (err) {
      setState({ status: "error", query: q, error: err.message });
    }
  }

  const sourceColors = useMemo(
    () => (state.digest ? assignSourceColors(state.digest.sources, theme) : {}),
    [state.digest, theme],
  );

  return (
    <div className="app-shell n2y">
      <header className="masthead">
        <div>
          <span className="eyebrow">NewsLens</span>
          <div className="brand-controls">
            <h1>News2You</h1>
            <a className="n2y-link" href="/">Analysis dashboard →</a>
          </div>
        </div>
        <form className="picker live-picker n2y-search" onSubmit={search}>
          <input
            type="text"
            className="live-search"
            placeholder="Search a news story, e.g. “Air Force cloud hackers”"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            disabled={state.status === "working"}
          />
          <button type="submit" disabled={state.status === "working" || !query.trim()}>
            {state.status === "working" ? "Searching…" : "Search"}
          </button>
        </form>
      </header>

      {state.status === "idle" && (
        <p className="empty-state">
          Search for a news story. We find coverage of it from several outlets, keep the articles about the same
          story, and show you everything they reported in one place. Specific searches (a name, place or event)
          work best.
        </p>
      )}

      {state.status === "working" && (
        <p className="loading-state">
          {stage(elapsed)} {elapsed}s. Live searches usually take 1–3 minutes.
        </p>
      )}

      {state.status === "error" && (
        <div>
          <p className="error-state">{state.error}</p>
        </div>
      )}

      {state.status === "done" && (
        <>
          <div className="n2y-article">
            <LlmReportPanel report={state.report} loading={state.reportLoading} sourceColors={sourceColors} />
          </div>
          <Story query={state.query} digest={state.digest} articles={state.articles} sourceColors={sourceColors} />
          <p className="n2y-refresh">
            Results are cached for a few hours.{" "}
            <button type="button" className="n2y-link-button" onClick={(e) => search(e, true)}>
              Search again for newer coverage
            </button>
          </p>
        </>
      )}
    </div>
  );
}
