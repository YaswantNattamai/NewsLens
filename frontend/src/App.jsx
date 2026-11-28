import { useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import { assignSourceColors } from "./sourceColors.js";
import EventPicker from "./components/EventPicker.jsx";
import DatelineStrip from "./components/DatelineStrip.jsx";
import EntityTable from "./components/EntityTable.jsx";
import SentimentChart from "./components/SentimentChart.jsx";
import FramingPanel from "./components/FramingPanel.jsx";
import OmissionPanel from "./components/OmissionPanel.jsx";
import BiasPanel from "./components/BiasPanel.jsx";
import RewritePanel from "./components/RewritePanel.jsx";
import LlmReportPanel from "./components/LlmReportPanel.jsx";
import ClusterPanel from "./components/ClusterPanel.jsx";
import ArticleReader from "./components/ArticleReader.jsx";
import DigestPanel from "./components/DigestPanel.jsx";
import EverythingPanel from "./components/EverythingPanel.jsx";

function Section({ title, children }) {
  return (
    <section className="section">
      <div className="section-head">
        <h2>{title}</h2>
      </div>
      {children}
    </section>
  );
}

export default function App() {
  const [theme, setTheme] = useState(() => {
    try {
      const saved = localStorage.getItem("newslens-theme");
      if (saved === "dark" || saved === "light") return saved;
    } catch {}
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("newslens-theme", theme); } catch {}
  }, [theme]);
  const [eventId, setEventId] = useState(null);
  // Bumped on every load request, so re-analyzing the SAME event id still refetches.
  const [loadCount, setLoadCount] = useState(0);
  const [reportStatus, setReportStatus] = useState("idle"); // idle | loading
  const pendingReportRef = useRef(null); // report that arrived before the analysis data
  const [eventLabel, setEventLabel] = useState("");
  const [data, setData] = useState(null); // { articles, entities, sentiment, framing, omission, bias }
  const [status, setStatus] = useState("idle"); // idle | loading | error
  const [errorMsg, setErrorMsg] = useState("");
  // Coverage digest loads on its own (it takes a few seconds the first time).
  const [digest, setDigest] = useState({ status: "idle", data: null, error: "" });

  useEffect(() => {
    if (eventId === null) return;
    let cancelled = false;
    setDigest({ status: "loading", data: null, error: "" });
    api.digest(eventId)
      .then((data) => { if (!cancelled) setDigest({ status: "idle", data, error: "" }); })
      .catch((err) => { if (!cancelled) setDigest({ status: "error", data: null, error: err.message }); });
    return () => { cancelled = true; };
  }, [eventId, loadCount]);

  useEffect(() => {
    if (eventId === null) return;
    let cancelled = false;
    setStatus("loading");
    setErrorMsg("");

    // The generated report is slow on CPU; fetch it separately so it never
    // holds up the analysis panels.
    setReportStatus("loading");
    pendingReportRef.current = null;
    api.llmReport(eventId)
      .catch(() => null)
      .then((neutralReport) => {
        if (cancelled) return;
        setData((prev) => (prev ? { ...prev, neutralReport } : prev));
        pendingReportRef.current = neutralReport;
        setReportStatus("idle");
      });

    Promise.all([
      api.articles(eventId),
      api.entities(eventId),
      api.sentiment(eventId),
      api.framing(eventId),
      api.omission(eventId),
      api.bias(eventId),
      api.rewrites(eventId),
      api.clusters(eventId),
    ])
      .then(([articles, entities, sentiment, framing, omission, bias, rewrites, clusters]) => {
        if (cancelled) return;
        setData({ articles, entities, sentiment, framing, omission, bias, rewrites, clusters,
                  neutralReport: pendingReportRef.current });
        setEventLabel(articles[0]?.event_topic ?? String(eventId));
        setStatus("idle");
      })
      .catch((err) => {
        if (cancelled) return;
        setStatus("error");
        setErrorMsg(err.message);
      });
    return () => { cancelled = true; };
  }, [eventId, loadCount]);

  const sources = data ? [...new Set(data.articles.map((a) => a.source))] : [];
  const sourceColors = assignSourceColors(sources, theme);

  return (
    <div className="app-shell">
      <header className="masthead">
        <div>
          <span className="eyebrow">Narrative Bias Desk</span>
          <div className="brand-controls">
            <h1>NewsLens</h1>
            <button className="theme-toggle" type="button" aria-pressed={theme === "dark"}
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
              aria-label="Dark mode">
              {theme === "dark" ? "Light mode" : "Dark mode"}
            </button>
            <a className="n2y-link" href="/News2You">News2You →</a>
          </div>
        </div>
        <EventPicker onEventReady={(id) => { setEventId(id); setLoadCount((n) => n + 1); }} />
      </header>

      {status === "loading" && <p className="loading-state">Fetching analysis…</p>}
      {status === "error" && <p className="error-state">{errorMsg}</p>}

      {data && status === "idle" && (
        <>
          <DatelineStrip
            eventLabel={eventLabel}
            articles={data.articles}
            sourceColors={sourceColors}
          />

          <p className="source-count-note">
            Comparing <strong>{sources.length}</strong>{" "}
            {sources.length === 1 ? "source" : "sources"}
          </p>

          <Section
            title="Raw Articles"
          >
            <ArticleReader articles={data.articles} sourceColors={sourceColors} />
          </Section>

          <Section
            title="Entities"
          >
            <EntityTable rows={data.entities} sources={sources} sourceColors={sourceColors} />
          </Section>

          <Section
            title="Sentiment"
          >
            <SentimentChart rows={data.sentiment} sources={sources} sourceColors={sourceColors} />
          </Section>

          <Section
            title="Framing"
          >
            <FramingPanel rows={data.framing} sourceColors={sourceColors} />
          </Section>

          <Section
            title="Omission"
          >
            <OmissionPanel rows={data.omission} sourceColors={sourceColors} />
          </Section>

          <Section
            title="Narrative clusters"
          >
            <ClusterPanel rows={data.clusters} sourceColors={sourceColors} />
          </Section>

          <Section
            title="Coverage digest"
          >
            <DigestPanel digest={digest} sourceColors={sourceColors} />
          </Section>

          <Section
            title="Everything reported"
          >
            <EverythingPanel digest={digest} sourceColors={sourceColors} />
          </Section>

          <Section
            title="Bias detected in the following sentences"
          >
            <BiasPanel rows={data.bias} sourceColors={sourceColors} />
          </Section>

          <Section
            title="Multi-source report & rewrites"
          >
            <LlmReportPanel
              report={data.neutralReport}
              loading={reportStatus === "loading"}
              sourceColors={sourceColors}
            />
            <RewritePanel
              rows={data.rewrites}
              neutralReport={null}
              sourceColors={sourceColors}
            />
          </Section>
        </>
      )}

      {!data && status === "idle" && (
        <p className="empty-state">
          No event selected.
        </p>
      )}
    </div>
  );
}
