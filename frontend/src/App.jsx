import { useEffect, useState } from "react";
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
import ClusterPanel from "./components/ClusterPanel.jsx";
import ArticleReader from "./components/ArticleReader.jsx";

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
  const [eventLabel, setEventLabel] = useState("");
  const [data, setData] = useState(null); // { articles, entities, sentiment, framing, omission, bias }
  const [status, setStatus] = useState("idle"); // idle | loading | error
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    if (eventId === null) return;
    setStatus("loading");
    setErrorMsg("");

    Promise.all([
      api.articles(eventId),
      api.entities(eventId),
      api.sentiment(eventId),
      api.framing(eventId),
      api.omission(eventId),
      api.bias(eventId),
      api.rewrites(eventId),
      api.clusters(eventId),
      api.neutralReport(eventId).catch(() => null),
    ])
      .then(([articles, entities, sentiment, framing, omission, bias, rewrites, clusters, neutralReport]) => {
        setData({ articles, entities, sentiment, framing, omission, bias, rewrites, clusters, neutralReport });
        setEventLabel(articles[0]?.event_topic ?? String(eventId));
        setStatus("idle");
      })
      .catch((err) => {
        setStatus("error");
        setErrorMsg(err.message);
      });
  }, [eventId]);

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
          </div>
        </div>
        <EventPicker onEventReady={setEventId} />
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
            title="Bias detected in the following sentences"
          >
            <BiasPanel rows={data.bias} sourceColors={sourceColors} />
          </Section>

          <Section
            title="Bias-Neutral Synthesis & Rewrites"
          >
            <RewritePanel
              rows={data.rewrites}
              neutralReport={data.neutralReport}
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
