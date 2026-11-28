import SourceStamp from "./SourceStamp.jsx";

// Every sentence from every outlet, grouped by theme in story order.
// Nothing is skipped. Only near-identical sentences (e.g. wire copy) are
// shown once with several outlet stamps; the list never claims an outlet
// "missed" something, because sentence matching cannot establish that.
export default function EverythingPanel({ digest, sourceColors }) {
  if (digest.status === "loading") {
    return <p className="loading-state">Collecting every reported sentence…</p>;
  }
  if (digest.status === "error") {
    return <p className="error-state">Unavailable: {digest.error}</p>;
  }
  if (!digest.data) return null;
  const d = digest.data;
  const s = d.points_summary;
  const perSource = Object.entries(s.sentences_by_source)
    .map(([src, n]) => `${src} ${n}`).join(", ");

  return (
    <div className="digest">
      <p className="section-desc">
        Every sentence from every article ({s.sentences} in total: {perSource}), grouped into {d.themes.length} themes
        and ordered as the story unfolds. Nothing is left out or generated.
        {s.near_identical_across_outlets > 0
          ? ` ${s.near_identical_across_outlets} near-identical sentences carried by several outlets are shown once.`
          : " No outlets used near-identical wording, so each sentence appears with its own outlet."}
        {" "}Flags are classifier predictions.
      </p>

      {d.themes.map((t) => (
        <details className="card digest-theme everything-theme" key={t.theme_id} open={t.theme_id === 1}>
          <summary className="digest-theme-head">
            <span className="digest-theme-title">Theme {t.theme_id} · {t.keywords.join(" · ")}</span>
            <span className="digest-meta">{t.points.length} points</span>
          </summary>
          <ol className="everything-list">
            {t.points.map((p, i) => (
              <li key={i}>
                <span className="digest-stamps">
                  {p.reported_by.map((src) => (
                    <SourceStamp key={src} source={src} color={sourceColors[src]} />
                  ))}
                </span>
                <p className="digest-sentence">{p.sentence}</p>
                {p.flagged && <span className="digest-flag">flagged as possibly biased</span>}
                {p.variants.length > 0 && (
                  <details className="everything-variants">
                    <summary className="digest-meta">Other outlets' wording</summary>
                    {p.variants.map((v) => (
                      <p key={v.source} className="digest-sentence">
                        <SourceStamp source={v.source} color={sourceColors[v.source]} /> {v.sentence}
                        {v.flagged && <span className="digest-flag"> flagged</span>}
                      </p>
                    ))}
                  </details>
                )}
              </li>
            ))}
          </ol>
        </details>
      ))}
    </div>
  );
}
