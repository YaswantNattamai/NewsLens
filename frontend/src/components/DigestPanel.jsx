import SourceStamp from "./SourceStamp.jsx";

const pct = (x) => `${Math.round(x * 100)}%`;

function Stamps({ sources, sourceColors }) {
  return (
    <span className="digest-stamps">
      {sources.map((s) => (
        <SourceStamp key={s} source={s} color={sourceColors[s]} />
      ))}
    </span>
  );
}

// Original sentence with the rewriter's suggested edits marked inline.
function Sentence({ entry }) {
  if (!entry.edits) return <>“{entry.sentence}”</>;
  return (
    <>
      “
      {entry.edits.map((seg, i) => {
        const text = (i ? " " : "") + seg.text;
        if (seg.op === "removed") return <del key={i} title="Suggested removal">{text}</del>;
        if (seg.op === "added") return <ins key={i} title="Suggested wording">{text}</ins>;
        return <span key={i}>{text}</span>;
      })}
      ”
    </>
  );
}

function CoverageTable({ digest, sourceColors }) {
  return (
    <div className="digest-table-wrap">
      <table className="entity-table digest-table">
        <thead>
          <tr>
            <th>Theme</th>
            {digest.sources.map((s) => (
              <th key={s}><SourceStamp source={s} color={sourceColors[s]} /></th>
            ))}
          </tr>
        </thead>
        <tbody>
          {digest.themes.map((t) => (
            <tr key={t.theme_id}>
              <td>
                <a href={`#digest-theme-${t.theme_id}`}>{t.theme_id}. {t.keywords.join(" · ")}</a>
              </td>
              {digest.sources.map((s) => {
                const c = t.coverage[s];
                if (!c.sentences) {
                  return <td key={s} className="digest-gap">not covered</td>;
                }
                const barely = t.barely_covered.includes(s);
                return (
                  <td key={s} title={`${c.sentences} of this article's sentences`}>
                    <div className="digest-bar-track">
                      <div className="digest-bar" style={{ width: pct(c.share_of_article), background: sourceColors[s] }} />
                    </div>
                    <span className={barely ? "digest-gap" : ""}>
                      {pct(c.share_of_article)}{barely && " · barely covered"}
                    </span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ThemeCard({ theme, sourceColors }) {
  const missing = [...theme.not_covered, ...theme.barely_covered];
  return (
    <div className="card digest-theme" id={`digest-theme-${theme.theme_id}`}>
      <div className="digest-theme-head">
        <span className="digest-theme-title">Theme {theme.theme_id} · {theme.keywords.join(" · ")}</span>
        <span className="digest-meta">{theme.total_sentences} sentences</span>
      </div>

      <ul className="digest-entries">
        {theme.entries.map((e, i) => (
          <li key={i}>
            <Stamps sources={e.sources} sourceColors={sourceColors} />
            {e.sources.length > 1 && <span className="digest-meta"> similar wording in both</span>}
            <p className="digest-sentence"><Sentence entry={e} /></p>
            {e.flagged && (
              <span className="digest-flag">
                flagged as possibly biased{e.edits ? " · suggested neutral edits marked" : ""}
              </span>
            )}
          </li>
        ))}
      </ul>

      {missing.length > 0 && (
        <p className="digest-omission">
          {theme.not_covered.length > 0 && <>Not covered by: <strong>{theme.not_covered.join(", ")}</strong>. </>}
          {theme.barely_covered.length > 0 && <>Barely covered by: <strong>{theme.barely_covered.join(", ")}</strong>.</>}
        </p>
      )}

      {theme.details.length > 0 && (
        <div className="digest-details">
          <div className="digest-subhead">Details without a close match in every article</div>
          <p className="digest-meta">
            Matching is by sentence similarity, so an outlet may still report a detail in different words; check its article.
          </p>
          <ul>
            {theme.details.map((d, i) => (
              <li key={i}>
                <p className="digest-sentence">“{d.sentence}”</p>
                <span className="digest-meta">
                  Close matches in: {d.reported_by.join(", ")} · <span className="digest-gap">no close match in {d.missing_from.join(", ")}</span>
                  {d.flagged && " · flagged as possibly biased"}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export default function DigestPanel({ digest, sourceColors }) {
  if (digest.status === "loading") {
    return <p className="loading-state">Building the coverage digest… this takes a few seconds the first time.</p>;
  }
  if (digest.status === "error") {
    return <p className="error-state">Coverage digest unavailable: {digest.error}</p>;
  }
  if (!digest.data) return null;
  const d = digest.data;
  return (
    <div className="digest">
      <p className="section-desc">
        The story split into themes, with each outlet's own sentences, quoted exactly; nothing here is generated.
        Shares are of each outlet's article. “Not covered” means not covered in this article, not deliberate omission.
        Flags are classifier predictions, not verified judgments.
      </p>
      <CoverageTable digest={d} sourceColors={sourceColors} />
      {d.themes.map((t) => (
        <ThemeCard key={t.theme_id} theme={t} sourceColors={sourceColors} />
      ))}
    </div>
  );
}
