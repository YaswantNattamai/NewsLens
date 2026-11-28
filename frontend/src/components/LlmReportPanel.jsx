// Multi-source report written by the local LLM from the outlets' own
// sentences. Every sentence shows the outlets of the evidence it cites;
// hovering shows that evidence. Sentences whose wording drifts from their
// citations (or that cite nothing) are marked for the reader to check.

function Checks({ checks }) {
  const problems = [];
  if (checks.invalid_citations.length) problems.push(`${checks.invalid_citations.length} citation(s) point to no source sentence`);
  if (checks.unsupported_numbers.length) problems.push(`numbers not found in any source: ${checks.unsupported_numbers.join(", ")}`);
  if (checks.uncited_sentences) problems.push(`${checks.uncited_sentences} sentence(s) cite no source`);
  if (checks.weakly_supported) problems.push(`${checks.weakly_supported} sentence(s) only loosely match the source they cite (marked below)`);
  if (checks.outlets_not_cited.length) problems.push(`not drawn from: ${checks.outlets_not_cited.join(", ")}`);
  if (!problems.length) {
    return <p className="llm-checks llm-checks-ok">Automatic checks passed: every sentence cites real source sentences that it closely matches, and every number appears in the sources.</p>;
  }
  return (
    <div className="llm-checks llm-checks-warn">
      Check before relying on this report:
      <ul>{problems.map((p) => <li key={p}>{p}</li>)}</ul>
    </div>
  );
}

export default function LlmReportPanel({ report, loading, sourceColors }) {
  if (loading) {
    return <p className="loading-state">Writing the report with the local model… usually 20–60 seconds (longer the first time).</p>;
  }
  if (!report) return null;
  if (report.method !== "local_llm" && report.method !== "cached_local_llm") {
    return <p className="empty-state">{report.message || "Report unavailable."}</p>;
  }
  const evidence = report.evidence;
  return (
    <div className="card llm-report">
      <span className="digest-subhead">Multi-source report · written by a local AI model ({report.model})</span>
      {report.headline && <h3 className="llm-headline">{report.headline}</h3>}
      {report.sentences.map((paragraph, i) => (
        <p key={i} className="llm-paragraph">
          {paragraph.map((s, j) => {
            const cited = s.cites.map((id) => evidence[id]).filter(Boolean);
            const outlets = [...new Set(cited.flatMap((e) => e.sources))];
            const hover = cited.length
              ? cited.map((e) => `${e.sources.join(", ")}: “${e.sentence}”`).join("\n\n")
              : "No source cited";
            return (
              <span key={j}>
                <span
                  className={s.weak ? "llm-weak" : undefined}
                  title={(s.weak ? "Loosely matches its cited source; check it.\n\n" : "Source:\n") + hover}
                >
                  {s.text}
                </span>
                {outlets.map((o) => (
                  <sup key={o} className="n2y-src" style={{ color: sourceColors[o] }} title={hover}>{o}</sup>
                ))}{" "}
              </span>
            );
          })}
        </p>
      ))}
      <Checks checks={report.checks} />
      <p className="digest-meta">
        Written only from the outlets' sentences, but an AI model can still misstate them. Hover over a sentence to see
        its sources; dotted sentences are the most likely to overstate them.
        {report.evidence_trimmed && " Very long coverage was shortened before writing."}
      </p>
    </div>
  );
}
