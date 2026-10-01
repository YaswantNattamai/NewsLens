import SourceStamp from "./SourceStamp.jsx";

export default function RewritePanel({ rows, neutralReport, sourceColors }) {
  const hasReport = neutralReport && neutralReport.report && neutralReport.report.trim();
  const hasRows = rows && rows.length > 0;

  if (!hasReport && !hasRows) {
    return (
      <p className="empty-state">
        No neutral report or sentence rewrites available yet — either the synthesis model is not configured,
        or GEMINI_API_KEY is not set in your .env file.
      </p>
    );
  }

  const bySource = {};
  if (hasRows) {
    for (const r of rows) {
      bySource[r.source] ??= [];
      bySource[r.source].push(r);
    }
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* 1. Multi-Document Bias-Neutral Synthesis Report */}
      {hasReport && (
        <div
          className="card"
          style={{
            padding: "20px 24px",
            borderLeft: "4px solid var(--moss, #2e7d32)",
            background: "var(--paper-raised, #ffffff)",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 14,
              borderBottom: "1px solid var(--rule, #e0e0e0)",
              paddingBottom: 10,
            }}
          >
            <div>
              <span
                style={{
                  fontFamily: "var(--font-mono, monospace)",
                  fontSize: "11px",
                  textTransform: "uppercase",
                  letterSpacing: "0.08em",
                  color: "var(--moss, #2e7d32)",
                  fontWeight: 600,
                  display: "block",
                  marginBottom: 4,
                }}
              >
                ★ Unified Bias-Neutral Consensus Report
              </span>
              <h3 style={{ margin: 0, fontSize: "17px", color: "var(--ink, #111)" }}>
                Multi-Perspective Editorial Synthesis
              </h3>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              {neutralReport.sources && neutralReport.sources.length > 0 && (
                <span
                  style={{
                    fontSize: "11px",
                    fontFamily: "var(--font-mono, monospace)",
                    padding: "3px 8px",
                    borderRadius: "3px",
                    background: "var(--paper-sunken, #f5f5f5)",
                    color: "var(--ink-soft, #666)",
                    border: "1px solid var(--rule, #ddd)",
                  }}
                >
                  Synthesized from: {neutralReport.sources.join(" + ")}
                </span>
              )}
              {neutralReport.word_count && (
                <span
                  style={{
                    fontSize: "11px",
                    fontFamily: "var(--font-mono, monospace)",
                    color: "var(--ink-soft, #888)",
                  }}
                >
                  {neutralReport.word_count} words
                </span>
              )}
            </div>
          </div>

          <div
            style={{
              fontSize: "15px",
              lineHeight: "1.75",
              color: "var(--ink, #222)",
              whiteSpace: "pre-line",
              fontFamily: "var(--font-body, Georgia, serif)",
            }}
          >
            {neutralReport.report}
          </div>
        </div>
      )}

      {/* 2. Sentence-Level Fine-Grained Rewrites (if present) */}
      {hasRows && (
        <div className="card" style={{ padding: "16px 20px" }}>
          <div style={{ marginBottom: 12 }}>
            <span
              style={{
                fontFamily: "var(--font-mono, monospace)",
                fontSize: "11px",
                textTransform: "uppercase",
                letterSpacing: "0.08em",
                color: "var(--ink-soft, #666)",
                fontWeight: 600,
              }}
            >
              Sentence-Level Neutral Edits
            </span>
          </div>

          {Object.entries(bySource).map(([source, items]) => (
            <div key={source} style={{ padding: "12px 0", borderBottom: "1px solid var(--rule)" }}>
              <div style={{ marginBottom: 10, display: "flex", alignItems: "center", gap: 10 }}>
                <SourceStamp source={source} color={sourceColors[source]} />
                <span style={{ fontSize: "12px", color: "var(--ink-soft)", fontFamily: "var(--font-mono)" }}>
                  {items.length} {items.length === 1 ? "sentence" : "sentences"} rewritten
                </span>
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                {items.map((r, idx) => (
                  <div
                    key={idx}
                    style={{
                      border: "1px solid var(--rule)",
                      borderRadius: "var(--radius)",
                      overflow: "hidden",
                      background: "var(--paper-raised)",
                    }}
                  >
                    <div
                      style={{
                        display: "grid",
                        gridTemplateColumns: "1fr 1fr",
                        gap: "1px",
                        background: "var(--rule)",
                      }}
                    >
                      {/* Original Flagged */}
                      <div
                        style={{
                          background: "var(--paper-raised)",
                          padding: "10px 14px",
                          borderLeft: "3px solid var(--redline, #c62828)",
                        }}
                      >
                        <div
                          style={{
                            fontFamily: "var(--font-mono)",
                            fontSize: "11px",
                            textTransform: "uppercase",
                            letterSpacing: "0.08em",
                            color: "var(--redline)",
                            marginBottom: 4,
                          }}
                        >
                          Original (Biased)
                        </div>
                        <div style={{ fontSize: "13px", lineHeight: "1.5", color: "var(--ink)" }}>
                          {r.sentence}
                        </div>
                      </div>

                      {/* Neutral Rewrite */}
                      <div
                        style={{
                          background: "var(--paper-raised)",
                          padding: "10px 14px",
                          borderLeft: "3px solid var(--moss, #2e7d32)",
                        }}
                      >
                        <div
                          style={{
                            fontFamily: "var(--font-mono)",
                            fontSize: "11px",
                            textTransform: "uppercase",
                            letterSpacing: "0.08em",
                            color: "var(--moss)",
                            marginBottom: 4,
                          }}
                        >
                          Neutralized
                        </div>
                        <div style={{ fontSize: "13px", lineHeight: "1.5", color: "var(--ink)", fontWeight: 500 }}>
                          {r.rewritten_sentence}
                        </div>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
