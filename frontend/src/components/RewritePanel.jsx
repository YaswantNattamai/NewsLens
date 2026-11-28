import SourceStamp from "./SourceStamp.jsx";

function parseReportWithProofs(rawReport, sources = [], evidenceText = "") {
  if (!rawReport) return { cleanReport: "", proofs: [] };

  // Parse evidence lines from coverage evidence string if available:
  // e.g. "[3:4] We're going to confront..."
  const evidenceMap = {};
  if (evidenceText) {
    const lines = evidenceText.split("\n");
    for (const line of lines) {
      const match = line.match(/^\[(\d+:\d+)\]\s+(.*)$/);
      if (match) {
        evidenceMap[match[1]] = match[2].trim();
      }
    }
  }

  // Extract all citations in order of appearance
  const proofs = [];
  const seen = new Set();
  const citationRegex = /\[(\d+):(\d+)\]/g;
  let match;
  while ((match = citationRegex.exec(rawReport)) !== null) {
    const tag = `${match[1]}:${match[2]}`;
    if (!seen.has(tag)) {
      seen.add(tag);
      const sourceIdx = parseInt(match[1], 10) - 1;
      const sentenceIdx = parseInt(match[2], 10);
      const sourceName = sources[sourceIdx] || `Source ${match[1]}`;
      proofs.push({
        tag: `[${tag}]`,
        id: tag,
        source: sourceName,
        sentenceIndex: sentenceIdx,
        text: evidenceMap[tag] || null,
      });
    }
  }

  // Clean the report text by removing inline [X:Y] citation tags
  let cleanReport = rawReport
    .replace(/\s*\[\d+:\d+\]\s*/g, " ")
    .replace(/\s+([.,!?;:])/g, "$1")
    .replace(/\s{2,}/g, " ")
    .trim();

  return { cleanReport, proofs };
}

// Whitespace-insensitive, so a rewrite that only re-spaces the sentence counts as unchanged.
const sameText = (a, b) => (a || "").split(/\s+/).join(" ").trim() === (b || "").split(/\s+/).join(" ").trim();

export default function RewritePanel({ rows: allRows, neutralReport, reportLoading = false, sourceColors }) {
  // Only show rewrites that actually changed the flagged sentence.
  const rows = (allRows || []).filter((r) => !sameText(r.sentence, r.rewritten_sentence));
  const successful = ["local_model", "cached_local_model"].includes(neutralReport?.method);
  const hasReport = successful && neutralReport.report && neutralReport.report.trim();
  const hasRows = rows && rows.length > 0;

  const loadingNote = reportLoading && !hasReport && (
    <p className="loading-state">Generating report… this can take a minute on CPU.</p>
  );

  if (!hasReport && !hasRows) {
    if (loadingNote) return loadingNote;
    return (
      <p className="empty-state">
        {neutralReport?.message || "No flagged sentence was changed by the sentence rewriter for this event."}
      </p>
    );
  }

  const { cleanReport, proofs } = hasReport
    ? parseReportWithProofs(
        neutralReport.report,
        neutralReport.sources || [],
        neutralReport.coverage?.evidence || ""
      )
    : { cleanReport: "", proofs: [] };

  const bySource = {};
  if (hasRows) {
    for (const r of rows) {
      bySource[r.source] ??= [];
      bySource[r.source].push(r);
    }
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {loadingNote}
      {!hasReport && !reportLoading && neutralReport?.message && <p className="empty-state">{neutralReport.message}</p>}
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
                Generated Multi-Source Report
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
            {cleanReport}
            <p style={{ fontSize: "12px", color: "var(--ink-soft)", marginTop: 14 }}>
              Generated from source evidence; check facts and attribution against the original articles.
              {neutralReport.coverage?.partial_coverage && " Input was shortened to fit the model; some source sentences were excluded."}
              {neutralReport.experiment && ` Model: ${neutralReport.experiment}.`}
              {neutralReport.model_note
                ? ` ${neutralReport.model_note}`
                : neutralReport.trained === false && " Pretrained baseline; not fine-tuned for this task."}
            </p>
          </div>

          {/* Evidence Citations / Source Proofs */}
          {proofs && proofs.length > 0 && (
            <div
              style={{
                marginTop: 20,
                paddingTop: 16,
                borderTop: "1px solid var(--rule, #e0e0e0)",
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  marginBottom: 12,
                }}
              >
                <span
                  style={{
                    fontFamily: "var(--font-mono, monospace)",
                    fontSize: "11px",
                    textTransform: "uppercase",
                    letterSpacing: "0.08em",
                    color: "var(--moss, #2e7d32)",
                    fontWeight: 600,
                  }}
                >
                  Cited Evidence Proofs ({proofs.length} references)
                </span>
                <span
                  style={{
                    fontSize: "11px",
                    color: "var(--ink-soft, #888)",
                    fontFamily: "var(--font-mono, monospace)",
                  }}
                >
                  Source Provenance
                </span>
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {proofs.map((proof, idx) => (
                  <div
                    key={idx}
                    style={{
                      display: "flex",
                      alignItems: "flex-start",
                      gap: 12,
                      padding: "10px 14px",
                      background: "var(--paper-sunken, #f8f9fa)",
                      border: "1px solid var(--rule, #e8e8e8)",
                      borderRadius: "var(--radius, 4px)",
                      fontSize: "13px",
                      lineHeight: "1.5",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                      <SourceStamp source={proof.source} color={sourceColors[proof.source]} />
                      <span
                        style={{
                          fontFamily: "var(--font-mono, monospace)",
                          fontSize: "11px",
                          padding: "2px 7px",
                          borderRadius: "3px",
                          background: "var(--paper-raised, #ffffff)",
                          border: "1px solid var(--rule, #ddd)",
                          color: "var(--ink, #333)",
                          fontWeight: 600,
                        }}
                      >
                        Sentence #{proof.sentenceIndex}
                      </span>
                    </div>
                    <div style={{ color: "var(--ink, #222)", flex: 1 }}>
                      {proof.text ? (
                        <span>“{proof.text}”</span>
                      ) : (
                        <span style={{ color: "var(--ink-soft, #666)", fontStyle: "italic" }}>
                          Referenced claim from {proof.source} (sentence {proof.sentenceIndex})
                        </span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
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
                          Original (Flagged)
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
                          Suggested Rewrite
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
