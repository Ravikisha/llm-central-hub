"use client";

import { useEffect, useId, useState } from "react";

/** Reads an M3 colour role from the page, so the diagram follows light and dark. */
function token(name: string, fallback: string): string {
  if (typeof window === "undefined") return fallback;
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

/** Mermaid diagram on M3 surface and outline roles. Loaded on demand. */
export function Mermaid({ chart, caption }: { chart: string; caption?: string }) {
  const uid = "mmd" + useId().replace(/[^a-zA-Z0-9]/g, "");
  const [svg, setSvg] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    (async () => {
      const mermaid = (await import("mermaid")).default;
      mermaid.initialize({
        startOnLoad: false,
        securityLevel: "strict",
        theme: "base",
        fontFamily: token("--md-font", "Roboto, system-ui, sans-serif"),
        themeVariables: {
          background: token("--md-surface-container-lowest", "#ffffff"),
          primaryColor: token("--md-primary-container", "#dde1ff"),
          primaryBorderColor: token("--md-primary", "#3f4fb8"),
          primaryTextColor: token("--md-on-primary-container", "#00105c"),
          secondaryColor: token("--md-secondary-container", "#e0e1f9"),
          tertiaryColor: token("--md-surface-container-high", "#ece6f0"),
          lineColor: token("--md-on-surface-variant", "#49454f"),
          textColor: token("--md-on-surface", "#1d1b20"),
          mainBkg: token("--md-primary-container", "#dde1ff"),
          nodeBorder: token("--md-primary", "#3f4fb8"),
          clusterBkg: token("--md-surface-container-low", "#f7f2fa"),
          edgeLabelBackground: token("--md-surface-container-lowest", "#ffffff"),
          fontSize: "15px",
        },
      });
      try {
        const { svg } = await mermaid.render(uid, chart);
        if (alive) {
          setSvg(svg);
          setError(null);
        }
      } catch (e) {
        if (alive) setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      alive = false;
    };
  }, [chart, uid]);

  return (
    <figure className="viz viz--diagram">
      <div className="viz__bar">
        <span className="viz__tag">diagram</span>
        <span className="viz__lib">Mermaid</span>
      </div>
      <div className="viz__stage viz__stage--diagram" role="img" aria-label={caption ?? "Diagram"}>
        {error ? <pre className="viz__error">{error}</pre> : <div dangerouslySetInnerHTML={{ __html: svg }} />}
      </div>
      {caption ? <figcaption className="viz__caption">{caption}</figcaption> : null}
    </figure>
  );
}
