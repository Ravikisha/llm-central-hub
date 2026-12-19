"use client";

import { useEffect, useId, useRef, useState } from "react";
import type P5 from "p5";

/**
 * p5.js sketch in a figure panel.
 *
 * Authors write an instance-mode sketch:
 *   function sketch(p, size) { p.setup = ...; p.draw = ...; }
 * `size.width()` and `size.height()` are functions returning the panel size
 * in px. Inside draw, use `p.width` / `p.height` for layout.
 *
 * Theming: sketches are written against one fixed palette (see
 * docs/CONTENT-SPEC.md). The panel maps each palette colour to a CSS token
 * (`--viz-*` in blocks.css) before the sketch runs, so every sketch follows
 * the site's light and dark schemes without changing its code. The generic
 * "sans-serif" font maps to the page's own font for the same reason.
 *
 * The panel pauses itself when scrolled out of view, so a page with many
 * sketches does not keep many draw loops running.
 */

type SketchFn = (p: P5, size: { width: () => number; height: () => number }) => void;
type RGB = [number, number, number];

/** Spec palette (as written in sketches) to the token that replaces it. */
const PALETTE: Array<[string, string]> = [
  ["250,250,251", "--viz-paper"],
  ["255,255,255", "--viz-paper"],
  ["20,24,31", "--viz-ink"],
  ["110,118,129", "--viz-muted"],
  ["150,156,166", "--viz-outline"],
  ["230,232,236", "--viz-soft"],
  ["255,79,31", "--viz-signal"],
  ["36,70,216", "--viz-cobalt"],
  ["14,140,122", "--viz-teal"],
];

const HEX_PALETTE: Record<string, string> = {
  "#fafafb": "--viz-paper",
  "#ffffff": "--viz-paper",
  "#14181f": "--viz-ink",
  "#6e7681": "--viz-muted",
  "#ff4f1f": "--viz-signal",
  "#2446d8": "--viz-cobalt",
  "#0e8c7a": "--viz-teal",
};

function parseColor(value: string): RGB | null {
  const v = value.trim().toLowerCase();
  const hex = v.match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/);
  if (hex) {
    const h = hex[1].length === 3 ? hex[1].replace(/./g, (c) => c + c) : hex[1];
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }
  const rgb = v.match(/^rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/);
  if (rgb) return [Number(rgb[1]), Number(rgb[2]), Number(rgb[3])];
  return null;
}

type Theme = { byKey: Map<string, RGB>; byHex: Map<string, RGB>; font: string | null };

function readTheme(el: HTMLElement): Theme {
  const cs = getComputedStyle(el);
  const token = (name: string) => parseColor(cs.getPropertyValue(name));
  const byKey = new Map<string, RGB>();
  for (const [key, name] of PALETTE) {
    const c = token(name);
    if (c) byKey.set(key, c);
  }
  const byHex = new Map<string, RGB>();
  for (const [hex, name] of Object.entries(HEX_PALETTE)) {
    const c = token(name);
    if (c) byHex.set(hex, c);
  }
  // First family of the page font: the self-hosted Roboto from next/font.
  const family = getComputedStyle(document.body).fontFamily.split(",")[0]?.trim().replace(/^["']|["']$/g, "");
  return { byKey, byHex, font: family || null };
}

/** Rewrite colour arguments that match the spec palette. Others pass through. */
function remap(args: unknown[], theme: Theme): unknown[] {
  const [a, b, c] = args;
  if (typeof a === "number" && typeof b === "number" && typeof c === "number") {
    const hit = theme.byKey.get(`${a},${b},${c}`);
    return hit ? [...hit, ...args.slice(3)] : args;
  }
  // Grey white: (255) or (255, alpha).
  if (a === 255 && args.length <= 2) {
    const hit = theme.byKey.get("255,255,255");
    if (hit) return args.length === 2 ? [...hit, b] : [...hit];
  }
  if (typeof a === "string") {
    const hit = theme.byHex.get(a.trim().toLowerCase());
    if (hit) return [...hit, ...args.slice(1)];
  }
  return args;
}

function applyTheme(p: P5, theme: Theme) {
  const target = p as unknown as Record<string, unknown>;
  for (const name of ["background", "fill", "stroke", "color"]) {
    const orig = target[name];
    if (typeof orig !== "function") continue;
    target[name] = function (...args: unknown[]) {
      return (orig as (...a: unknown[]) => unknown).apply(p, remap(args, theme));
    };
  }
  const origFont = target.textFont;
  if (typeof origFont === "function" && theme.font) {
    target.textFont = function (font?: unknown, ...rest: unknown[]) {
      if (font === undefined) return (origFont as () => unknown).apply(p);
      const f = font === "sans-serif" ? theme.font : font;
      return (origFont as (...a: unknown[]) => unknown).apply(p, [f, ...rest]);
    };
  }
}

function Icon({ name }: { name: "pause" | "play" | "reset" | "hand" }) {
  const paths: Record<typeof name, string> = {
    pause: "M7 5h3v14H7zM14 5h3v14h-3z",
    play: "M8 5v14l11-7z",
    reset:
      "M12 5V2L7 6l5 4V7a5 5 0 1 1-5 5H5a7 7 0 1 0 7-7z",
    hand:
      "M9 11V5.5a1.5 1.5 0 0 1 3 0V10h.5V4.5a1.5 1.5 0 0 1 3 0V10h.5V6.5a1.5 1.5 0 0 1 3 0V14a7 7 0 0 1-7 7h-.6a6 6 0 0 1-4.6-2.2L3.5 14.7a1.5 1.5 0 0 1 2.2-2l3.3 3.3V11z",
  };
  return (
    <svg className="viz__icon" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" focusable="false">
      <path d={paths[name]} fill="currentColor" />
    </svg>
  );
}

export function P5Sketch({
  code,
  title,
  height = 340,
  caption,
}: {
  code: string;
  title?: string;
  height?: number;
  caption?: string;
}) {
  const stage = useRef<HTMLDivElement>(null);
  const inst = useRef<P5 | null>(null);
  const [playing, setPlaying] = useState(true);
  const [ready, setReady] = useState(false);
  const [run, setRun] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const captionId = useId();

  // Rebuild the sketch when the colour scheme changes, so it picks up the new tokens.
  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => setRun((n) => n + 1);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    const el = stage.current;
    if (!el) return;
    let alive = true;
    let instance: P5 | null = null;
    let observer: IntersectionObserver | null = null;
    let resize: ResizeObserver | null = null;
    setReady(false);
    setError(null);

    (async () => {
      const P5Lib = (await import("p5")).default;
      if (!alive) return;
      // Friendly errors fetch translation files from a CDN and log 404s; off for a learning page.
      (P5Lib as unknown as { disableFriendlyErrors: boolean }).disableFriendlyErrors = true;
      let sketch: SketchFn;
      try {
        sketch = new Function(`${code}\nreturn sketch;`)() as SketchFn;
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        return;
      }
      const theme = readTheme(el);
      const size = { width: () => el.clientWidth || 600, height: () => height };
      try {
        instance = new P5Lib((p: P5) => {
          applyTheme(p, theme);
          sketch(p, size);
        }, el);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        return;
      }
      inst.current = instance;
      setReady(true);

      // Pause offscreen; resume when the panel is visible again (unless the reader paused it).
      observer = new IntersectionObserver(([entry]) => {
        if (!instance) return;
        if (entry.isIntersecting && el.dataset.paused !== "true") instance.loop();
        else instance.noLoop();
      });
      observer.observe(el);

      resize = new ResizeObserver(() => {
        if (instance && el.clientWidth > 0) instance.resizeCanvas(el.clientWidth, height);
      });
      resize.observe(el);
    })();

    return () => {
      alive = false;
      observer?.disconnect();
      resize?.disconnect();
      instance?.remove();
      inst.current = null;
    };
  }, [code, height, run]);

  function setPlay(next: boolean) {
    const p = inst.current;
    if (p) {
      if (next) p.loop();
      else p.noLoop();
    }
    setPlaying(next);
  }

  return (
    <figure className="viz viz--sketch" data-ready={ready ? "true" : "false"}>
      <div className="viz__bar">
        <span className="viz__tag">interactive</span>
        <span className="viz__title">{title ?? "Interactive figure"}</span>
        <span className="viz__controls">
          <button
            type="button"
            className="viz__btn viz__btn--icon"
            onClick={() => setPlay(!playing)}
            disabled={!ready}
            aria-pressed={!playing}
          >
            <Icon name={playing ? "pause" : "play"} />
            {playing ? "Pause" : "Play"}
          </button>
          <button
            type="button"
            className="viz__btn viz__btn--icon"
            onClick={() => {
              setPlaying(true);
              setRun((n) => n + 1);
            }}
            disabled={!ready && !error}
          >
            <Icon name="reset" />
            Reset
          </button>
        </span>
      </div>
      <div
        ref={stage}
        className="viz__stage viz__stage--sketch"
        style={{ height }}
        data-paused={playing ? "false" : "true"}
        role="group"
        aria-roledescription="interactive figure"
        aria-label={title ?? "Interactive figure"}
        aria-describedby={caption ? captionId : undefined}
      >
        {!ready && !error ? (
          <div className="viz__loading" aria-hidden="true">
            <span className="viz__loading-bar" />
            <span className="viz__loading-text">Loading figure</span>
          </div>
        ) : null}
        {ready && !playing ? (
          <button type="button" className="viz__paused" onClick={() => setPlay(true)}>
            <Icon name="play" />
            Paused, resume
          </button>
        ) : null}
        {error ? (
          <div className="viz__error" role="alert">
            <strong>This figure could not start.</strong> {error}
          </div>
        ) : null}
      </div>
      {caption ? (
        <figcaption id={captionId} className="viz__caption viz__caption--hint">
          <Icon name="hand" />
          <span>{caption}</span>
        </figcaption>
      ) : null}
    </figure>
  );
}
