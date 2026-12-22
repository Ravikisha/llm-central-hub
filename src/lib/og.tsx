import { ImageResponse } from "next/og";
import { SITE_NAME, SITE_URL } from "@/lib/site";

export const OG_SIZE = { width: 1200, height: 630 };

const MARK = `data:image/svg+xml,${encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"><rect width="48" height="48" rx="12" fill="#2446d8"/><path d="M24 25V11M24 25l12.5 8M24 25l-12.5 8" stroke="#fff" stroke-width="3.5" stroke-linecap="round"/><circle cx="24" cy="25" r="7" fill="#fff"/><circle cx="24" cy="11" r="5" fill="#ff4f1f"/><circle cx="36.5" cy="33" r="5" fill="#fff"/><circle cx="11.5" cy="33" r="5" fill="#fff"/></svg>',
)}`;

/** The 1200x630 card shown when a page is shared. */
export function ogImage(title: string, subtitle: string) {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          padding: 72,
          background: "#14181f",
          color: "#fafafb",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 24, fontSize: 34 }}>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={MARK} width={72} height={72} alt="" />
          <span>{SITE_NAME}</span>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 28 }}>
          <div style={{ fontSize: title.length > 40 ? 60 : 76, lineHeight: 1.1 }}>{title}</div>
          <div style={{ fontSize: 30, lineHeight: 1.4, color: "#b6bdc9" }}>{subtitle}</div>
        </div>
        <div style={{ display: "flex", fontSize: 26, color: "#ff4f1f" }}>{new URL(SITE_URL).host}</div>
      </div>
    ),
    OG_SIZE,
  );
}
