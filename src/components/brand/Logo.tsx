/** The hub mark: one centre joined to three nodes. Same geometry as app/icon.svg. */
export function Logo({ className }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 48 48" aria-hidden="true" focusable="false">
      <rect width="48" height="48" rx="12" fill="var(--md-primary-container)" />
      <path
        d="M24 25V11M24 25l12.5 8M24 25l-12.5 8"
        stroke="var(--md-on-primary-container)"
        strokeWidth="3.5"
        strokeLinecap="round"
      />
      <circle cx="24" cy="25" r="7" fill="var(--md-primary)" />
      <circle cx="24" cy="11" r="5" fill="#ff4f1f" />
      <circle cx="36.5" cy="33" r="5" fill="var(--md-on-primary-container)" />
      <circle cx="11.5" cy="33" r="5" fill="var(--md-on-primary-container)" />
    </svg>
  );
}
