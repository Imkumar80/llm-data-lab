/** Records in a grid, where the ones that were kept form an L. The same drawing as docs/assets/logo.svg. */
export default function Logo({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" aria-hidden="true" className={`shrink-0 border-2 border-current ${className}`}>
      <rect width="32" height="32" fill="#1414ff" />
      <rect x="4" y="4" width="7" height="7" fill="#fff" />
      <rect x="12.5" y="4" width="7" height="7" fill="#fff" fillOpacity="0.25" />
      <rect x="21" y="4" width="7" height="7" fill="#fff" fillOpacity="0.25" />
      <rect x="4" y="12.5" width="7" height="7" fill="#fff" />
      <rect x="12.5" y="12.5" width="7" height="7" fill="#fff" fillOpacity="0.25" />
      <rect x="21" y="12.5" width="7" height="7" fill="#fff" fillOpacity="0.25" />
      <rect x="4" y="21" width="7" height="7" fill="#fff" />
      <rect x="12.5" y="21" width="7" height="7" fill="#fff" />
      <rect x="21" y="21" width="7" height="7" fill="#dcff4f" />
    </svg>
  );
}
