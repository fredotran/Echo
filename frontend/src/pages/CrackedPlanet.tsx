import './cracked-planet.css';

/** Broken planet marking errors, drawn in the current text color. */
export function CrackedPlanet({ className = '' }: { className?: string }) {
  return (
    <svg className={`cracked-planet ${className}`} viewBox="0 0 100 100" aria-hidden="true">
      <path className="crack-orbit" d="M12 66C-2 82 30 80 60 64M72 57C96 42 104 24 84 28" />
      <path className="crack-left" d="M54 18A32 32 0 0 0 50 82L43 63 57 49 45 36Z" />
      <path className="crack-right" d="M54 18A32 32 0 0 1 50 82L43 63 57 49 45 36Z" />
      <path className="crack-shards" d="M60 4l6 5-7 3zM36 90l7 1-4 6zM88 64l6 2-5 5z" />
    </svg>
  );
}
