export function FixtureBanner() {
  return (
    <aside aria-label="Data mode" className="border-b border-amber-300 bg-amber-100 text-amber-950">
      <p className="mx-auto max-w-5xl px-4 py-2 text-sm">
        <strong className="uppercase tracking-wide">Fixture mode</strong>
        <span aria-hidden="true"> · </span>
        <span>Synthetic sample data; no model is running.</span>
      </p>
    </aside>
  );
}
