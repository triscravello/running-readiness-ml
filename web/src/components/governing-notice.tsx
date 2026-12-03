export const GOVERNING_NOTICE = "Synthetic educational feature experiment, not a validated coaching system.";

export function SiteFooter() {
  return (
    <footer className="border-t border-slate-200 bg-white">
      <p className="mx-auto max-w-5xl px-4 py-4 text-sm text-slate-700">
        Development-only. No medical advice, training prescription or injury diagnosis.
      </p>
    </footer>
  );
}

export function GoverningNotice() {
  return (
    <p role="note" className="border-l-4 border-slate-900 bg-white px-4 py-3 font-semibold text-slate-900">
      {GOVERNING_NOTICE}
    </p>
  );
}
