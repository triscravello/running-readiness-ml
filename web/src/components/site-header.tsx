import Link from "next/link";

export function SiteHeader() {
  return (
    <header className="bg-slate-900 text-white">
      <a href="#main" className="sr-only focus:not-sr-only focus:block focus:px-4 focus:py-2">
        Skip to main content
      </a>
      <div className="mx-auto flex max-w-5xl flex-wrap items-end justify-between gap-3 px-4 py-5">
        <div>
          <p className="text-2xl font-bold tracking-tight">Running Readiness</p>
          <p className="text-sm font-medium uppercase tracking-widest text-lime-300">Model exploration lab</p>
        </div>
        <nav aria-label="Primary">
          <Link href="/" aria-current="page" className="inline-block border-b-2 border-lime-300 py-1 font-medium">
            Overview
          </Link>
        </nav>
      </div>
    </header>
  );
}
