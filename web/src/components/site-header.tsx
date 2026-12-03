"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const DESTINATIONS = [
  { href: "/", label: "Overview" },
  { href: "/predict", label: "Predict" },
  { href: "/explain", label: "Explain" },
  { href: "/scenarios", label: "Scenarios" },
];

export function SiteHeader() {
  const pathname = usePathname();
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
        <nav aria-label="Primary" className="flex flex-wrap gap-x-4 gap-y-1 sm:gap-x-5">
          {DESTINATIONS.map(({ href, label }) => {
            const current = pathname === href;
            return (
              <Link
                key={href}
                href={href}
                aria-current={current ? "page" : undefined}
                className={`inline-block border-b-2 py-1 font-medium ${current ? "border-lime-300" : "border-transparent"}`}
              >
                {label}
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
