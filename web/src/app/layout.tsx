import type { Metadata } from "next";
import type { ReactNode } from "react";
import { FixtureBanner } from "../components/fixture-banner";
import { SiteFooter } from "../components/governing-notice";
import { SiteHeader } from "../components/site-header";
import "./globals.css";

export const metadata: Metadata = {
  title: "Running Readiness: model exploration lab",
  description: "Synthetic educational feature experiment, not a validated coaching system.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="flex min-h-screen flex-col bg-slate-50 font-sans text-slate-900 antialiased">
        <SiteHeader />
        <FixtureBanner />
        <main id="main" tabIndex={-1} className="mx-auto w-full max-w-5xl flex-1 px-4 py-8">
          {children}
        </main>
        <SiteFooter />
      </body>
    </html>
  );
}
