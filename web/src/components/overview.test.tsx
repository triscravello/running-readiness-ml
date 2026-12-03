// @vitest-environment jsdom
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { FixtureBanner } from "./fixture-banner";
import { Overview } from "./overview";
import { SiteHeader } from "./site-header";

afterEach(cleanup);

it("renders the overview with one level-1 heading and labelled sections", () => {
  render(<Overview />);
  expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
  for (const name of ["Available now and planned", "Model inputs", "Development-only limitations"]) {
    expect(screen.getByRole("region", { name })).toBeDefined();
  }
});

it("shows the governing notice verbatim", () => {
  render(<Overview />);
  expect(screen.getByRole("note").textContent).toBe("Synthetic educational feature experiment, not a validated coaching system.");
});

it("indicates fixture mode without implying a backend", () => {
  render(<FixtureBanner />);
  const banner = screen.getByRole("complementary", { name: "Data mode" });
  expect(banner.textContent).toContain("Fixture mode");
  expect(banner.textContent).toContain("Synthetic sample data; no model is running.");
  expect(banner.textContent).not.toMatch(/connected|healthy|live/i);
});

it("marks prediction and explanation available in fixture mode and comparison planned", () => {
  render(<Overview />);
  const region = screen.getByRole("region", { name: "Available now and planned" });
  expect(within(region).getAllByText("Planned")).toHaveLength(1);
  expect(within(region).getAllByText("Available in fixture mode")).toHaveLength(2);
  expect(region.textContent).toContain("Available: this overview, plus prediction and explanation in fixture mode.");
  const links = within(region).getAllByRole("link");
  expect(links.map((link) => link.getAttribute("href"))).toEqual(["/predict", "/explain"]);
});

it("links only to implemented destinations", () => {
  render(<SiteHeader />);
  const targets = screen.getAllByRole("link").map((link) => link.getAttribute("href"));
  expect(targets).toEqual(["#main", "/", "/predict", "/explain"]);
});
