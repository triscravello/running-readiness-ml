import { expect, test, type Page } from "@playwright/test";

const external: string[] = [];
const urls: string[] = [];
const errors: string[] = [];

test.beforeEach(async ({ page }) => {
  external.length = urls.length = errors.length = 0;
  page.on("request", (request) => {
    urls.push(request.url());
    if (new URL(request.url()).hostname !== "127.0.0.1") external.push(request.url());
  });
  page.on("console", (message) => ["error", "warning"].includes(message.type()) && errors.push(message.text()));
});
test.afterEach(async ({ page, context }) => {
  expect(external).toEqual([]);
  expect(errors).toEqual([]);
  expect(urls.filter((url) => /weekly|sleep|resting|soreness|injury/.test(url))).toEqual([]);
  expect(new URL(page.url()).search).toBe("");
  expect(await page.evaluate(() => [localStorage.length, sessionStorage.length, document.cookie])).toEqual([0, 0, ""]);
  expect(await context.cookies()).toEqual([]);
});

const open = (page: Page) => page.goto("/scenarios", { waitUntil: "networkidle" });
const pair = (page: Page, id: string) => page.getByLabel("Supported fixture pair").selectOption(id);
const submit = (page: Page) => page.getByRole("button", { name: "Compare fixtures" }).click();
const table = (page: Page, name: string) => page.getByRole("table", { name, exact: true });
const chart = (page: Page) => page.getByTestId("comparison-chart");
const status = (page: Page) => page.getByRole("status", { name: "Request status" });

/** The zero line, drawn bars and label extents as actually laid out. */
async function geometry(page: Page) {
  const line = chart(page).locator(".recharts-reference-line line");
  await expect(line).toHaveCount(1);
  const box = (await line.boundingBox())!;
  expect(box.height).toBeGreaterThan(100);
  const frame = (await chart(page).boundingBox())!;
  const labels = await chart(page).locator("svg text").evaluateAll((texts) => texts.map((t) => t.getBoundingClientRect()).map((b) => [b.left, b.right]));
  for (const [left, right] of labels) {
    expect(left).toBeGreaterThanOrEqual(frame.x - 0.5);
    expect(right).toBeLessThanOrEqual(frame.x + frame.width + 0.5);
  }
  const bars = await chart(page).locator("path[data-feature]").evaluateAll((paths) =>
    paths.map((path) => {
      const b = path.getBoundingClientRect();
      return { feature: path.getAttribute("data-feature"), series: path.getAttribute("data-series"), sign: Number(path.getAttribute("data-sign")), left: b.left, right: b.right, top: b.top, width: b.width };
    }),
  );
  return { zero: box.x + box.width / 2, bars, frame };
}

const anchored = ({ zero, bars }: Awaited<ReturnType<typeof geometry>>) => {
  for (const bar of bars.filter((b) => b.sign !== 0)) {
    expect(Math.abs((bar.sign > 0 ? bar.left : bar.right) - zero)).toBeLessThan(1.5);
  }
};

test("navigates to the scenario route", async ({ page }) => {
  await page.goto("/", { waitUntil: "networkidle" });
  await page.getByRole("link", { name: "Open the scenario comparison" }).click();
  await expect(page).toHaveURL(/\/scenarios$/);
  await expect(page.getByRole("heading", { level: 1, name: "Scenario comparison" })).toBeVisible();
  await expect(page.getByRole("link", { name: "Scenarios", exact: true })).toHaveAttribute("aria-current", "page");
  await expect(page.getByText("Synthetic sample data; no model is running.")).toBeVisible();
  await expect(page.getByText("Synthetic educational feature experiment, not a validated coaching system.")).toBeVisible();
});

test("draws paired attributions and returned ranked differences", async ({ page }, info) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await open(page);
  await pair(page, "decision_change");
  await submit(page);
  await expect(table(page, "Model outputs by scenario")).toContainText("+0.6682");
  await expect(table(page, "Input values by feature").getByRole("row").nth(1)).toContainText("2842+14");

  await expect(chart(page).locator("path[data-feature]")).toHaveCount(10);
  const paired = await geometry(page);
  anchored(paired);
  const weekly = paired.bars.filter((b) => b.feature === "weekly_km_to_date");
  const original = weekly.find((b) => b.series === "original")!;
  const modified = weekly.find((b) => b.series === "modified")!;
  expect(original.top).toBeLessThan(modified.top);
  // Shared scale: -0.15 and +0.25 have widths in that ratio.
  expect(original.width / modified.width).toBeCloseTo(0.6, 1);
  await page.screenshot({ path: info.outputPath("scenarios-paired-1280.png"), fullPage: true });

  await page.getByLabel("Chart view").selectOption("difference");
  await page.getByLabel("Display order").selectOption("ranked");
  await expect(table(page, "Attributions by feature").getByRole("row").nth(1)).toContainText("Soreness score, eveningRank 1");
  await expect(chart(page).locator("path[data-feature]")).toHaveCount(5);
  const ranked = await geometry(page);
  anchored(ranked);
  expect([...ranked.bars].sort((a, b) => a.top - b.top).map((b) => b.feature)).toEqual([
    "soreness_score_evening", "sleep_hours_last_night", "resting_hr_morning", "weekly_km_to_date", "prior_injury",
  ]);
});

test("represents zero differences from the small-change and identical fixtures", async ({ page }, info) => {
  await open(page);
  await pair(page, "small_change");
  await submit(page);
  await page.getByLabel("Chart view").selectOption("difference");
  await expect(chart(page).locator("path[data-feature]")).toHaveCount(1);
  const small = await geometry(page);
  anchored(small);
  expect(small.bars[0].feature).toBe("weekly_km_to_date");
  expect(small.bars[0].width).toBeGreaterThan(0);
  await expect(chart(page).locator("svg")).toContainText("Prior injury flag0.0000");
  await expect(table(page, "Attributions by feature").getByRole("row")).toHaveCount(6);
  await expect(table(page, "Direction labels by feature").getByRole("row").nth(1)).toContainText("toward_class_1");

  await pair(page, "identical");
  await submit(page);
  await page.getByLabel("Chart view").selectOption("difference");
  await expect(chart(page)).toHaveAttribute("data-limit", "1");
  await geometry(page);
  await expect(chart(page).locator("path[data-feature]")).toHaveCount(0);
  await expect(chart(page).locator("svg text").filter({ hasText: /^(-1|0|1)$/ })).toHaveText(["-1", "0", "1"]);
  for (const name of ["Weekly km to date", "Sleep hours last night", "Resting HR, morning", "Soreness score, evening", "Prior injury flag"]) {
    await expect(chart(page).locator("svg")).toContainText(`${name}0.0000`);
  }
  await expect(page.getByText(/No features are ranked/)).toBeVisible();
  await page.screenshot({ path: info.outputPath("scenarios-identical.png"), fullPage: true });
});

test("blocks bad input on either side and reports unsupported pairs", async ({ page }) => {
  await open(page);
  await pair(page, "small_change");
  await page.getByRole("textbox", { name: "Original Weekly km to date" }).fill("abc");
  await submit(page);
  await expect(status(page)).toContainText("original input is invalid");
  await expect(page.getByRole("textbox", { name: "Original Weekly km to date" })).toBeFocused();
  await pair(page, "small_change");
  await page.getByRole("textbox", { name: "Modified Weekly km to date" }).fill("60");
  await submit(page);
  await expect(status(page)).toContainText("modified input is outside the explanation domain");
  await expect(page.getByRole("textbox", { name: "Modified Weekly km to date" })).toBeFocused();
  await page.getByRole("textbox", { name: "Modified Weekly km to date" }).fill("30");
  await submit(page);
  await expect(page.getByRole("heading", { name: "No fixture available" })).toBeVisible();
  await expect(chart(page)).toHaveCount(0);
});

test("copy, swap and reset clear the previous result", async ({ page }) => {
  await open(page);
  for (const action of ["Copy original to modified", "Swap scenarios", "Reset"]) {
    await pair(page, "small_change");
    await submit(page);
    await expect(chart(page)).toBeVisible();
    await page.getByRole("button", { name: action }).click();
    await expect(chart(page)).toHaveCount(0);
  }
});

test("works by keyboard at 360px without overflow or clipped cells", async ({ page }, info) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await open(page);
  await page.getByLabel("Supported fixture pair").focus();
  await page.keyboard.type("Decision");
  await page.getByRole("button", { name: "Compare fixtures" }).focus();
  await page.keyboard.press("Enter");
  await expect(chart(page)).toBeVisible();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Copy original to modified" })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Swap scenarios" })).toBeFocused();
  await expect(chart(page).locator("path[data-feature]")).toHaveCount(10);
  anchored(await geometry(page));
  await chart(page).screenshot({ path: info.outputPath("paired-chart-360.png") });
  await page.getByLabel("Chart view").focus();
  await page.keyboard.type("Attribution");
  await expect(chart(page)).toHaveAttribute("data-view", "difference");
  const { frame } = await geometry(page);
  expect(frame.width).toBeLessThanOrEqual(360);
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBeLessThanOrEqual(0);
  const clipped = await page.locator("td, th").evaluateAll((cells) => cells.filter((c) => c.scrollWidth > c.clientWidth + 1).map((c) => c.textContent));
  expect(clipped).toEqual([]);
  // Direction identifiers wrap only after an underscore: at most two lines each.
  const lines = await table(page, "Direction labels by feature").locator("td").evaluateAll((cells) =>
    cells.map((c) => {
      const range = document.createRange();
      range.selectNodeContents(c);
      return new Set([...range.getClientRects()].filter((r) => r.width > 0).map((r) => Math.round(r.top))).size;
    }),
  );
  expect(Math.max(...lines)).toBeLessThanOrEqual(2);
  await table(page, "Direction labels by feature").screenshot({ path: info.outputPath("directions-360.png") });
  await table(page, "Input values by feature").screenshot({ path: info.outputPath("inputs-360.png") });
  await page.screenshot({ path: info.outputPath("scenarios-360.png"), fullPage: true });
});
