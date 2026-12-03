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

const open = (page: Page) => page.goto("/explain", { waitUntil: "networkidle" });
const preset = (page: Page, id: string) => page.getByLabel("Synthetic preset").selectOption(id);
const submit = (page: Page) => page.getByRole("button", { name: "Get fixture explanation" }).click();
const table = (page: Page) => page.getByRole("table", { name: "Attribution by feature" });
const overflow = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

/** Bar boxes and the zero line's x position, as actually laid out. */
async function geometry(page: Page) {
  const chart = page.getByTestId("attribution-chart");
  await expect(chart.locator("path[data-feature]")).toHaveCount(5);
  const zero = (await chart.locator(".recharts-reference-line line").boundingBox())!;
  const frame = (await chart.boundingBox())!;
  const bars = await chart.locator("path[data-feature]").evaluateAll((paths) =>
    paths.map((path) => {
      const box = path.getBoundingClientRect();
      return { feature: path.getAttribute("data-feature"), sign: Number(path.getAttribute("data-sign")), left: box.left, right: box.right, width: box.width };
    }),
  );
  const labels = await chart.locator("svg text").evaluateAll((texts) => texts.map((t) => t.getBoundingClientRect()).map((b) => [b.left, b.right]));
  for (const [left, right] of labels) {
    expect(left).toBeGreaterThanOrEqual(frame.x - 0.5);
    expect(right).toBeLessThanOrEqual(frame.x + frame.width + 0.5);
  }
  return { zero: zero.x + zero.width / 2, bars, frame };
}

test("navigates to the explanation route", async ({ page }) => {
  await page.goto("/", { waitUntil: "networkidle" });
  await page.getByRole("link", { name: "Open the explanation workflow" }).click();
  await expect(page).toHaveURL(/\/explain$/);
  await expect(page.getByRole("heading", { level: 1, name: "Explanation" })).toBeVisible();
  await expect(page.getByRole("link", { name: "Explain", exact: true })).toHaveAttribute("aria-current", "page");
  await expect(page.getByText("Synthetic sample data; no model is running.")).toBeVisible();
  await expect(page.getByText("Synthetic educational feature experiment, not a validated coaching system.")).toBeVisible();
});

test("draws a diverging chart with a matching table and reorders by magnitude", async ({ page }, info) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await open(page);
  // The near-threshold fixture has both signs.
  await preset(page, "near_threshold");
  await submit(page);
  const { zero, bars } = await geometry(page);
  expect(new Set(bars.map((bar) => bar.sign))).toEqual(new Set([1, -1]));
  for (const bar of bars) {
    expect(bar.width).toBeGreaterThan(0);
    if (bar.sign > 0) expect(Math.abs(bar.left - zero)).toBeLessThan(1.5);
    else expect(Math.abs(bar.right - zero)).toBeLessThan(1.5);
  }
  await expect(table(page).getByRole("row")).toHaveCount(6);
  await expect(table(page).getByRole("row").nth(1)).toContainText("+0.0100");
  await page.screenshot({ path: info.outputPath("explain-1280.png"), fullPage: true });

  await page.getByLabel("Display order").selectOption("magnitude");
  const first = ["Prior injury flag", "Sleep hours last night", "Soreness score, evening"];
  for (const [index, name] of first.entries()) {
    await expect(table(page).getByRole("row").nth(index + 1)).toContainText(name);
  }
  const reordered = await geometry(page);
  expect(reordered.bars.map((bar) => bar.feature).slice(0, 2)).toEqual(["prior_injury", "sleep_hours_last_night"]);
});

test("rejects ineligible input and reports unmatched input", async ({ page }) => {
  await open(page);
  await preset(page, "outside_eligibility");
  await submit(page);
  await expect(page.getByRole("status", { name: "Request status" })).toContainText("Not submitted");
  await expect(page.getByRole("textbox", { name: "Weekly km to date" })).toBeFocused();
  await expect(page.getByTestId("attribution-chart")).toHaveCount(0);
  await preset(page, "class0");
  await page.getByRole("textbox", { name: "Weekly km to date" }).fill("30");
  await submit(page);
  await expect(page.getByRole("heading", { name: "No fixture available" })).toBeVisible();
});

test("editing and reset remove the explanation", async ({ page }) => {
  await open(page);
  await preset(page, "class1");
  await submit(page);
  await expect(page.getByTestId("attribution-chart")).toBeVisible();
  await page.getByRole("textbox", { name: "Weekly km to date" }).fill("41");
  await expect(page.getByTestId("attribution-chart")).toHaveCount(0);
  await preset(page, "class1");
  await submit(page);
  await page.getByRole("button", { name: "Reset" }).click();
  await expect(page.getByTestId("attribution-chart")).toHaveCount(0);
});

test("works by keyboard at 360px without overflow or clipped labels", async ({ page }, info) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await open(page);
  await page.getByLabel("Synthetic preset").focus();
  await page.keyboard.type("Near");
  for (let i = 0; i < 6; i += 1) await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Get fixture explanation" })).toBeFocused();
  await page.keyboard.press("Enter");
  const { frame } = await geometry(page);
  expect(frame.width).toBeLessThanOrEqual(360);
  await page.getByLabel("Display order").focus();
  await page.keyboard.type("Largest");
  await expect(table(page).getByRole("row").nth(1)).toContainText("Prior injury flag");
  await page.getByLabel("Feature detail").focus();
  await page.keyboard.type("Sleep");
  await expect(page.getByRole("status", { name: "Selected feature" })).toContainText("Away from the positive-class logit");
  expect(await overflow(page)).toBeLessThanOrEqual(0);
  // Nothing in a table cell is cut off.
  const clipped = await page.locator("td, th").evaluateAll((cells) => cells.filter((c) => c.scrollWidth > c.clientWidth + 1).map((c) => c.textContent));
  expect(clipped).toEqual([]);
  await page.screenshot({ path: info.outputPath("explain-360.png"), fullPage: true });
});
