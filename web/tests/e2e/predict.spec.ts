import { expect, test, type Page } from "@playwright/test";

const external: string[] = [];
const urls: string[] = [];

test.beforeEach(async ({ page }) => {
  external.length = 0;
  urls.length = 0;
  page.on("request", (request) => {
    urls.push(request.url());
    if (new URL(request.url()).hostname !== "127.0.0.1") external.push(request.url());
  });
});
test.afterEach(() => expect(external).toEqual([]));

const open = (page: Page) => page.goto("/predict", { waitUntil: "networkidle" });
const submit = (page: Page) => page.getByRole("button", { name: "Get fixture prediction" }).click();
const preset = (page: Page, id: string) => page.getByLabel("Synthetic preset").selectOption(id);

test("navigates from the overview to prediction", async ({ page }) => {
  await page.goto("/", { waitUntil: "networkidle" });
  await page.getByRole("link", { name: "Open the prediction workflow" }).click();
  await expect(page).toHaveURL(/\/predict$/);
  await expect(page.getByRole("heading", { level: 1, name: "Prediction" })).toBeVisible();
  await expect(page.getByRole("link", { name: "Predict", exact: true })).toHaveAttribute("aria-current", "page");
  await expect(page.getByText("Synthetic sample data; no model is running.")).toBeVisible();
  await expect(page.getByText("Synthetic educational feature experiment, not a validated coaching system.")).toBeVisible();
});

test("shows a fixture result for a preset and stores nothing", async ({ page, context }) => {
  const errors: string[] = [];
  page.on("console", (message) => message.type() === "error" && errors.push(message.text()));
  await open(page);
  await preset(page, "class1");
  await submit(page);
  await expect(page.getByText("Class 1: needs_recovery_next_day", { exact: true })).toBeVisible();
  await expect(page.getByText("0.8909", { exact: true })).toBeVisible();
  await expect(page).toHaveURL(/\/predict$/);
  expect(urls.filter((url) => url.includes("?") && /weekly|sleep|resting|soreness|injury/.test(url))).toEqual([]);
  expect(await page.evaluate(() => [localStorage.length, sessionStorage.length, document.cookie])).toEqual([0, 0, ""]);
  expect(await context.cookies()).toEqual([]);
  expect(errors).toEqual([]);
});

test("shows field errors for invalid input", async ({ page }) => {
  await open(page);
  await preset(page, "class0");
  const km = page.getByLabel("Weekly km to date");
  await km.fill("lots");
  await submit(page);
  await expect(km).toBeFocused();
  await expect(km).toHaveAttribute("aria-invalid", "true");
  await expect(km).toHaveAccessibleDescription(/Error: Enter a number/);
  await expect(page.getByText("Returned class")).toHaveCount(0);
});

test("reports no fixture for an unmatched input", async ({ page }) => {
  await open(page);
  await preset(page, "class0");
  await page.getByLabel("Weekly km to date").fill("30");
  await submit(page);
  await expect(page.getByRole("heading", { name: "No fixture available" })).toBeVisible();
});

test("editing and reset remove the result", async ({ page }) => {
  await open(page);
  await preset(page, "class0");
  await submit(page);
  await expect(page.getByText("Returned class")).toBeVisible();
  await page.getByLabel("Weekly km to date").fill("29.5");
  await expect(page.getByText("Returned class")).toHaveCount(0);
  await expect(page.getByRole("status")).toHaveText("Inputs changed. The previous result was cleared.");
  await preset(page, "class0");
  await submit(page);
  await page.getByRole("button", { name: "Reset" }).click();
  await expect(page.getByText("Returned class")).toHaveCount(0);
  await expect(page.getByLabel("Weekly km to date")).toHaveValue("");
});

test("works by keyboard at 360px without overflow", async ({ page }, info) => {
  await page.setViewportSize({ width: 360, height: 800 });
  await open(page);
  const select = page.getByLabel("Synthetic preset");
  await select.focus();
  await page.keyboard.type("Near"); // native type-ahead selection
  await expect(page.getByLabel("Weekly km to date")).toHaveValue("33");
  for (const label of ["Weekly km to date", "Sleep hours last night", "Resting HR, morning", "Soreness score, evening", "Prior injury flag"]) {
    await page.keyboard.press("Tab");
    await expect(page.getByLabel(label)).toBeFocused();
  }
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Get fixture prediction" })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByText("0.4975", { exact: true })).toBeVisible();
  const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(await overflow()).toBeLessThanOrEqual(0);
  await page.screenshot({ path: info.outputPath("predict-360.png"), fullPage: true });
});

test("renders the result layout on desktop", async ({ page }, info) => {
  await page.setViewportSize({ width: 1280, height: 900 });
  await open(page);
  await preset(page, "outside_eligibility");
  await submit(page);
  await expect(page.getByText("Returned class")).toBeVisible();
  await page.screenshot({ path: info.outputPath("predict-1280.png"), fullPage: true });
});
