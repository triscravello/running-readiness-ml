import { expect, test, type Page } from "@playwright/test";

const external: string[] = [];

test.beforeEach(async ({ page }) => {
  external.length = 0;
  page.on("request", (request) => {
    if (new URL(request.url()).hostname !== "127.0.0.1") external.push(request.url());
  });
});
test.afterEach(() => expect(external).toEqual([]));

const open = async (page: Page) => {
  await page.goto("/", { waitUntil: "networkidle" });
};

test("overview loads with the notice and fixture indicator", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (message) => message.type() === "error" && errors.push(message.text()));
  await open(page);
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(page.getByText("Synthetic educational feature experiment, not a validated coaching system.")).toBeVisible();
  await expect(page.getByText("Synthetic sample data; no model is running.")).toBeVisible();
  expect(errors).toEqual([]);
});

test("keyboard reaches the skip link and navigation", async ({ page }) => {
  await open(page);
  const skip = page.getByRole("link", { name: "Skip to main content" });
  await page.keyboard.press("Tab");
  await expect(skip).toBeFocused();
  await expect(skip).toBeInViewport();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "Overview" })).toBeFocused();
  await page.keyboard.press("Shift+Tab");
  await page.keyboard.press("Enter");
  await expect(page.locator("#main")).toBeFocused();
});

for (const width of [360, 1280]) {
  test(`no horizontal overflow at ${width}px`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 800 });
    await open(page);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow).toBeLessThanOrEqual(0);
    await page.screenshot({ path: info.outputPath(`overview-${width}.png`), fullPage: true });
  });
}
