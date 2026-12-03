import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];

const states: Record<string, (page: Page) => Promise<void>> = {
  overview: async (page) => void (await page.goto("/", { waitUntil: "networkidle" })),
  "predict form": async (page) => void (await page.goto("/predict", { waitUntil: "networkidle" })),
  "predict result": async (page) => run(page, "/predict", "Get fixture prediction", "class1"),
  "predict invalid": async (page) => run(page, "/predict", "Get fixture prediction"),
  "explain form": async (page) => void (await page.goto("/explain", { waitUntil: "networkidle" })),
  "explain result": async (page) => run(page, "/explain", "Get fixture explanation", "near_threshold"),
  "explain invalid": async (page) => run(page, "/explain", "Get fixture explanation"),
  "explain ineligible": async (page) => run(page, "/explain", "Get fixture explanation", "outside_eligibility"),
  "scenarios form": async (page) => void (await page.goto("/scenarios", { waitUntil: "networkidle" })),
  "scenarios result": async (page) => compare(page),
  "scenarios differences": async (page) => {
    await compare(page);
    await page.getByLabel("Chart view").selectOption("difference");
  },
  "scenarios invalid": async (page) => run(page, "/scenarios", "Compare fixtures"),
};

async function run(page: Page, route: string, button: string, preset?: string) {
  await page.goto(route, { waitUntil: "networkidle" });
  if (preset) await page.getByLabel("Synthetic preset").selectOption(preset);
  await page.getByRole("button", { name: button }).click();
}

async function compare(page: Page) {
  await page.goto("/scenarios", { waitUntil: "networkidle" });
  await page.getByLabel("Supported fixture pair").selectOption("small_change");
  await page.getByRole("button", { name: "Compare fixtures" }).click();
}

const overflow = (page: Page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

// Automated rules find only some problems. Passing is not a conformance claim.
for (const width of [1280, 360]) {
  test(`automated accessibility scan of every state at ${width}px`, async ({ page }, info) => {
    await page.setViewportSize({ width, height: 800 });
    const findings: string[] = [];
    for (const [name, open] of Object.entries(states)) {
      await open(page);
      const result = await new AxeBuilder({ page }).withTags(TAGS).analyze();
      findings.push(...result.violations.map((v) => `${name}: ${v.id} (${v.impact}) ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`));
      info.annotations.push({
        type: "axe",
        description: `${name}: ${result.passes.length} rules passed, ${result.violations.length} violated, ${result.incomplete.map((i) => `${i.id}x${i.nodes.length}`).join(" ") || "none"} incomplete`,
      });
    }
    await info.attach("axe", { body: info.annotations.map((a) => a.description).join("\n"), contentType: "text/plain" });
    console.log(info.annotations.map((a) => `[axe ${width}] ${a.description}`).join("\n"));
    expect(findings).toEqual([]);
  });
}

// Viewport width only: 320 CSS px is the reflow width for 1280 px at 400%. Browser zoom itself is not exercised.
test("every state reflows at a 320px viewport", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 640 });
  for (const [name, open] of Object.entries(states)) {
    await open(page);
    expect(await overflow(page), name).toBeLessThanOrEqual(0);
    const clipped = await page.locator("td, th").evaluateAll((cells) => cells.filter((c) => c.scrollWidth > c.clientWidth + 1).map((c) => c.textContent));
    expect(clipped, name).toEqual([]);
    const split = await page.locator("td.font-mono").evaluateAll((cells) =>
      cells
        .filter((cell) => /^[+\-−]?[0-9.]+$/.test(cell.textContent!.trim()))
        .filter((cell) => {
          const range = document.createRange();
          range.selectNodeContents(cell);
          return new Set([...range.getClientRects()].map((r) => Math.round(r.top))).size > 1;
        })
        .map((cell) => cell.textContent),
    );
    expect(split, name).toEqual([]);
  }
});

test("each route has a title, a language, one h1, unique IDs and no skipped heading level", async ({ page }) => {
  const titles: string[] = [];
  for (const [name, open] of Object.entries(states)) {
    await open(page);
    await expect(page.locator("html")).toHaveAttribute("lang", "en");
    const { levels, duplicates } = await page.evaluate(() => {
      const ids = [...document.querySelectorAll("[id]")].map((e) => e.id);
      return {
        levels: [...document.querySelectorAll("h1,h2,h3,h4,h5,h6")].map((h) => Number(h.tagName[1])),
        duplicates: ids.filter((id, i) => ids.indexOf(id) !== i),
      };
    });
    expect(duplicates, name).toEqual([]);
    expect(levels.filter((level) => level === 1), name).toHaveLength(1);
    expect(levels.filter((level, i) => level > (levels[i - 1] ?? 0) + 1), name).toEqual([]);
    titles.push(await page.title());
  }
  expect(new Set(titles).size).toBe(4);
});

test("the whole session leaves no storage, database, cache, worker, cookie or external request", async ({ page, context }) => {
  const requests: string[] = [];
  const messages: string[] = [];
  context.on("request", (request) => requests.push(`${request.method()} ${request.url()}`));
  page.on("console", (message) => messages.push(message.text()));
  for (const open of Object.values(states)) {
    await open(page);
    expect(
      await page.evaluate(async () => ({
        local: localStorage.length,
        session: sessionStorage.length,
        cookie: document.cookie,
        databases: (await indexedDB.databases()).length,
        caches: (await caches.keys()).length,
        workers: (await navigator.serviceWorker.getRegistrations()).length,
        query: location.search + location.hash,
      })),
    ).toEqual({ local: 0, session: 0, cookie: "", databases: 0, caches: 0, workers: 0, query: "" });
  }
  expect(await context.cookies()).toEqual([]);
  expect(requests.filter((r) => !r.startsWith("GET http://127.0.0.1:3100/"))).toEqual([]);
  expect(requests.filter((r) => /weekly|sleep|resting|soreness|injury|class[01]|near_threshold/.test(r))).toEqual([]);
  expect(messages).toEqual([]);
});

test("control borders and chart marks meet 3:1 against white", async ({ page }) => {
  await compare(page);
  const ratios = await page.evaluate(() => {
    const context = document.createElement("canvas").getContext("2d", { willReadFrequently: true })!;
    const luminance = (color: string) => {
      context.fillStyle = color;
      context.fillRect(0, 0, 1, 1);
      const [r, g, b] = [...context.getImageData(0, 0, 1, 1).data].slice(0, 3).map((v) => {
        const s = v / 255;
        return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
      });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const ratio = (color: string) => 1.05 / (luminance(color) + 0.05);
    return {
      controls: Math.min(...[...document.querySelectorAll("input, select, form button[type=button]")].map((e) => ratio(getComputedStyle(e).borderTopColor))),
      marks: Math.min(...[...document.querySelectorAll("path[data-feature]")].map((e) => ratio(e.getAttribute("stroke") ?? e.getAttribute("fill")!))),
    };
  });
  expect(ratios.controls).toBeGreaterThanOrEqual(3);
  expect(ratios.marks).toBeGreaterThanOrEqual(3);
});
