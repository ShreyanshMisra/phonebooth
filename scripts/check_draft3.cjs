// Local QA. Run with Playwright on NODE_PATH and a local Chrome installation.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const path = require("node:path");
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    for (const width of [320, 375, 390, 768, 1024, 1360, 1440]) {
      for (const kind of ["preview", "companion", "notebook"]) {
        const page = await browser.newPage({
          viewport: { width, height: 880 },
          reducedMotion: "reduce",
        });
        const errors = [];
        page.on("pageerror", (e) => errors.push(e.message));
        await page.route(/^https?:/, (r) => r.abort());
        const file =
          kind === "notebook"
            ? process.argv[2]
            : "submission/" + kind + ".html";
        await page.goto(pathToFileURL(path.resolve(file)).href);
        await page.waitForSelector("h1", { timeout: 6000 });
        await page.evaluate(() => document.fonts.ready);
        const measure = await page.evaluate(() => ({
          width: document.body.scrollWidth,
          titleLines: Math.round(
            document.querySelector("h1").offsetHeight /
              parseFloat(
                getComputedStyle(document.querySelector("h1")).lineHeight,
              ),
          ),
          words: (document.querySelector("main") || document.body).innerText
            .trim()
            .split(/\s+/).length,
          figures: document.querySelectorAll("figcaption").length,
          tables: document.querySelectorAll("table").length,
          invalid: /\b(NaN|undefined|None|null|verification)\b/i.test(
            document.body.innerText,
          ),
          broken: [...document.images].some((i) => !i.naturalWidth),
        }));
        console.log(kind, width, measure);
        assert.ok(
          measure.width <= width && !measure.invalid && !measure.broken,
        );
        if (kind !== "notebook" && width >= 390)
          assert.equal(measure.titleLines, 1);
        if (kind !== "companion") {
          assert.equal(measure.figures, 6);
          assert.equal(measure.tables, 2);
          assert.ok(measure.words > 1750 && measure.words <= 1850);
        } else {
          await page.evaluate(() =>
            document
              .querySelectorAll("details")
              .forEach((el) => (el.open = true)),
          );
          const tables = await page.evaluate(() =>
            Array.from(
              document.querySelectorAll(".matrices .table-scroll"),
              (t) => [t.clientWidth, t.scrollWidth],
            ),
          );
          const decimals = await page.evaluate(
            () => document.body.innerText.match(/\d+\.\d{8,}/g) ?? [],
          );
          console.log(
            "report tables",
            width,
            tables,
            "float artifacts",
            decimals,
          );
          assert.deepEqual(decimals, []);
          assert.ok(
            tables.length >= 8 &&
              tables.every(([cw, sw]) => cw > 0 && sw <= cw + 1),
          );
          if (width === 375)
            for (const id of ["#models", "#evidence"]) {
              const card = page.locator(id + " .table-scroll").first();
              await card.screenshot({
                path: path.join(
                  require("node:os").tmpdir(),
                  "phonebooth-375-" + id.slice(1) + ".png",
                ),
              });
            }
          const lab = page.locator("#drill-lab");
          assert.equal(await lab.locator("output").innerText(), "3.60 s");
          await lab
            .getByRole("button", { name: "Four-Bag Agility", exact: true })
            .click();
          const slider = page.getByLabel("Replay time");
          const seek = (t) =>
            slider.evaluate((e, t) => {
              Object.getOwnPropertyDescriptor(
                HTMLInputElement.prototype,
                "value",
              ).set.call(e, String(t));
              e.dispatchEvent(new Event("input", { bubbles: true }));
            }, t);
          await seek(0.8);
          await page
            .locator(".telemetry")
            .getByText(/Excluded frame/)
            .first()
            .waitFor({ timeout: 2000 });
          await seek(10.1);
          await page
            .locator(".telemetry")
            .getByText(/Complete/)
            .first()
            .waitFor({ timeout: 2000 });
          await page.getByLabel("Decision sample").selectOption("missing");
          await page
            .getByLabel("Quarter", { exact: true })
            .selectOption("bottom");
          await page.getByLabel("Minimum opportunities").selectOption("20");
          await page.getByPlaceholder("Find a prospect").fill("Sweat");
          await page
            .locator("#models table")
            .first()
            .getByText("38/424 (8.96%)")
            .waitFor({ state: "attached", timeout: 2000 });
          await page
            .locator("#models table")
            .first()
            .getByRole("button", { name: "Load A", exact: true })
            .click();
          await page.getByRole("button", { name: "Play", exact: true }).click();
          await page.waitForTimeout(380);
          assert.ok(
            parseFloat(await page.locator("output").first().innerText()) > 0,
          );
          await page
            .getByRole("button", { name: "Pause", exact: true })
            .click();
          await page.evaluate(() =>
            document
              .querySelectorAll("details")
              .forEach((el) => (el.open = true)),
          );
          assert.equal(
            await page.evaluate(() => document.body.scrollWidth),
            width,
          );
        }
        assert.deepEqual(errors, []);
        await page.close();
      }
    }
    const grid = await browser.newPage({
      viewport: { width: 2048, height: 1850 },
    });
    await grid.goto(
      pathToFileURL(path.resolve("submission/preview.html")).href,
    );
    await grid.addStyleTag({
      content:
        "main{display:grid;grid-template-columns:1fr 1fr;gap:12px;max-width:none;padding:12px}main>:not(figure),figcaption{display:none}figure{border:1px solid #bfbcb2;margin:0!important;overflow:hidden}figure img{display:block;min-width:0;width:100%}body{background:#eae7df}",
    });
    await grid.waitForTimeout(7540);
    await grid.locator("main").screenshot({ path: "docs/draft4_figures.png" });
  } finally {
    await browser.close();
  }
})();
