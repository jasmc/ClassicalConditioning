// Render verified SVG documents directly. No external resources or navigation.
const fs = require("node:fs");
const path = require("node:path");
const runtime = process.argv[2];
const {chromium} = require(path.join(runtime, "playwright"));
const {PDFDocument} = require(path.join(runtime, "pdf-lib"));

async function render() {
  const browser = await chromium.launch({channel: "msedge", headless: true});
  try {
    const outputs = {browser: browser.version(), files: {}, frames: {}};
    for (const [name, data] of Object.entries(JSON.parse(fs.readFileSync(0, "utf8")))) {
      const doc = Buffer.from(data, "base64");
      const page = await browser.newPage({deviceScaleFactor: 2, viewport: {width: 1300, height: 1100}});
      await page.route("**/*", route => route.request().url() === "https://local.invalid/proof.svg"
        ? route.fulfill({contentType: "image/svg+xml", body: doc}) : route.abort());
      await page.goto("https://local.invalid/proof.svg");
      const frame = await page.evaluate(async () => {
        await document.fonts.ready;
        const svg = document.documentElement;
        const {width, height} = svg.getBoundingClientRect();
        const rect = element => {
          const b = element.getBoundingClientRect();
          return [b.x, b.y, b.width, b.height];
        };
        const ids = [...svg.querySelectorAll('[id^="layout-data-"],[id^="panel-"],#trial-gap-key')];
        const outside = [...svg.querySelectorAll("text")].filter(element => {
          const [x,y,w,h] = rect(element);
          return w && (x < -0.5 || x+w > width+0.5 || y < -0.5 || y+h > height+0.5);
        }).map(el => el.id || el.textContent);
        return {width, height, outside, axes: Object.fromEntries(ids.map(n => [n.id,rect(n)]))};
      });
      outputs.frames[name] = frame;
      const {width, height} = frame;
      if (!width || !height || frame.outside.length) throw Error(JSON.stringify(frame.outside));
      const png = await page.screenshot({clip: {x: 0, y: 0, width, height}});
      outputs.files[name+".png"] = png.toString("base64");
      const raw = await page.pdf({width: width+"px", height: height+"px", printBackground: true});
      const pdf = await PDFDocument.load(raw);
      if (pdf.getPageCount() !== 1) throw Error("Unexpected pagination: "+name);
      pdf.setTitle("Primary review, 29 December 2026 · "+name);
      outputs.files[name+".pdf"] = Buffer.from(await pdf.save()).toString("base64");
      await page.close();
    }
    process.stdout.write(JSON.stringify(outputs));
  } finally {
    await browser.close();
  }
}
render().catch(e => { console.error(e); process.exitCode = 1; });
