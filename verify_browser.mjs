import { spawn } from "node:child_process";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import assert from "node:assert/strict";

const [file, output] = process.argv.slice(2);
const profile = join(output, "browser-test-profile");
const browser = spawn("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", [
  "--headless=new", "--disable-gpu", "--no-first-run", "--remote-debugging-port=0",
  "--user-data-dir=" + profile, "about:blank",
], { windowsHide: true, stdio: "ignore" });
try {
  let port;
  for (let attempt = 0; attempt < 100 && !port; attempt++) {
    try { [port] = (await readFile(join(profile, "DevToolsActivePort"), "utf8")).split("\n"); }
    catch { await new Promise(resolve => setTimeout(resolve, 50)); }
  }
  assert(port, "No Edge DevTools port");
  const [page] = (await (await fetch("http://127.0.0.1:" + port + "/json")).json()).filter(item => item.type === "page");
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });
  let serial = 0;
  const waiting = new Map();
  socket.addEventListener("message", event => {
    const reply = JSON.parse(event.data);
    if (!reply.id) return;
    const [resolve, reject] = waiting.get(reply.id);
    waiting.delete(reply.id);
    if (reply.error) reject(reply.error);
    else resolve(reply.result);
  });
  function call(method, params = {}) {
    return new Promise((resolve, reject) => {
      const id = ++serial;
      waiting.set(id, [resolve, reject]);
      socket.send(JSON.stringify({ id, method, params }));
    });
  }
  async function evaluate(expression) {
    const reply = await call("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    assert(!reply.exceptionDetails, JSON.stringify(reply.exceptionDetails));
    return reply.result.value;
  }
  const url = pathToFileURL(file).href;
  await call("Page.navigate", { url });
  for (let attempt = 0; attempt < 100; attempt++) {
    if (await evaluate("document.readyState === 'complete' && Boolean(document.getElementById('topic-search'))")) break;
    await new Promise(resolve => setTimeout(resolve, 50));
  }
  assert.equal(await evaluate("location.href"), url);
  assert.equal(await evaluate("[...document.images].every(x => x.complete && x.naturalWidth > 0)"), true);
  assert.equal(await evaluate("document.querySelectorAll('math').length"), 13);
  const search = await evaluate(`(() => {
    const field = document.getElementById('topic-search');
    field.value = 'sustained';
    field.dispatchEvent(new Event('input'));
    const visible = !document.querySelector('#toc-cases').closest('li').hidden;
    const hidden = document.querySelector('#toc-delay').closest('li').hidden;
    field.value = '';
    field.dispatchEvent(new Event('input'));
    return [visible, hidden, !document.querySelector('#toc-delay').closest('li').hidden];
  })()`);
  assert.deepEqual(search, [true, true, true]);
  const anchors = await evaluate(`[...document.querySelectorAll('a[href^="#"]')].every(a => document.querySelector(a.hash))`);
  assert(anchors);
  for (const [width, height, section] of [[1366, 1000, "delay"], [490, 950, "cases"]]) {
    await call("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
    await evaluate(`document.querySelector('#toc-${section}').click(); document.getElementById('${section}').scrollIntoView(); true`);
    assert.equal(await evaluate("location.hash"), "#" + section);
    assert.equal(await evaluate("document.documentElement.scrollWidth <= innerWidth"), true);
    const screenshot = await call("Page.captureScreenshot", { format: "png" });
    await writeFile(join(output, section + "-verified.png"), Buffer.from(screenshot.data, "base64"));
  }
  const pdf = await call("Page.printToPDF", { printBackground: true });
  await writeFile(join(output, "verified-print.pdf"), Buffer.from(pdf.data, "base64"));
  socket.close();
  console.log("Exact file loaded. Both images, 13 MathML expressions, section search, anchors and viewport widths verified. Print PDF rendered.");
} finally {
  browser.kill();
}
