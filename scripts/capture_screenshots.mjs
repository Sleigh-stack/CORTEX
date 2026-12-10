#!/usr/bin/env node
// Capture CORTEX Studio screenshots from a running server using the Chrome
// DevTools Protocol. Real browser, real wait, no synthetic images.
//
//   node scripts/capture_screenshots.mjs http://127.0.0.1:8000 assets/screenshots

import { spawn } from "node:child_process";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";

const BASE = process.argv[2] ?? "http://127.0.0.1:8000";
const OUT = process.argv[3] ?? "assets/screenshots";
const CHROME =
  process.env.CHROME_PATH ??
  "C:/Program Files/Google/Chrome/Application/chrome.exe";
const PORT = 9333;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitForDevtools() {
  for (let attempt = 0; attempt < 60; attempt += 1) {
    try {
      const response = await fetch(`http://127.0.0.1:${PORT}/json/version`);
      if (response.ok) return;
    } catch {
      /* not up yet */
    }
    await sleep(250);
  }
  throw new Error("Chrome DevTools endpoint did not start");
}

function connect(wsUrl) {
  return new Promise((resolve, reject) => {
    const socket = new WebSocket(wsUrl);
    let nextId = 1;
    const pending = new Map();
    socket.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id && pending.has(message.id)) {
        const { resolve: done, reject: fail } = pending.get(message.id);
        pending.delete(message.id);
        if (message.error) fail(new Error(JSON.stringify(message.error)));
        else done(message.result);
      }
    });
    socket.addEventListener("error", reject);
    socket.addEventListener("open", () => {
      const send = (method, params = {}) =>
        new Promise((done, fail) => {
          const id = nextId++;
          pending.set(id, { resolve: done, reject: fail });
          socket.send(JSON.stringify({ id, method, params }));
        });
      resolve({ send, close: () => socket.close() });
    });
  });
}

async function main() {
  await mkdir(OUT, { recursive: true });
  const profile = path.join(process.env.TEMP ?? ".", `cortex-chrome-${Date.now()}`);
  const chrome = spawn(CHROME, [
    "--headless=new",
    "--disable-gpu",
    "--hide-scrollbars",
    "--no-first-run",
    "--no-default-browser-check",
    `--remote-debugging-port=${PORT}`,
    `--user-data-dir=${profile}`,
    "about:blank",
  ]);
  chrome.on("error", (error) => {
    console.error("Could not launch Chrome:", error.message);
    process.exit(1);
  });

  try {
    await waitForDevtools();
    const target = await (await fetch(`http://127.0.0.1:${PORT}/json/new?${encodeURIComponent(BASE)}`, { method: "PUT" })).json();
    const client = await connect(target.webSocketDebuggerUrl);
    await client.send("Page.enable");
    await client.send("Runtime.enable");
    await client.send("Emulation.setDeviceMetricsOverride", {
      width: 1600,
      height: 1000,
      deviceScaleFactor: 2,
      mobile: false,
    });
    await sleep(2500);

    const shoot = async (name) => {
      const { data } = await client.send("Page.captureScreenshot", { format: "png" });
      const file = path.join(OUT, `${name}.png`);
      await writeFile(file, Buffer.from(data, "base64"));
      console.log("saved", file);
    };

    const clickTab = async (label) => {
      await client.send("Runtime.evaluate", {
        expression: `(() => {
          const tab = [...document.querySelectorAll('.tab')].find(t => t.textContent.trim().toLowerCase().includes('${label}'));
          if (tab) tab.click();
          return Boolean(tab);
        })()`,
      });
      await sleep(1200);
    };

    await shoot("studio-training");

    await client.send("Runtime.evaluate", {
      expression: `(() => {
        const start = [...document.querySelectorAll('.btn')].find(b => b.textContent.includes('start run'));
        if (start) start.click();
        return Boolean(start);
      })()`,
    });
    await sleep(9000);
    await shoot("studio-training-live");

    for (const [label, name] of [["graph", "studio-graph"], ["tensors", "studio-tensors"], ["activations", "studio-activations"], ["benchmarks", "studio-benchmarks"]]) {
      await clickTab(label);
      await shoot(name);
    }

    await client.send("Emulation.setDeviceMetricsOverride", {
      width: 420,
      height: 900,
      deviceScaleFactor: 2,
      mobile: true,
    });
    await sleep(1200);
    await client.send("Page.navigate", { url: BASE });
    await sleep(3000);
    await shoot("studio-mobile");

    client.close();
  } finally {
    chrome.kill();
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
