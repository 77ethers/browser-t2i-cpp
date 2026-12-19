import subprocess
import time
import sys
import json
from playwright.sync_api import sync_playwright

def main():
    srv = subprocess.Popen(
        ["node", "/home/antigravity/browser-t2i-cpp/web/server.mjs"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(0.8)
    console_errors = []
    page_errors = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                    "--enable-features=WebAssemblyRelaxedSimd",
                ],
            )
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            page.goto("http://127.0.0.1:8787/", wait_until="networkidle", timeout=20000)
            page.wait_for_function("window.__bt2iReady === true && window.__lastBt2iResult !== undefined", timeout=25000)

            iso = page.evaluate("window.crossOriginIsolated")
            sab = page.evaluate("typeof SharedArrayBuffer !== 'undefined'")
            print(f"[Browser] crossOriginIsolated={iso}, SharedArrayBuffer={sab}")
            assert iso is True, "crossOriginIsolated must be True!"
            assert sab is True, "SharedArrayBuffer must be available!"

            # Test all 3 precision tiers on scene-micro inside real Chromium CPU Wasm!
            for prec in ["fp32", "w8a7", "ternary"]:
                page.select_option("#precisionSel", prec)
                page.wait_for_function(
                    f"window.__lastBt2iResult && window.__lastBt2iResult.model === 'scene_micro_{prec}.bt2i'",
                    timeout=15000,
                )
                r = page.evaluate("window.__lastBt2iResult")
                px_stats = page.evaluate("""() => {
                    const c = document.getElementById('outCanvas');
                    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                    let sumR=0, sumG=0, sumB=0, topR=0, botB=0;
                    const half = c.height / 2;
                    for (let y=0; y<c.height; y++) for (let x=0; x<c.width; x++) {
                        const i=(y*c.width+x)*4;
                        sumR+=d[i]; sumG+=d[i+1]; sumB+=d[i+2];
                        if (y < half) topR += d[i]; else botB += d[i+2];
                    }
                    const n = c.width * c.height;
                    return { w: c.width, h: c.height, meanR: sumR/n, meanG: sumG/n, meanB: sumB/n, topR: topR/(n/2), botB: botB/(n/2) };
                }""")
                print(f"[Chromium scene-micro {prec:7s}] {r['total_us']/1000:.2f} ms ({r['threads']}T) | meanRGB=({px_stats['meanR']:.1f},{px_stats['meanG']:.1f},{px_stats['meanB']:.1f}) | topR={px_stats['topR']:.1f} botB={px_stats['botB']:.1f}")
                assert px_stats["meanR"] + px_stats["meanG"] + px_stats["meanB"] > 40, "Blank/black canvas!"

            # Save screenshot on scene-micro ternary preset
            page.select_option("#precisionSel", "ternary")
            page.wait_for_function("window.__lastBt2iResult.model === 'scene_micro_ternary.bt2i'", timeout=15000)
            time.sleep(0.3)
            page.screenshot(path="/home/antigravity/browser-t2i-cpp/build/browser_e2e_scene.png", full_page=True)

            # Switch to Base-120M 512x512 Ternary benchmark inside real Chromium!
            page.click("#tabBase")
            page.wait_for_function(
                "window.__lastBt2iResult && window.__lastBt2iResult.model === 'base_120m_ternary.bt2i'",
                timeout=60000,
            )
            r_base = page.evaluate("window.__lastBt2iResult")
            print(f"[Chromium Base-120M Ternary 512x512] {r_base['total_us']/1000:.1f} ms ({r_base['threads']}T) | peak_arena={r_base['peak_arena_bytes']/1048576:.2f} MB")
            time.sleep(0.3)
            page.screenshot(path="/home/antigravity/browser-t2i-cpp/build/browser_e2e_base120m.png", full_page=True)

            browser.close()
    finally:
        srv.terminate()
        srv.wait(timeout=5)

    if console_errors or page_errors:
        print("Console errors:", console_errors, file=sys.stderr)
        print("Page errors:", page_errors, file=sys.stderr)
        sys.exit(1)
    print("[PASS] Playwright Chromium E2E test passed with 0 errors!")

if __name__ == "__main__":
    main()
