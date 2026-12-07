const { chromium } = require('../cancer-histology-frontend/node_modules/playwright');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
(async () => {
  const out = path.join(__dirname, '../docs/screenshots');
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch(process.env.BROWSER_CHANNEL ? { channel: process.env.BROWSER_CHANNEL } : {});
  const evidence = { capturedAt: new Date().toISOString(), checks: [], pageErrors: [] };
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    page.on('pageerror', error => evidence.pageErrors.push(error.message));
    await page.goto('http://localhost:3000', { waitUntil: 'domcontentloaded' });
    await page.getByRole('note').waitFor();
    await page.getByText('Model: ready', { exact: false }).waitFor();
    // Trigger viewport animations before taking a full-page screenshot.
    await page.getByText('Historical Training Artifacts', { exact: true }).scrollIntoViewIfNeeded();
    await page.waitForTimeout(1000);
    await page.locator('footer').scrollIntoViewIfNeeded();
    await page.waitForTimeout(1000);
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(1000);
    await page.screenshot({ path: path.join(out, 'desktop.png'), fullPage: true });
    // Exercise the actual sample selector and API without intercepting requests.
    await page.getByRole('combobox').click();
    const sampleResponse = page.waitForResponse(r => r.url().endsWith('/api/predict') && r.request().method() === 'POST');
    await page.getByRole('option').first().click();
    const sample = await sampleResponse;
    assert.equal(sample.status(), 200);
    evidence.sample = await sample.json();
    await page.getByText('Predicted-class score:', { exact: false }).waitFor();
    await page.waitForTimeout(1500);
    // Suppress source specimen IDs in screenshots only; API requests and scores remain real.
    await page.addStyleTag({ content: '.MuiSelect-select[data-capture-label] { position: relative; } .MuiSelect-select[data-capture-label]::after { content: attr(data-capture-label); position: absolute; inset: 0; display: flex; align-items: center; padding-left: 12px; background: white; color: #333; font-size: 14px; pointer-events: none; }' });
    const maskSampleName = () => page.locator('.MuiSelect-select').evaluate(el => { el.dataset.captureLabel = 'BreaKHis demonstration sample'; });
    const unmaskSampleName = () => page.locator('.MuiSelect-select').evaluate(el => { delete el.dataset.captureLabel; });
    assert.notEqual(evidence.sample.predictedLabel, evidence.sample.actualLabel);
    await maskSampleName();
    await page.screenshot({ path: path.join(out, 'false-positive.png'), fullPage: true });
    await unmaskSampleName();
    evidence.falsePositive = evidence.sample;
    evidence.correctExampleAttempts = [];
    let found = false;
    for (let index = 1; index < 10; index++) {
      await page.getByRole('combobox').click();
      const pending = page.waitForResponse(r => r.url().endsWith('/api/predict') && r.request().method() === 'POST');
      await page.getByRole('option').nth(index).click();
      const response = await pending;
      assert.equal(response.status(), 200);
      const prediction = await response.json();
      evidence.correctExampleAttempts.push({ index, ...prediction });
      await page.getByText('Predicted-class score:', { exact: false }).waitFor();
      if (prediction.predictedLabel === prediction.actualLabel) {
        evidence.correctExample = prediction;
        await page.getByText('Correct prediction!', { exact: true }).waitFor();
        await maskSampleName();
        await page.waitForTimeout(1200);
        await page.screenshot({ path: path.join(out, 'prediction.png'), fullPage: true });
        await unmaskSampleName();
        found = true;
        break;
      }
    }
    assert.equal(found, true, 'No correctly classified example among the inspected samples');
    evidence.checks.push('Real sample selection, correct prediction and disclosed false-positive example');
    evidence.screenshotPrivacy = 'Source specimen filename hidden in browser before capture; no prediction values changed';
    // A synthetic white image exercises the advisory intensity warning honestly.
    const dataUrl = await page.evaluate(() => {
      const canvas = document.createElement('canvas'); canvas.width = canvas.height = 224;
      const ctx = canvas.getContext('2d'); ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, 224, 224);
      return canvas.toDataURL('image/png');
    });
    const uploadResponse = page.waitForResponse(r => r.url().endsWith('/api/predict') && r.request().method() === 'POST');
    await page.locator('input[type=file]').setInputFiles({ name: 'synthetic-white-outlier.png', mimeType: 'image/png', buffer: Buffer.from(dataUrl.split(',')[1], 'base64') });
    const upload = await uploadResponse;
    assert.equal(upload.status(), 200);
    evidence.outlier = await upload.json();
    assert.equal(evidence.outlier.input_flagged_as_outlier, true);
    await page.getByRole('alert').filter({ hasText: 'Statistical input outlier' }).waitFor();
    const health = await (await page.request.get('http://localhost:8000/health')).json();
    const stats = await (await page.request.get('http://localhost:8000/stats')).json();
    assert.equal(health.status, 'ready'); assert.ok(stats.total_requests >= 2); assert.ok(stats.outliers_flagged >= 1);
    evidence.health = health; evidence.stats = stats;
    await page.getByText(`Logged predictions: ${stats.total_requests}`, { exact: false }).waitFor();
    await page.waitForTimeout(1000);
    await page.screenshot({ path: path.join(out, 'outlier.png'), fullPage: true });
    await page.getByRole('region', { name: 'Inference monitoring' }).screenshot({ path: path.join(out, 'monitoring.png') });
    evidence.checks.push('Real upload, outlier warning and live SQLite monitoring rendered');
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(500);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
    await page.screenshot({ path: path.join(out, 'mobile.png'), fullPage: true });
    evidence.checks.push('390px mobile viewport has no horizontal overflow');
    assert.deepEqual(evidence.pageErrors, []);
    fs.writeFileSync(path.join(out, 'browser-verification.json'), JSON.stringify(evidence, null, 2) + '\n');
    console.log(JSON.stringify(evidence, null, 2));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
