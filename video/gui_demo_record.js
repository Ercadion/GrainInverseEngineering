// 웹 GUI 시연 자동 녹화: 가짜 커서 + 천천히 타이핑 + 단계 시각 기록 (marks.json)
const { chromium } = require('playwright');
const fs = require('fs');
const CSV = process.argv[2];
const W = 1280, H = 720;
(async () => {
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: W, height: H }, recordVideo: { dir: 'raw', size: { width: 1280, height: 720 } } });
  await ctx.addInitScript(() => {
    window.addEventListener('DOMContentLoaded', () => {
      const c = document.createElement('div');
      c.id = '__cur';
      c.style.cssText = 'position:fixed;left:0;top:0;width:22px;height:22px;z-index:99999;pointer-events:none;transform:translate(-3px,-2px);transition:transform .08s';
      c.innerHTML = '<svg width="22" height="22" viewBox="0 0 22 22"><path d="M2 1 L2 18 L6.5 13.5 L9.5 20.5 L12.5 19.2 L9.6 12.4 L16 12.4 Z" fill="#fff" stroke="#000" stroke-width="1.3"/></svg>';
      document.body.appendChild(c);
      const ring = document.createElement('div');
      ring.style.cssText = 'position:fixed;width:34px;height:34px;border-radius:50%;border:3px solid #ffa53a;z-index:99998;pointer-events:none;opacity:0;transform:translate(-17px,-17px) scale(.4);transition:opacity .35s, transform .35s';
      document.body.appendChild(ring);
      document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
      document.addEventListener('mousedown', e => {
        ring.style.left = e.clientX + 'px'; ring.style.top = e.clientY + 'px';
        ring.style.transition = 'none'; ring.style.opacity = '1'; ring.style.transform = 'translate(-17px,-17px) scale(.4)';
        requestAnimationFrame(() => { ring.style.transition = 'opacity .45s, transform .45s'; ring.style.opacity = '0'; ring.style.transform = 'translate(-17px,-17px) scale(1.3)'; });
      }, true);
    });
  });
  const p = await ctx.newPage();
  const T0 = Date.now(); const marks = {};
  const mark = k => { marks[k] = (Date.now() - T0) / 1000; };
  let mx = W / 2, my = H / 2;
  async function moveTo(sel, dx = 0.5, dy = 0.5) {
    const el = await p.$(sel); if (!el) { console.log('MISSING', sel, await p.$eval('#throatParams', e=>e.innerHTML.length)); } await el.scrollIntoViewIfNeeded(); await p.waitForTimeout(150);
    const bb = await el.boundingBox();
    const x = bb.x + bb.width * dx, y = bb.y + bb.height * dy;
    await p.mouse.move(x, y, { steps: 18 }); mx = x; my = y; await p.waitForTimeout(120);
  }
  async function click(sel, dx, dy) { await moveTo(sel, dx, dy); await p.mouse.down(); await p.mouse.up(); await p.waitForTimeout(250); }
  async function type(sel, text) {
    await click(sel, 0.8, 0.5); await p.fill(sel, ''); await p.type(sel, text, { delay: 90 }); await p.waitForTimeout(250);
  }
  async function choose(sel, value) { await click(sel, 0.8, 0.5); await p.selectOption(sel, value); await p.waitForTimeout(500); }
  await p.goto('http://127.0.0.1:5085'); await p.mouse.move(mx, my); await p.waitForTimeout(1800);
  mark('start');
  await choose('#mode', 'lib');
  mark('input');
  await choose('#tsrc', 'upload');
  await moveTo('#t_file', 0.2, 0.5);
  await p.setInputFiles('#t_file', CSV); await p.waitForTimeout(1200);
  await type('#d_outer', '44');
  await type('#lengths', '74, 74, 74');
  await type('#throat_d', '10.5');
  await p.waitForTimeout(500);
  mark('click');
  await click('#go');
  mark('run');
  for (let i = 0; i < 300; i++) {
    await p.waitForTimeout(500);
    const st = await p.$eval('#stop', e => e.disabled); const t = await p.$eval('#status', e => e.textContent);
    if (st && !t.startsWith('시작')) break;
  }
  mark('done');
  await p.waitForTimeout(600);
  // 결과: 판정 → 그래프 (확대) — 고정 머리줄 높이만큼 내려서 보인다
  const scrollTo = async (sel, off) => { await p.evaluate(([q, o]) => { const e = document.querySelector(q); const y = e.getBoundingClientRect().top + window.scrollY - o; window.scrollTo({ top: y, behavior: 'smooth' }); }, [sel, off]); await p.waitForTimeout(1300); };
  await scrollTo('#out', 60);
  mark('verdict');
  await moveTo('#out', 0.35, 0.06); await p.waitForTimeout(700);
  await moveTo('#out', 0.55, 0.22); await p.waitForTimeout(2200);
  const img = await p.$('#out img');
  if (img) {
    await img.evaluate(e => { const y = e.getBoundingClientRect().top + window.scrollY - 70; window.scrollTo({ top: y, behavior: 'smooth' }); });
    await p.waitForTimeout(1300);
    mark('plots');
    marks.bbox = await img.evaluate(e => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }); await p.waitForTimeout(400);
    await p.waitForTimeout(1000);
    await moveTo('#out img', 0.2, 0.55); await p.waitForTimeout(900);
    await moveTo('#out img', 0.5, 0.55); await p.waitForTimeout(900);
    await moveTo('#out img', 0.86, 0.5); await p.waitForTimeout(1800);
    mark("plots_end");
    await p.waitForTimeout(900);
  }
  // CAD 내보내기 (STEP 끔 — 빠르게)
  mark('cad');
  await scrollTo('#cadgo', 200);
  if (await p.$('#cadstep')) await choose('#cadstep', '0');
  await click('#cadgo');
  for (let i = 0; i < 120; i++) {
    await p.waitForTimeout(500);
    const t = await p.$eval('#cadstatus', e => e.textContent);
    if (/완료|저장|파일|실패/.test(t)) break;
  }
  await p.waitForTimeout(400);
  await scrollTo('#cadstatus', 70);
  await p.waitForTimeout(3500);
  mark('end');
  fs.writeFileSync('marks.json', JSON.stringify(marks, null, 1));
  console.log(JSON.stringify(marks), await p.$eval('#status', e => e.textContent), await p.$eval('#cadstatus', e => e.textContent));
  await p.close(); const v = await p.video().path(); await ctx.close(); await b.close();
  fs.renameSync(v, 'raw.webm');
})();
