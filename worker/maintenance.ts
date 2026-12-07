/**
 * Ultra-minimalist artistic maintenance page for Meiiie (Neko Core).
 * Palette: 2026 Color of the Year — Transformative Teal (#23545B / #2F6364) + Pantone Cloud Dancer White (#FAF9F6).
 * Philosophy: "Nói ít làm nhiều" — radical negative space, interactive ink-water kinetic art, fewest possible words.
 */
export function renderMaintenanceHtml(): string {
  return `<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<meta name="theme-color" content="#FAF9F6" />
<title>Meiiie · Đang bảo trì</title>
<meta name="description" content="Meiiie — Tạm lặng để sâu hơn." />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@300;400;500&family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;1,400&display=swap" rel="stylesheet" />
<style>
  :root {
    --white: #FAF9F6;          /* Cloud Dancer 2026 */
    --teal-deep: #1E474D;      /* Transformative Teal Deep */
    --teal: #23545B;           /* Transformative Teal 2026 */
    --teal-mid: #2F6364;       /* Transformative Teal Mid */
    --teal-soft: rgba(35, 84, 91, 0.10);
    --teal-hair: rgba(35, 84, 91, 0.14);
    --ink: #162E32;
    --ink-muted: rgba(22, 46, 50, 0.56);
    --ink-faint: rgba(22, 46, 50, 0.36);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  html, body {
    height: 100%;
    background: var(--white);
    color: var(--ink);
    font-family: "Be Vietnam Pro", -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
    overflow: hidden;
  }

  /* Subtle museum-grade paper grain */
  .grain {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 1;
    opacity: 0.04;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  }

  /* Interactive fluid Transformative Teal ripple canvas */
  #rippleCanvas {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    z-index: 0;
    pointer-events: none;
  }

  .stage {
    position: relative;
    z-index: 2;
    height: 100svh;
    width: 100%;
    padding: clamp(22px, 4.2vw, 44px) clamp(22px, 5vw, 52px);
    display: grid;
    grid-template-rows: auto 1fr auto;
    align-items: center;
  }

  /* Whisper-quiet header */
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    animation: fadeIn 1s cubic-bezier(.2,.8,.2,1) both;
  }

  .wordmark {
    font-family: "Cormorant Garamond", Georgia, serif;
    font-size: 21px;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--teal-deep);
  }

  .badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    font-weight: 400;
    letter-spacing: 0.04em;
    color: var(--teal);
  }

  .dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--teal-mid);
    box-shadow: 0 0 0 0 rgba(47, 99, 100, 0.45);
    animation: breatheDot 2.8s ease-in-out infinite;
  }

  /* Centerpiece sculptural art + 6-word poetic statement */
  .center {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: clamp(24px, 4vh, 38px);
    user-select: none;
  }

  .emblem {
    position: relative;
    width: clamp(196px, 34vw, 276px);
    height: clamp(196px, 34vw, 276px);
    display: grid;
    place-items: center;
    cursor: pointer;
    animation: floatIn 1.15s cubic-bezier(.2,.8,.2,1) both;
  }

  .emblem svg {
    width: 100%;
    height: 100%;
    overflow: visible;
  }

  .orb-bg {
    transform-origin: center;
    animation: orbBreathe 6.5s ease-in-out infinite;
  }

  .ring-outer {
    transform-origin: center;
    animation: slowSpin 38s linear infinite;
  }

  .ring-inner {
    transform-origin: center;
    animation: slowSpinRev 26s linear infinite;
  }

  .cat-line {
    stroke-dasharray: 420;
    stroke-dashoffset: 420;
    animation: drawLine 2.1s 0.25s cubic-bezier(.35,0,.15,1) forwards;
  }

  .statement {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    animation: fadeUp 1.1s 0.22s cubic-bezier(.2,.8,.2,1) both;
  }

  h1 {
    font-family: "Cormorant Garamond", Georgia, serif;
    font-weight: 500;
    font-size: clamp(32px, 5.2vw, 54px);
    line-height: 1.12;
    letter-spacing: -0.01em;
    color: var(--teal-deep);
  }

  h1 em {
    font-style: italic;
    font-weight: 400;
    color: var(--teal-mid);
  }

  .sub {
    font-size: clamp(12.5px, 1.4vw, 14px);
    font-weight: 300;
    letter-spacing: 0.03em;
    color: var(--ink-muted);
  }

  /* Whisper-quiet footer */
  footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11.5px;
    font-weight: 400;
    letter-spacing: 0.06em;
    color: var(--ink-faint);
    animation: fadeIn 1.2s 0.4s cubic-bezier(.2,.8,.2,1) both;
  }

  footer a {
    color: var(--teal);
    text-decoration: none;
    opacity: 0.72;
    transition: opacity .2s ease;
  }

  footer a:hover {
    opacity: 1;
  }

  @keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
  }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  @keyframes floatIn {
    from { opacity: 0; transform: scale(0.93); }
    to   { opacity: 1; transform: scale(1); }
  }

  @keyframes breatheDot {
    0%, 100% { box-shadow: 0 0 0 0 rgba(47, 99, 100, 0.42); }
    60%      { box-shadow: 0 0 0 8px rgba(47, 99, 100, 0); }
  }

  @keyframes orbBreathe {
    0%, 100% { transform: scale(1); }
    50%      { transform: scale(1.035); }
  }

  @keyframes slowSpin {
    from { transform: rotate(0deg); }
    to   { transform: rotate(360deg); }
  }

  @keyframes slowSpinRev {
    from { transform: rotate(360deg); }
    to   { transform: rotate(0deg); }
  }

  @keyframes drawLine {
    to { stroke-dashoffset: 0; }
  }
</style>
</head>
<body>
  <canvas id="rippleCanvas" aria-hidden="true"></canvas>
  <div class="grain" aria-hidden="true"></div>

  <main class="stage">
    <header>
      <span class="wordmark">Meiiie</span>
      <span class="badge" role="status">
        <span class="dot" aria-hidden="true"></span>
        <span>Đang bảo trì</span>
      </span>
    </header>

    <section class="center">
      <div class="emblem" id="emblem" title="Chạm nhẹ">
        <svg viewBox="0 0 260 260" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Biểu tượng tối giản Meiiie">
          <defs>
            <radialGradient id="tealOrb" cx="38%" cy="32%" r="68%">
              <stop offset="0%" stop-color="#3A7879"/>
              <stop offset="58%" stop-color="#23545B"/>
              <stop offset="100%" stop-color="#193C42"/>
            </radialGradient>
            <radialGradient id="softHalo" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stop-color="#2F6364" stop-opacity="0.16"/>
              <stop offset="70%" stop-color="#2F6364" stop-opacity="0.04"/>
              <stop offset="100%" stop-color="#2F6364" stop-opacity="0"/>
            </radialGradient>
          </defs>

          <!-- Soft aqueous aura -->
          <circle cx="130" cy="130" r="126" fill="url(#softHalo)"/>

          <!-- Delicate orbital hairlines -->
          <g class="ring-outer">
            <circle cx="130" cy="130" r="112" stroke="#23545B" stroke-opacity="0.18" stroke-width="0.9" stroke-dasharray="2 6"/>
            <circle cx="242" cy="130" r="2.6" fill="#2F6364"/>
          </g>
          <g class="ring-inner">
            <circle cx="130" cy="130" r="95" stroke="#23545B" stroke-opacity="0.22" stroke-width="0.8"/>
            <circle cx="130" cy="35" r="2" fill="#23545B" fill-opacity="0.7"/>
          </g>

          <!-- Solid Transformative Teal sculptural disk -->
          <circle class="orb-bg" cx="130" cy="130" r="78" fill="url(#tealOrb)"/>

          <!-- Minimal continuous single-line white art: serene resting Neko cat -->
          <path class="cat-line"
            d="M90 154
               C90 130 100 112 110 104
               L106 86
               L121 97
               C126 95.5 134 95.5 139 97
               L154 86
               L150 104
               C160 112 170 130 170 154
               C170 164 161 169 148 169
               L116 169
               C102 169 96 162 104 155
               C114 147 140 156 156 162"
            stroke="#FAF9F6"
            stroke-width="2.2"
            stroke-linecap="round"
            stroke-linejoin="round"/>

          <!-- Peaceful closed eyes -->
          <path d="M115 123 Q120 127 125 123" stroke="#FAF9F6" stroke-width="1.8" stroke-linecap="round" opacity="0.9"/>
          <path d="M135 123 Q140 127 145 123" stroke="#FAF9F6" stroke-width="1.8" stroke-linecap="round" opacity="0.9"/>
        </svg>
      </div>

      <div class="statement">
        <h1>Tạm <em>lặng</em> để sâu hơn.</h1>
        <p class="sub">Meiiie 1B đang huấn luyện · Hẹn sớm gặp lại</p>
      </div>
    </section>

    <footer>
      <span>NEKO CORE</span>
      <a href="https://github.com/meiiie/Meiiie-LLM" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
    </footer>
  </main>

  <script>
    (function () {
      var canvas = document.getElementById("rippleCanvas");
      if (!canvas) return;
      var ctx = canvas.getContext("2d");
      var w = 0, h = 0, dpr = Math.min(window.devicePixelRatio || 1, 2);
      var ripples = [];

      function resize() {
        w = window.innerWidth;
        h = window.innerHeight;
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      function addRipple(x, y, maxR) {
        ripples.push({ x: x, y: y, r: 12, maxR: maxR || Math.min(w, h) * 0.42, alpha: 0.22 });
        if (ripples.length > 14) ripples.shift();
      }

      resize();
      window.addEventListener("resize", resize);

      // Gentle ambient ripples radiating from the center
      setInterval(function () {
        addRipple(w * 0.5, h * 0.46, Math.min(w, h) * 0.46);
      }, 3200);
      setTimeout(function () {
        addRipple(w * 0.5, h * 0.46, Math.min(w, h) * 0.44);
      }, 350);

      // Subtle touch/click water ripples for tactile delight
      window.addEventListener("pointerdown", function (e) {
        addRipple(e.clientX, e.clientY, Math.min(w, h) * 0.34);
      });

      function tick() {
        ctx.clearRect(0, 0, w, h);
        for (var i = ripples.length - 1; i >= 0; i--) {
          var rp = ripples[i];
          rp.r += 0.95;
          var progress = rp.r / rp.maxR;
          var a = rp.alpha * (1 - progress) * (1 - progress);
          if (progress >= 1 || a <= 0.002) {
            ripples.splice(i, 1);
            continue;
          }
          ctx.beginPath();
          ctx.arc(rp.x, rp.y, rp.r, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(35, 84, 91, " + a.toFixed(4) + ")";
          ctx.lineWidth = 1.1;
          ctx.stroke();
        }
        requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    })();
  </script>
</body>
</html>`;
}
