/**
 * Chiaroscuro Eclipse artistic maintenance page for Meiiie (Neko Core).
 * Visual direction: High-contrast cinematic eclipse & anamorphic lens flare inspired by fine-art photography,
 * fused with 2026 Color of the Year — Transformative Teal (#23545B / #2F6364) + Pure White (#FAF9F6).
 * Philosophy: "Nói ít làm nhiều" — radical restraint, living light physics, minimal words.
 */
export function renderMaintenanceHtml(): string {
  return `<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<meta name="theme-color" content="#05090A" />
<title>Meiiie · Đang bảo trì</title>
<meta name="description" content="Meiiie — Đang thành hình." />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@200;300;400&family=Cormorant+Garamond:ital,wght@0,400;0,500;1,400&display=swap" rel="stylesheet" />
<style>
  :root {
    --void: #05090A;
    --teal-deep: #143338;
    --teal: #23545B;
    --teal-glow: #3A8085;
    --white: #FAF9F6;
    --white-soft: rgba(250, 249, 246, 0.56);
    --white-faint: rgba(250, 249, 246, 0.28);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  html, body {
    height: 100%;
    background: var(--void);
    color: var(--white);
    font-family: "Be Vietnam Pro", -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
    overflow: hidden;
  }

  /* Living cinematic eclipse canvas */
  #eclipse {
    position: fixed;
    inset: 0;
    width: 100%;
    height: 100%;
    z-index: 0;
    display: block;
  }

  /* Analog 35mm fine photographic film grain */
  .grain {
    position: fixed;
    inset: -20%;
    width: 140%;
    height: 140%;
    z-index: 1;
    pointer-events: none;
    opacity: 0.085;
    mix-blend-mode: screen;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 240 240' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.82' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  }

  /* Soft vignette framing */
  .vignette {
    position: fixed;
    inset: 0;
    z-index: 1;
    pointer-events: none;
    background: radial-gradient(circle at 50% 48%, transparent 32%, rgba(2, 5, 6, 0.72) 100%);
  }

  .stage {
    position: relative;
    z-index: 2;
    height: 100svh;
    width: 100%;
    padding: clamp(22px, 4.2vw, 44px) clamp(22px, 5vw, 52px);
    display: grid;
    grid-template-rows: auto 1fr auto;
    pointer-events: none;
  }

  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    animation: fadeIn 1.4s cubic-bezier(.2,.8,.2,1) both;
  }

  .wordmark {
    font-family: "Cormorant Garamond", Georgia, serif;
    font-size: 19px;
    font-weight: 500;
    letter-spacing: 0.24em;
    text-transform: uppercase;
    color: rgba(250, 249, 246, 0.86);
  }

  .status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 11px;
    font-weight: 300;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--white-soft);
  }

  .spark {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: var(--white);
    box-shadow: 0 0 10px 2px rgba(96, 186, 190, 0.85), 0 0 22px 4px rgba(35, 84, 91, 0.7);
    animation: pulseLight 3.2s ease-in-out infinite;
  }

  /* Lower-third cinema title placement leaving the glowing eclipse unobstructed */
  .hero {
    align-self: end;
    justify-self: center;
    text-align: center;
    padding-bottom: clamp(18px, 4.5vh, 44px);
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    animation: fadeUp 1.4s 0.25s cubic-bezier(.2,.8,.2,1) both;
  }

  h1 {
    font-family: "Cormorant Garamond", Georgia, serif;
    font-weight: 400;
    font-size: clamp(30px, 4.8vw, 50px);
    line-height: 1.1;
    letter-spacing: 0.02em;
    color: var(--white);
    text-shadow: 0 0 36px rgba(47, 99, 100, 0.48);
  }

  h1 em {
    font-style: italic;
    color: #9ED5D8;
  }

  .sub {
    font-size: clamp(11.5px, 1.3vw, 13px);
    font-weight: 200;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--white-soft);
  }

  footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 10.5px;
    font-weight: 300;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--white-faint);
    animation: fadeIn 1.6s 0.45s cubic-bezier(.2,.8,.2,1) both;
  }

  footer a {
    pointer-events: auto;
    color: var(--white-soft);
    text-decoration: none;
    transition: color .25s ease;
  }

  footer a:hover {
    color: var(--white);
  }

  @keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
  }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  @keyframes pulseLight {
    0%, 100% { opacity: 0.55; transform: scale(0.92); }
    50%      { opacity: 1; transform: scale(1.18); }
  }
</style>
</head>
<body>
  <canvas id="eclipse" aria-hidden="true"></canvas>
  <div class="grain" aria-hidden="true"></div>
  <div class="vignette" aria-hidden="true"></div>

  <main class="stage">
    <header>
      <span class="wordmark">Meiiie</span>
      <span class="status" role="status">
        <span class="spark" aria-hidden="true"></span>
        <span>Đang bảo trì</span>
      </span>
    </header>

    <section class="hero">
      <h1>Đang <em>thành hình.</em></h1>
      <p class="sub">Meiiie 1B · Hẹn sớm trở lại</p>
    </section>

    <footer>
      <span>Neko Core</span>
      <a href="https://github.com/meiiie/Meiiie-LLM" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
    </footer>
  </main>

  <script>
    (function () {
      var canvas = document.getElementById("eclipse");
      if (!canvas) return;
      var ctx = canvas.getContext("2d");
      var w = 0, h = 0, dpr = Math.min(window.devicePixelRatio || 1, 2);

      // Interactive target for subtle chiaroscuro light shift
      var ptrX = 0, ptrY = 0, curX = 0, curY = 0;

      // Photographic dust specks suspended in dark space
      var dust = [];
      for (var i = 0; i < 42; i++) {
        dust.push({
          x: Math.random(),
          y: Math.random(),
          r: Math.random() * 1.15 + 0.25,
          a: Math.random() * 0.28 + 0.05,
          vx: (Math.random() - 0.5) * 0.00008,
          vy: (Math.random() - 0.5) * 0.00008,
          ph: Math.random() * Math.PI * 2
        });
      }

      function resize() {
        w = window.innerWidth;
        h = window.innerHeight;
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      resize();
      window.addEventListener("resize", resize);
      window.addEventListener("pointermove", function (e) {
        ptrX = (e.clientX / Math.max(w, 1) - 0.5) * 2;
        ptrY = (e.clientY / Math.max(h, 1) - 0.5) * 2;
      }, { passive: true });

      function draw(now) {
        var t = now * 0.001;
        curX += (ptrX - curX) * 0.035;
        curY += (ptrY - curY) * 0.035;

        // Deep Transformative Teal nocturnal void
        ctx.fillStyle = "#05090A";
        ctx.fillRect(0, 0, w, h);

        var cx = w * 0.5 + curX * 8;
        var cy = h * 0.44 + curY * 6;
        var R = Math.min(w, h) * (w < 640 ? 0.285 : 0.225);
        var breathe = 1 + Math.sin(t * 0.7) * 0.018;

        // 1. Wide atmospheric Transformative Teal halo behind the ring (shifted slightly right like reference)
        var haloX = cx + R * 0.46;
        var haloY = cy - R * 0.06;
        var halo = ctx.createRadialGradient(haloX, haloY, R * 0.12, haloX, haloY, R * 2.55 * breathe);
        halo.addColorStop(0.0, "rgba(182, 234, 236, 0.30)");
        halo.addColorStop(0.22, "rgba(47, 99, 100, 0.34)");
        halo.addColorStop(0.52, "rgba(24, 62, 68, 0.16)");
        halo.addColorStop(1.0, "rgba(5, 9, 10, 0)");
        ctx.fillStyle = halo;
        ctx.fillRect(0, 0, w, h);

        // 2. Crisp asymmetric eclipse ring — razor-thin on left, blooming pure white + teal on right crescent
        var glowAngle = -0.26 + curY * 0.18 + Math.sin(t * 0.45) * 0.06;

        ctx.save();
        ctx.globalCompositeOperation = "lighter";

        // Outer teal bloom arc on the right crescent
        ctx.beginPath();
        ctx.arc(cx, cy, R, glowAngle - 1.18, glowAngle + 1.38);
        ctx.strokeStyle = "rgba(47, 118, 122, 0.65)";
        ctx.lineWidth = R * 0.12;
        ctx.lineCap = "round";
        ctx.filter = "blur(" + Math.max(10, R * 0.09).toFixed(1) + "px)";
        ctx.stroke();

        // Mid white-teal corona bloom
        ctx.beginPath();
        ctx.arc(cx, cy, R, glowAngle - 0.85, glowAngle + 1.05);
        ctx.strokeStyle = "rgba(220, 247, 248, 0.78)";
        ctx.lineWidth = R * 0.055;
        ctx.filter = "blur(" + Math.max(5, R * 0.042).toFixed(1) + "px)";
        ctx.stroke();

        // Full 360 thin optical glass rim
        ctx.filter = "none";
        var rimGrad = ctx.createLinearGradient(cx - R, cy, cx + R, cy);
        rimGrad.addColorStop(0.0, "rgba(250, 249, 246, 0.36)");
        rimGrad.addColorStop(0.45, "rgba(140, 205, 208, 0.42)");
        rimGrad.addColorStop(0.78, "rgba(250, 249, 246, 0.94)");
        rimGrad.addColorStop(1.0, "rgba(255, 255, 255, 1.0)");
        ctx.beginPath();
        ctx.arc(cx, cy, R, 0, Math.PI * 2);
        ctx.strokeStyle = rimGrad;
        ctx.lineWidth = 1.65;
        ctx.stroke();

        // Pure incandescent inner-right rim crescent (exact photographic overexposure bloom)
        ctx.beginPath();
        ctx.arc(cx, cy, R, glowAngle - 0.72, glowAngle + 0.92);
        ctx.strokeStyle = "rgba(255, 255, 255, 0.98)";
        ctx.lineWidth = Math.max(2.6, R * 0.022);
        ctx.shadowColor = "rgba(210, 248, 250, 0.95)";
        ctx.shadowBlur = Math.max(12, R * 0.11);
        ctx.stroke();

        // Secondary subtle bottom highlight kiss (like thumb contact point in reference)
        ctx.beginPath();
        ctx.arc(cx, cy, R, Math.PI * 0.36, Math.PI * 0.62);
        ctx.strokeStyle = "rgba(240, 250, 250, 0.82)";
        ctx.lineWidth = Math.max(2.0, R * 0.015);
        ctx.shadowColor = "rgba(96, 186, 190, 0.85)";
        ctx.shadowBlur = Math.max(8, R * 0.07);
        ctx.stroke();
        ctx.shadowBlur = 0;

        // 3. Signature left-edge anamorphic horizontal lens flare (just like reference photo)
        var fx = cx - R;
        var fy = cy + R * 0.06 + curY * 4;
        var flareW = Math.min(w * 0.42, R * 2.1) * (0.94 + Math.sin(t * 1.1) * 0.06);

        var hFlare = ctx.createLinearGradient(fx - flareW, fy, fx + flareW * 0.48, fy);
        hFlare.addColorStop(0.0, "rgba(47, 99, 100, 0)");
        hFlare.addColorStop(0.45, "rgba(130, 202, 206, 0.32)");
        hFlare.addColorStop(0.68, "rgba(255, 255, 255, 0.95)");
        hFlare.addColorStop(0.84, "rgba(130, 202, 206, 0.25)");
        hFlare.addColorStop(1.0, "rgba(47, 99, 100, 0)");
        ctx.fillStyle = hFlare;
        ctx.fillRect(fx - flareW, fy - 1.0, flareW * 1.48, 2.0);

        // Soft diffused anamorphic band
        var hBand = ctx.createLinearGradient(fx - flareW * 0.85, fy, fx + flareW * 0.38, fy);
        hBand.addColorStop(0.0, "rgba(35, 84, 91, 0)");
        hBand.addColorStop(0.55, "rgba(86, 166, 170, 0.14)");
        hBand.addColorStop(0.7, "rgba(240, 252, 252, 0.26)");
        hBand.addColorStop(1.0, "rgba(35, 84, 91, 0)");
        ctx.fillStyle = hBand;
        ctx.fillRect(fx - flareW * 0.85, fy - 9, flareW * 1.23, 18);

        // Crisp starburst glint right on the left rim
        var glint = ctx.createRadialGradient(fx, fy, 0, fx, fy, R * 0.16);
        glint.addColorStop(0.0, "rgba(255, 255, 255, 0.95)");
        glint.addColorStop(0.25, "rgba(176, 232, 234, 0.45)");
        glint.addColorStop(1.0, "rgba(35, 84, 91, 0)");
        ctx.fillStyle = glint;
        ctx.beginPath();
        ctx.arc(fx, fy, R * 0.16, 0, Math.PI * 2);
        ctx.fill();

        ctx.restore();

        // 4. Sculptural deep inner void inside the eclipse (preserves mysterious glass-orb depth)
        var inner = ctx.createRadialGradient(cx + R * 0.24, cy - R * 0.08, R * 0.1, cx, cy, R * 0.98);
        inner.addColorStop(0.0, "rgba(10, 22, 24, 0.12)");
        inner.addColorStop(0.68, "rgba(5, 9, 10, 0.42)");
        inner.addColorStop(0.95, "rgba(47, 118, 122, 0.16)");
        inner.addColorStop(1.0, "rgba(255, 255, 255, 0.08)");
        ctx.fillStyle = inner;
        ctx.beginPath();
        ctx.arc(cx, cy, R - 1.5, 0, Math.PI * 2);
        ctx.fill();

        // 5. Fine dust specks floating in dark studio space
        for (var j = 0; j < dust.length; j++) {
          var d = dust[j];
          d.x = (d.x + d.vx + 1) % 1;
          d.y = (d.y + d.vy + 1) % 1;
          var tw = 0.65 + 0.35 * Math.sin(t * 0.9 + d.ph);
          ctx.fillStyle = "rgba(235, 246, 246, " + (d.a * tw).toFixed(3) + ")";
          ctx.beginPath();
          ctx.arc(d.x * w, d.y * h, d.r, 0, Math.PI * 2);
          ctx.fill();
        }

        requestAnimationFrame(draw);
      }

      requestAnimationFrame(draw);
    })();
  </script>
</body>
</html>`;
}
