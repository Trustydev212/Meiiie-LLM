/**
 * Editorial Vietnamese Literary Atelier maintenance page for Meiiie (Neko Core).
 * Zero external image dependencies, crisp 4K inline SVG art, warm handmade do-paper & crimson seal aesthetic,
 * automatic light/dark adaptation with manual toggle, mobile-first refined layout.
 */
export function renderMaintenanceHtml(): string {
  return `<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<meta name="theme-color" content="#F5EFE6" media="(prefers-color-scheme: light)" />
<meta name="theme-color" content="#12100E" media="(prefers-color-scheme: dark)" />
<title>Meiiie · Đang bảo trì để huấn luyện 1B v4</title>
<meta name="description" content="Meiiie đang tạm bảo trì để dồn toàn bộ GPU cho chặng huấn luyện Meiiie-1B v4 thuần Việt." />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:ital,wght@0,300;0,400;0,500;0,600;1,400&family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,400;1,500&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
<style>
  :root {
    --paper: #F5EFE6;
    --paper-card: rgba(252, 249, 243, 0.82);
    --paper-elev: #EFE7DA;
    --ink: #1B1815;
    --ink-soft: #5A524A;
    --ink-faint: #8C8277;
    --seal: #B93827;
    --seal-soft: rgba(185, 56, 39, 0.11);
    --brass: #9C7847;
    --line: rgba(27, 24, 21, 0.12);
    --line-strong: rgba(27, 24, 21, 0.22);
    --shadow: 0 24px 64px -28px rgba(34, 24, 16, 0.22), 0 2px 8px rgba(34, 24, 16, 0.05);
    --wash-a: rgba(185, 56, 39, 0.075);
    --wash-b: rgba(156, 120, 71, 0.11);
    --svg-stroke: #2A241E;
    --svg-muted: rgba(42, 36, 30, 0.28);
    --svg-fill: #EDE4D6;
    --svg-cat: #231E1A;
  }

  [data-theme="dark"] {
    --paper: #12100E;
    --paper-card: rgba(25, 22, 19, 0.84);
    --paper-elev: #1D1916;
    --ink: #EFE7DB;
    --ink-soft: #B2A697;
    --ink-faint: #7E7367;
    --seal: #DE5B46;
    --seal-soft: rgba(222, 91, 70, 0.16);
    --brass: #C8A16C;
    --line: rgba(239, 231, 219, 0.11);
    --line-strong: rgba(239, 231, 219, 0.22);
    --shadow: 0 28px 72px -24px rgba(0, 0, 0, 0.72), 0 1px 0 rgba(255, 245, 230, 0.04) inset;
    --wash-a: rgba(222, 91, 70, 0.11);
    --wash-b: rgba(200, 161, 108, 0.09);
    --svg-stroke: #E8DEC9;
    --svg-muted: rgba(232, 222, 201, 0.25);
    --svg-fill: #201B17;
    --svg-cat: #E8DEC9;
  }

  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --paper: #12100E;
      --paper-card: rgba(25, 22, 19, 0.84);
      --paper-elev: #1D1916;
      --ink: #EFE7DB;
      --ink-soft: #B2A697;
      --ink-faint: #7E7367;
      --seal: #DE5B46;
      --seal-soft: rgba(222, 91, 70, 0.16);
      --brass: #C8A16C;
      --line: rgba(239, 231, 219, 0.11);
      --line-strong: rgba(239, 231, 219, 0.22);
      --shadow: 0 28px 72px -24px rgba(0, 0, 0, 0.72), 0 1px 0 rgba(255, 245, 230, 0.04) inset;
      --wash-a: rgba(222, 91, 70, 0.11);
      --wash-b: rgba(200, 161, 108, 0.09);
      --svg-stroke: #E8DEC9;
      --svg-muted: rgba(232, 222, 201, 0.25);
      --svg-fill: #201B17;
      --svg-cat: #E8DEC9;
    }
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  html, body {
    min-height: 100%;
    background-color: var(--paper);
    color: var(--ink);
    font-family: "Be Vietnam Pro", -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
    overflow-x: hidden;
  }

  /* Subtle handmade do-paper atmosphere & ink-wash ambient light */
  .backdrop {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background:
      radial-gradient(62vw 58vh at 86% 16%, var(--wash-a), transparent 68%),
      radial-gradient(54vw 50vh at 10% 88%, var(--wash-b), transparent 66%),
      linear-gradient(180deg, transparent 0%, rgba(156, 120, 71, 0.03) 100%);
  }

  .grain {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 1;
    opacity: 0.055;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 220 220' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.88' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  }

  .page {
    position: relative;
    z-index: 2;
    min-height: 100svh;
    max-width: 1120px;
    margin: 0 auto;
    padding: clamp(20px, 4vw, 44px) clamp(18px, 4vw, 40px);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 28px;
  }

  /* Top editorial masthead */
  .masthead {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--line);
    animation: fadeUp 0.7s cubic-bezier(.2,.8,.2,1) both;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }

  .seal-mark {
    width: 34px;
    height: 34px;
    border-radius: 7px;
    border: 1.5px solid var(--seal);
    color: var(--seal);
    background: var(--seal-soft);
    display: grid;
    place-items: center;
    font-family: "Cormorant Garamond", Georgia, serif;
    font-weight: 700;
    font-size: 18px;
    letter-spacing: -0.02em;
    flex-shrink: 0;
  }

  .brand-text {
    display: flex;
    flex-direction: column;
    line-height: 1.15;
  }

  .brand-name {
    font-family: "Cormorant Garamond", Georgia, serif;
    font-weight: 700;
    font-size: 21px;
    letter-spacing: 0.01em;
  }

  .brand-sub {
    font-family: "JetBrains Mono", monospace;
    font-size: 10.5px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--ink-faint);
    margin-top: 2px;
  }

  .top-actions {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .status-chip {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border-radius: 999px;
    border: 1px solid var(--line);
    background: var(--paper-card);
    backdrop-filter: blur(10px);
    font-size: 12px;
    font-weight: 500;
    color: var(--ink-soft);
  }

  .pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--seal);
    box-shadow: 0 0 0 0 var(--seal);
    animation: pulse 2.2s infinite;
  }

  .theme-btn {
    width: 34px;
    height: 34px;
    border-radius: 999px;
    border: 1px solid var(--line);
    background: var(--paper-card);
    color: var(--ink-soft);
    display: grid;
    place-items: center;
    cursor: pointer;
    transition: border-color .2s, color .2s, transform .2s;
  }
  .theme-btn:hover {
    border-color: var(--line-strong);
    color: var(--ink);
    transform: translateY(-1px);
  }

  /* Main asymmetric 2-column atelier layout */
  .atelier {
    display: grid;
    grid-template-columns: minmax(0, 1.12fr) minmax(0, 0.88fr);
    gap: clamp(28px, 5vw, 64px);
    align-items: center;
    padding: clamp(8px, 2vh, 24px) 0;
  }

  .copy {
    display: flex;
    flex-direction: column;
    gap: 22px;
  }

  .kicker {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-family: "JetBrains Mono", monospace;
    font-size: 11.5px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--seal);
    animation: fadeUp 0.75s 0.06s cubic-bezier(.2,.8,.2,1) both;
  }

  .kicker::before {
    content: "";
    width: 24px;
    height: 1px;
    background: var(--seal);
    opacity: 0.75;
  }

  h1 {
    font-family: "Cormorant Garamond", Georgia, serif;
    font-weight: 600;
    font-size: clamp(38px, 5.4vw, 62px);
    line-height: 1.07;
    letter-spacing: -0.015em;
    color: var(--ink);
    animation: fadeUp 0.8s 0.12s cubic-bezier(.2,.8,.2,1) both;
  }

  h1 em {
    font-style: italic;
    font-weight: 500;
    color: var(--seal);
  }

  .lead {
    font-size: clamp(14.5px, 1.5vw, 16px);
    line-height: 1.75;
    color: var(--ink-soft);
    max-width: 52ch;
    animation: fadeUp 0.8s 0.18s cubic-bezier(.2,.8,.2,1) both;
  }

  .lead strong {
    color: var(--ink);
    font-weight: 500;
  }

  /* Editorial specification strip */
  .spec-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    border-top: 1px solid var(--line);
    border-bottom: 1px solid var(--line);
    animation: fadeUp 0.85s 0.24s cubic-bezier(.2,.8,.2,1) both;
  }

  .spec-item {
    padding: 15px 14px 15px 0;
    position: relative;
  }

  .spec-item + .spec-item {
    padding-left: 16px;
    border-left: 1px solid var(--line);
  }

  .spec-k {
    font-family: "JetBrains Mono", monospace;
    font-size: 10.5px;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--ink-faint);
  }

  .spec-v {
    margin-top: 5px;
    font-size: 14px;
    font-weight: 600;
    color: var(--ink);
  }

  .spec-s {
    margin-top: 2px;
    font-size: 12px;
    color: var(--ink-soft);
  }

  /* Actions */
  .actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    animation: fadeUp 0.85s 0.3s cubic-bezier(.2,.8,.2,1) both;
  }

  .btn {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 11px 18px;
    border-radius: 999px;
    font-size: 13.5px;
    font-weight: 500;
    text-decoration: none;
    cursor: pointer;
    transition: transform .22s ease, background-color .22s ease, border-color .22s ease, box-shadow .22s ease;
  }

  .btn-primary {
    background: var(--ink);
    color: var(--paper);
    border: 1px solid var(--ink);
  }
  .btn-primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 24px -10px rgba(0, 0, 0, 0.38);
  }

  .btn-ghost {
    background: var(--paper-card);
    color: var(--ink);
    border: 1px solid var(--line-strong);
  }
  .btn-ghost:hover {
    border-color: var(--ink);
    transform: translateY(-2px);
  }

  /* Right column: Framed Pinterest-grade Literary Ink Artwork */
  .artwork-wrap {
    position: relative;
    animation: fadeUp 0.9s 0.2s cubic-bezier(.2,.8,.2,1) both;
  }

  .art-frame {
    position: relative;
    border-radius: 22px;
    padding: clamp(18px, 3vw, 26px);
    background: var(--paper-card);
    border: 1px solid var(--line);
    box-shadow: var(--shadow);
    backdrop-filter: blur(14px);
    overflow: hidden;
  }

  .art-frame::before {
    content: "";
    position: absolute;
    inset: 10px;
    border-radius: 14px;
    border: 1px solid var(--line);
    pointer-events: none;
  }

  .art-caption-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 4px 6px 14px;
    font-family: "JetBrains Mono", monospace;
    font-size: 10.5px;
    letter-spacing: 0.1em;
    color: var(--ink-faint);
    text-transform: uppercase;
  }

  .art-svg {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 10px;
  }

  .art-caption-bot {
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid var(--line);
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px;
  }

  .poem-note {
    font-family: "Cormorant Garamond", Georgia, serif;
    font-style: italic;
    font-size: 16.5px;
    line-height: 1.45;
    color: var(--ink-soft);
  }

  .stamp-box {
    flex-shrink: 0;
    padding: 5px 8px;
    border: 1.4px solid var(--seal);
    border-radius: 5px;
    color: var(--seal);
    font-family: "JetBrains Mono", monospace;
    font-size: 9.5px;
    line-height: 1.2;
    letter-spacing: 0.08em;
    text-align: center;
    transform: rotate(-3deg);
    background: var(--seal-soft);
  }

  /* SVG micro-animations */
  .rain-drop {
    animation: rainFall 3.6s linear infinite;
  }
  .rain-drop.d2 { animation-delay: -1.2s; animation-duration: 4.1s; }
  .rain-drop.d3 { animation-delay: -2.4s; animation-duration: 3.3s; }
  .rain-drop.d4 { animation-delay: -0.7s; animation-duration: 4.5s; }

  .float-star {
    animation: floatSlow 5.5s ease-in-out infinite;
    transform-origin: center;
  }
  .float-star.s2 { animation-delay: -2.1s; animation-duration: 6.4s; }
  .float-star.s3 { animation-delay: -3.8s; animation-duration: 4.9s; }

  .tail-sway {
    transform-origin: 248px 258px;
    animation: tailSway 4.8s ease-in-out infinite;
  }

  .ink-glow {
    animation: breathe 4.2s ease-in-out infinite;
  }

  /* Footer */
  .colophon {
    padding-top: 16px;
    border-top: 1px solid var(--line);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 12.5px;
    color: var(--ink-faint);
    animation: fadeUp 0.9s 0.36s cubic-bezier(.2,.8,.2,1) both;
  }

  .colophon code {
    font-family: "JetBrains Mono", monospace;
    font-size: 11.5px;
    color: var(--ink-soft);
  }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  @keyframes pulse {
    0%   { box-shadow: 0 0 0 0 rgba(185, 56, 39, 0.52); }
    70%  { box-shadow: 0 0 0 8px rgba(185, 56, 39, 0); }
    100% { box-shadow: 0 0 0 0 rgba(185, 56, 39, 0); }
  }

  @keyframes rainFall {
    0%   { transform: translate(0, -18px); opacity: 0; }
    20%  { opacity: 0.55; }
    85%  { opacity: 0.45; }
    100% { transform: translate(-10px, 68px); opacity: 0; }
  }

  @keyframes floatSlow {
    0%, 100% { transform: translateY(0px) scale(1); opacity: 0.85; }
    50%      { transform: translateY(-6px) scale(1.08); opacity: 1; }
  }

  @keyframes tailSway {
    0%, 100% { transform: rotate(0deg); }
    50%      { transform: rotate(6deg); }
  }

  @keyframes breathe {
    0%, 100% { opacity: 0.24; }
    50%      { opacity: 0.44; }
  }

  @media (max-width: 860px) {
    .atelier {
      grid-template-columns: 1fr;
      gap: 28px;
    }
    .artwork-wrap {
      order: -1;
      max-width: 460px;
      margin: 0 auto;
      width: 100%;
    }
    .spec-grid {
      grid-template-columns: 1fr;
    }
    .spec-item + .spec-item {
      padding-left: 0;
      border-left: none;
      border-top: 1px solid var(--line);
    }
    .status-chip span.hide-sm {
      display: none;
    }
  }
</style>
</head>
<body>
  <div class="backdrop" aria-hidden="true"></div>
  <div class="grain" aria-hidden="true"></div>

  <main class="page">
    <header class="masthead">
      <div class="brand">
        <div class="seal-mark" aria-hidden="true">M</div>
        <div class="brand-text">
          <span class="brand-name">Meiiie</span>
          <span class="brand-sub">Neko Core · Thuần Việt LLM</span>
        </div>
      </div>

      <div class="top-actions">
        <div class="status-chip" role="status">
          <span class="pulse-dot" aria-hidden="true"></span>
          <span>Đang bảo trì<span class="hide-sm"> · Rèn 1B v4</span></span>
        </div>
        <button class="theme-btn" id="themeToggle" type="button" aria-label="Đổi chế độ sáng tối" title="Đổi chế độ sáng tối">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="4"></circle>
            <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path>
          </svg>
        </button>
      </div>
    </header>

    <section class="atelier">
      <div class="copy">
        <div class="kicker">Thông báo bảo trì định kỳ</div>
        <h1>Meiiie đang tạm nghỉ để <em>mài giũa</em> câu chữ.</h1>
        <p class="lead">
          Phòng trò chuyện tạm khép cửa trong ít ngày để dồn toàn bộ năng lực GPU cho chặng huấn luyện lớn
          <strong>Meiiie 1B v4</strong> từ đầu trên kho <strong>4,45 triệu tài liệu tiếng Việt tinh tuyển</strong>.
          Khi cửa mở lại, Meiiie sẽ thông minh hơn, sâu sắc hơn và vẫn giữ nguyên chất đời thường tiết chế.
        </p>

        <div class="spec-grid">
          <div class="spec-item">
            <div class="spec-k">Thế hệ đang rèn</div>
            <div class="spec-v">Meiiie 1B v4</div>
            <div class="spec-s">991M tham số · NorMuon</div>
          </div>
          <div class="spec-item">
            <div class="spec-k">Kho Kim Cương</div>
            <div class="spec-v">9,82 tỷ token</div>
            <div class="s-sub spec-s">Stage 2 · 0% rò rỉ eval</div>
          </div>
          <div class="spec-item">
            <div class="spec-k">Trạng thái</div>
            <div class="spec-v">Đang huấn luyện</div>
            <div class="spec-s">Tạm ngưng phục vụ web</div>
          </div>
        </div>

        <div class="actions">
          <button class="btn btn-primary" type="button" onclick="location.reload()">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 12a9 9 0 1 1-2.64-6.36"></path>
              <polyline points="21 3 21 9 15 9"></polyline>
            </svg>
            <span>Kiểm tra lại trạng thái</span>
          </button>
          <a class="btn btn-ghost" href="https://github.com/meiiie/Meiiie-LLM" target="_blank" rel="noopener noreferrer">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.87a3.37 3.37 0 0 0-.94-2.61c3.14-.35 6.44-1.54 6.44-7A5.44 5.44 0 0 0 20 4.77 5.07 5.07 0 0 0 19.91 1S18.73.65 16 2.48a13.38 13.38 0 0 0-7 0C6.27.65 5.09 1 5.09 1A5.07 5.07 0 0 0 5 4.77a5.44 5.44 0 0 0-1.5 3.78c0 5.42 3.3 6.61 6.44 7A3.37 3.37 0 0 0 9 18.13V22"></path>
            </svg>
            <span>Theo dõi mã nguồn GitHub</span>
          </a>
        </div>
      </div>

      <aside class="artwork-wrap" aria-label="Minh họa xưởng viết Meiiie">
        <div class="art-frame">
          <div class="art-caption-top">
            <span>Bản in xưởng số 04</span>
            <span>Blackwell · Stage 2</span>
          </div>

          <svg class="art-svg" viewBox="0 0 420 330" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Chú mèo Neko ngồi bên khung cửa sổ ngắm mưa và ánh đèn bàn viết">
            <defs>
              <radialGradient id="moonGlow" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stop-color="#B93827" stop-opacity="0.26"/>
                <stop offset="65%" stop-color="#9C7847" stop-opacity="0.09"/>
                <stop offset="100%" stop-color="#9C7847" stop-opacity="0"/>
              </radialGradient>
              <linearGradient id="windowWash" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="var(--svg-fill)" stop-opacity="0.95"/>
                <stop offset="100%" stop-color="var(--svg-fill)" stop-opacity="0.35"/>
              </linearGradient>
              <clipPath id="archClip">
                <path d="M90 142 C90 74 148 26 210 26 C272 26 330 74 330 142 L330 266 L90 266 Z"/>
              </clipPath>
            </defs>

            <!-- Soft ambient halo behind arch window -->
            <circle class="ink-glow" cx="210" cy="138" r="126" fill="url(#moonGlow)"/>

            <!-- Arched Vietnamese atelier window -->
            <path d="M90 142 C90 74 148 26 210 26 C272 26 330 74 330 142 L330 266 L90 266 Z"
                  fill="url(#windowWash)" stroke="var(--svg-stroke)" stroke-width="1.4"/>

            <!-- Inside the window: crimson moon, rain streaks, distant hill, glowing constellations -->
            <g clip-path="url(#archClip)">
              <!-- Crimson sun/moon disk -->
              <circle cx="246" cy="96" r="28" fill="var(--seal)" opacity="0.86"/>
              <circle cx="246" cy="96" r="38" stroke="var(--seal)" stroke-width="0.8" stroke-dasharray="3 4" opacity="0.45"/>

              <!-- Delicate diagonal rain -->
              <g stroke="var(--svg-stroke)" stroke-width="1" stroke-linecap="round" opacity="0.4">
                <line class="rain-drop" x1="138" y1="62" x2="132" y2="86"/>
                <line class="rain-drop d2" x1="176" y1="48" x2="170" y2="74"/>
                <line class="rain-drop d3" x1="205" y1="84" x2="199" y2="108"/>
                <line class="rain-drop d4" x1="286" y1="72" x2="280" y2="96"/>
                <line class="rain-drop d2" x1="154" y1="126" x2="148" y2="152"/>
                <line class="rain-drop d3" x1="268" y1="138" x2="262" y2="162"/>
              </g>

              <!-- Minimal ink-wash mountain ridge -->
              <path d="M84 226 Q142 184 196 206 T338 194 L338 270 L84 270 Z"
                    fill="var(--svg-stroke)" opacity="0.09"/>
              <path d="M84 242 Q168 208 242 224 T340 218 L340 272 L84 272 Z"
                    fill="var(--svg-stroke)" opacity="0.14"/>

              <!-- Floating neural sparks / ink stars -->
              <g class="float-star" fill="var(--brass)">
                <path d="M148 112 L150 117 L155 119 L150 121 L148 126 L146 121 L141 119 L146 117 Z"/>
              </g>
              <g class="float-star s2" fill="var(--seal)">
                <circle cx="182" cy="144" r="2.4"/>
              </g>
              <g class="float-star s3" fill="var(--brass)">
                <path d="M294 128 L295.4 131.6 L299 133 L295.4 134.4 L294 138 L292.6 134.4 L289 133 L292.6 131.6 Z"/>
              </g>

              <!-- Subtle traditional lattice bars -->
              <line x1="210" y1="26" x2="210" y2="266" stroke="var(--svg-muted)" stroke-width="1"/>
              <line x1="90" y1="158" x2="330" y2="158" stroke="var(--svg-muted)" stroke-width="1"/>
            </g>

            <!-- Window sill / wooden writing desk -->
            <line x1="48" y1="266" x2="372" y2="266" stroke="var(--svg-stroke)" stroke-width="1.6" stroke-linecap="round"/>
            <line x1="74" y1="276" x2="346" y2="276" stroke="var(--svg-muted)" stroke-width="1" stroke-linecap="round"/>

            <!-- Open notebook & ink bottle on left of sill -->
            <g stroke="var(--svg-stroke)" stroke-width="1.35" stroke-linejoin="round">
              <path d="M104 266 L112 252 L162 252 L170 266 Z" fill="var(--paper)"/>
              <line x1="137" y1="252" x2="137" y2="266" stroke-width="1"/>
              <line x1="117" y1="257" x2="132" y2="257" stroke-width="0.9" opacity="0.55"/>
              <line x1="142" y1="257" x2="157" y2="257" stroke-width="0.9" opacity="0.55"/>
              <!-- Inkwell & slanted pen nib -->
              <rect x="178" y="254" width="14" height="12" rx="2.5" fill="var(--svg-cat)" opacity="0.88"/>
              <line x1="185" y1="254" x2="196" y2="232" stroke="var(--seal)" stroke-width="1.6" stroke-linecap="round"/>
            </g>

            <!-- Minimalist Neko cat silhouette perched quietly on the sill -->
            <g fill="var(--svg-cat)">
              <!-- Gently swaying tail -->
              <path class="tail-sway" d="M248 258 C276 260 288 282 276 298 C268 308 254 306 250 299"
                    fill="none" stroke="var(--svg-cat)" stroke-width="4.8" stroke-linecap="round"/>
              <!-- Cat body -->
              <path d="M214 266 C213 238 223 220 238 218 C252 216 263 233 261 266 Z"/>
              <!-- Cat head + ears -->
              <circle cx="236" cy="206" r="14.5"/>
              <polygon points="223,200 225,184 235,194"/>
              <polygon points="249,200 247,184 237,194"/>
              <!-- Tiny crimson ribbon collar -->
              <path d="M225 219 Q236 224 248 219" fill="none" stroke="var(--seal)" stroke-width="2.4" stroke-linecap="round"/>
            </g>

            <!-- Fine botanical twig on top-left corner -->
            <g stroke="var(--svg-stroke)" stroke-width="1.15" stroke-linecap="round" opacity="0.7">
              <path d="M52 72 Q76 76 92 94"/>
              <path d="M72 78 Q64 66 56 64"/>
              <path d="M80 84 Q92 78 98 82"/>
            </g>
          </svg>

          <div class="art-caption-bot">
            <div class="poem-note">
              “Viết cho thật, nghĩ cho sâu,<br/>rồi mới mở cửa đón bạn quay về.”
            </div>
            <div class="stamp-box">NEKO<br/>CORE</div>
          </div>
        </div>
      </aside>
    </section>

    <footer class="colophon">
      <span>Meiiie · Hệ mô hình ngôn ngữ thuần Việt phát triển từ đầu bởi Neko Core.</span>
      <span><code>HTTP 503 · MAINTENANCE</code></span>
    </footer>
  </main>

  <script>
    (function () {
      var root = document.documentElement;
      var saved = null;
      try { saved = localStorage.getItem("meiiie_maint_theme"); } catch (_) {}
      if (saved === "light" || saved === "dark") {
        root.setAttribute("data-theme", saved);
      }
      var btn = document.getElementById("themeToggle");
      if (btn) {
        btn.addEventListener("click", function () {
          var isDark = root.getAttribute("data-theme") === "dark" ||
            (!root.getAttribute("data-theme") && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
          var next = isDark ? "light" : "dark";
          root.setAttribute("data-theme", next);
          try { localStorage.setItem("meiiie_maint_theme", next); } catch (_) {}
        });
      }
    })();
  </script>
</body>
</html>`;
}
