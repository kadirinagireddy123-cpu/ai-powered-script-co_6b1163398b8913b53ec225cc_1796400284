"""Interactive Three.js r128 3D Hero component with CSS animated gradient fallback."""

import streamlit.components.v1 as components


HERO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: linear-gradient(135deg, #0B1020 0%, #141B38 50%, #1E1B4B 100%);
    color: #F1F5F9;
  }
  .hero-wrapper {
    position: relative;
    width: 100%;
    height: 550px;
    border-radius: 20px;
    overflow: hidden;
    border: 1px solid rgba(99, 102, 241, 0.25);
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55);
  }
  #webgl-canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    z-index: 1;
  }
  /* CSS Animated Gradient Fallback */
  .css-fallback {
    position: absolute;
    inset: 0;
    z-index: 0;
    background: radial-gradient(circle at 25% 30%, rgba(99, 102, 241, 0.35), transparent 45%),
                radial-gradient(circle at 75% 70%, rgba(34, 211, 238, 0.22), transparent 45%),
                linear-gradient(135deg, #0B1020 0%, #131B3A 50%, #1E1B4B 100%);
    background-size: 200% 200%;
    animation: gradientShift 12s ease infinite;
  }
  @keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
  }
  .hero-overlay {
    position: relative;
    z-index: 2;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: flex-start;
    padding: 48px 52px;
    background: linear-gradient(90deg, rgba(11, 16, 32, 0.86) 0%, rgba(11, 16, 32, 0.52) 55%, rgba(11, 16, 32, 0.18) 100%);
    pointer-events: none;
  }
  .badges-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 20px;
    pointer-events: auto;
  }
  .tech-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 13px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.03em;
    background: rgba(19, 27, 51, 0.72);
    border: 1px solid rgba(99, 102, 241, 0.42);
    color: #C7D2FE;
    backdrop-filter: blur(10px);
  }
  .tech-badge .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #22D3EE;
    box-shadow: 0 0 8px #22D3EE;
  }
  .hero-title {
    max-width: 650px;
    font-size: clamp(28px, 3.8vw, 44px);
    font-weight: 800;
    line-height: 1.14;
    letter-spacing: -0.02em;
    margin-bottom: 16px;
    background: linear-gradient(135deg, #FFFFFF 0%, #C7D2FE 60%, #67E8F9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .hero-subline {
    max-width: 560px;
    font-size: 16px;
    line-height: 1.58;
    color: #CBD5E1;
    margin-bottom: 28px;
  }
  .cta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    pointer-events: auto;
  }
  .btn-primary {
    padding: 12px 24px;
    border-radius: 12px;
    border: none;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
    color: #FFFFFF;
    background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%);
    box-shadow: 0 8px 24px rgba(99, 102, 241, 0.42);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
  }
  .btn-primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(99, 102, 241, 0.58);
  }
  .btn-secondary {
    padding: 12px 24px;
    border-radius: 12px;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
    color: #E2E8F0;
    background: rgba(19, 27, 51, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.35);
    backdrop-filter: blur(10px);
    transition: transform 0.18s ease, border-color 0.18s ease;
  }
  .btn-secondary:hover {
    transform: translateY(-2px);
    border-color: #22D3EE;
  }
  @media (max-width: 680px) {
    .hero-overlay { padding: 28px 24px; }
  }
</style>
</head>
<body>
<div class="hero-wrapper">
  <div class="css-fallback" id="css-fallback"></div>
  <canvas id="webgl-canvas"></canvas>

  <div class="hero-overlay">
    <div class="badges-row">
      <span class="tech-badge"><span class="dot"></span>LlamaIndex</span>
      <span class="tech-badge"><span class="dot"></span>Qdrant</span>
      <span class="tech-badge"><span class="dot"></span>Gemini 2.5 Flash</span>
    </div>

    <h1 class="hero-title">Catch story contradictions before production does</h1>
    <p class="hero-subline">
      AI-powered script continuity checking with Retrieval-Augmented Generation
    </p>
  </div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
  function navigateTo(target) {
    try {
      const url = new URL(window.parent.location.href);
      url.searchParams.set("nav", target);
      window.parent.location.href = url.toString();
    } catch (e) {
      try {
        window.top.location.search = "?nav=" + encodeURIComponent(target);
      } catch (err) {
        // Fallback if parent navigation is restricted
      }
    }
  }

  (function initHero3D() {
    const canvas = document.getElementById("webgl-canvas");
    if (typeof THREE === "undefined") {
      canvas.style.display = "none";
      return;
    }

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas: canvas, alpha: true, antialias: true });
    } catch (e) {
      canvas.style.display = "none";
      return;
    }
    if (!renderer || !renderer.getContext()) {
      canvas.style.display = "none";
      return;
    }

    const wrapper = document.querySelector(".hero-wrapper");
    const width = wrapper.clientWidth || 960;
    const height = wrapper.clientHeight || 550;

    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(48, width / height, 0.1, 100);
    camera.position.set(1.2, 0.4, 9.5);

    // Lighting
    const ambient = new THREE.AmbientLight(0x94a3b8, 0.9);
    scene.add(ambient);

    const keyLight = new THREE.PointLight(0x6366f1, 2.2, 30);
    keyLight.position.set(5, 5, 7);
    scene.add(keyLight);

    const rimLight = new THREE.PointLight(0x22d3ee, 1.8, 30);
    rimLight.position.set(-6, -3, 5);
    scene.add(rimLight);

    // Root group for mouse parallax
    const rootGroup = new THREE.Group();
    rootGroup.position.x = 2.1; // Shift 3D cluster right so text overlay stays legible
    scene.add(rootGroup);

    // Central metallic film reel
    const reelGroup = new THREE.Group();
    const metalMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      metalness: 0.85,
      roughness: 0.25,
    });
    const darkMetalMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      metalness: 0.7,
      roughness: 0.4,
    });

    const outerRing = new THREE.Mesh(new THREE.TorusGeometry(1.35, 0.09, 16, 48), metalMat);
    const innerRing = new THREE.Mesh(new THREE.TorusGeometry(0.45, 0.06, 12, 32), metalMat);
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.22, 24), darkMetalMat);
    hub.rotation.x = Math.PI / 2;

    reelGroup.add(outerRing, innerRing, hub);

    // Film reel spokes
    for (let i = 0; i < 6; i++) {
      const angle = (i / 6) * Math.PI * 2;
      const spoke = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.95, 0.06), metalMat);
      spoke.position.set(Math.cos(angle) * 0.88, Math.sin(angle) * 0.88, 0);
      spoke.rotation.z = angle + Math.PI / 2;
      reelGroup.add(spoke);
    }

    // Film strip ring inside reel
    const filmStrip = new THREE.Mesh(
      new THREE.TorusGeometry(0.95, 0.14, 12, 36),
      new THREE.MeshStandardMaterial({
        color: 0x312e81,
        metalness: 0.4,
        roughness: 0.5,
        transparent: true,
        opacity: 0.78,
      })
    );
    reelGroup.add(filmStrip);
    rootGroup.add(reelGroup);

    // 24 floating translucent scene cards
    const cardCount = 24;
    const cards = [];
    const cardGeo = new THREE.PlaneGeometry(0.56, 0.38);
    const cardMatBase = new THREE.MeshBasicMaterial({
      color: 0x6366f1,
      transparent: true,
      opacity: 0.28,
      side: THREE.DoubleSide,
    });
    const edgeMat = new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.45 });

    for (let i = 0; i < cardCount; i++) {
      const phi = Math.acos(1 - (2 * (i + 0.5)) / cardCount);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const radius = 2.6 + (i % 3) * 0.65;

      const card = new THREE.Mesh(cardGeo, cardMatBase.clone());
      const x = radius * Math.sin(phi) * Math.cos(theta);
      const y = radius * Math.cos(phi) * 0.85;
      const z = radius * Math.sin(phi) * Math.sin(theta);
      card.position.set(x, y, z);
      card.lookAt(0, 0, 0);

      const border = new THREE.LineSegments(new THREE.EdgesGeometry(cardGeo), edgeMat);
      card.add(border);

      card.userData = {
        basePos: new THREE.Vector3(x, y, z),
        phase: i * 0.55,
        speed: 0.6 + (i % 4) * 0.15,
      };
      cards.push(card);
      rootGroup.add(card);
    }

    // Thin glowing cyan lines + a few pulsing red contradiction lines
    const cyanLineMat = new THREE.LineBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.35,
    });
    const redLines = [];

    for (let i = 0; i < cardCount; i++) {
      const nextIdx = (i + 3) % cardCount;
      const points = [cards[i].position.clone(), cards[nextIdx].position.clone()];
      const geom = new THREE.BufferGeometry().setFromPoints(points);

      const isContradiction = i === 2 || i === 9 || i === 16 || i === 21;
      if (isContradiction) {
        const redMat = new THREE.LineBasicMaterial({
          color: 0xef4444,
          transparent: true,
          opacity: 0.9,
        });
        const line = new THREE.Line(geom, redMat);
        line.userData = { a: i, b: nextIdx, mat: redMat };
        redLines.push(line);
        rootGroup.add(line);
      } else {
        const line = new THREE.Line(geom, cyanLineMat);
        line.userData = { a: i, b: nextIdx };
        rootGroup.add(line);
      }
    }

    // Background particles
    const particleCount = 160;
    const pPositions = new Float32Array(particleCount * 3);
    for (let i = 0; i < particleCount; i++) {
      pPositions[i * 3] = (Math.random() - 0.5) * 22;
      pPositions[i * 3 + 1] = (Math.random() - 0.5) * 14;
      pPositions[i * 3 + 2] = (Math.random() - 0.5) * 14 - 3;
    }
    const pGeom = new THREE.BufferGeometry();
    pGeom.setAttribute("position", new THREE.BufferAttribute(pPositions, 3));
    const pMat = new THREE.PointsMaterial({
      color: 0x818cf8,
      size: 0.06,
      transparent: true,
      opacity: 0.6,
    });
    const particles = new THREE.Points(pGeom, pMat);
    scene.add(particles);

    // Mouse parallax
    let targetMouseX = 0;
    let targetMouseY = 0;
    window.addEventListener("mousemove", (evt) => {
      const rect = wrapper.getBoundingClientRect();
      targetMouseX = ((evt.clientX - rect.left) / rect.width - 0.5) * 2;
      targetMouseY = ((evt.clientY - rect.top) / rect.height - 0.5) * 2;
    });

    window.addEventListener("resize", () => {
      const w = wrapper.clientWidth || 960;
      const h = wrapper.clientHeight || 550;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });

    const clock = new THREE.Clock();
    function animate() {
      requestAnimationFrame(animate);
      const t = clock.getElapsedTime();

      // Slowly rotating metallic film reel
      reelGroup.rotation.z = t * 0.25;
      reelGroup.rotation.y = Math.sin(t * 0.3) * 0.25;

      // Floating motion on scene cards
      cards.forEach((card) => {
        const d = card.userData;
        card.position.y = d.basePos.y + Math.sin(t * d.speed + d.phase) * 0.14;
        card.position.x = d.basePos.x + Math.cos(t * d.speed * 0.7 + d.phase) * 0.08;
      });

      // Pulse red contradiction lines
      redLines.forEach((line, idx) => {
        const pulse = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin(t * 4.2 + idx * 1.3));
        line.userData.mat.opacity = pulse;
      });

      // Smooth mouse parallax
      rootGroup.rotation.y += (targetMouseX * 0.35 - rootGroup.rotation.y) * 0.05;
      rootGroup.rotation.x += (-targetMouseY * 0.22 - rootGroup.rotation.x) * 0.05;

      particles.rotation.y = t * 0.02;
      renderer.render(scene, camera);
    }
    animate();
  })();
</script>
</body>
</html>
"""


def render_hero_3d(height: int = 560) -> None:
    """Render the interactive Three.js 3D hero section with CSS fallback."""
    components.html(HERO_HTML, height=height, scrolling=False)
