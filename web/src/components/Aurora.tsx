import { useEffect, useRef } from "react";

const VERT = `attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }`;

// Flowing aurora made of domain-warped simplex-like noise, tinted with the brand palette.
const FRAG = `
precision mediump float;
uniform vec2 r;
uniform float t;
uniform vec2 m;
uniform float s;

vec3 hash3(vec2 p){
  vec3 q = vec3(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)), dot(p, vec2(419.2, 371.9)));
  return fract(sin(q) * 43758.5453);
}
float noise(vec2 p){
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash3(i).x, b = hash3(i + vec2(1.0, 0.0)).x;
  float c = hash3(i + vec2(0.0, 1.0)).x, d = hash3(i + vec2(1.0, 1.0)).x;
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
float fbm(vec2 p){
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 5; i++) { v += a * noise(p); p = p * 2.03 + vec2(1.7, 9.2); a *= 0.5; }
  return v;
}
void main(){
  vec2 uv = gl_FragCoord.xy / r;
  vec2 p = (gl_FragCoord.xy - 0.5 * r) / r.y;
  float time = t * 0.045;
  p.y += s * 0.00035;
  vec2 q = vec2(fbm(p * 1.4 + time), fbm(p * 1.4 - time + 3.1));
  vec2 w = vec2(fbm(p * 1.8 + 2.0 * q + vec2(1.7, 9.2) + time * 1.3), fbm(p * 1.8 + 2.0 * q + vec2(8.3, 2.8) - time));
  float f = fbm(p * 1.2 + 2.4 * w);

  vec3 violet = vec3(0.49, 0.30, 0.98);
  vec3 pink   = vec3(0.93, 0.29, 0.60);
  vec3 cyan   = vec3(0.10, 0.75, 0.90);
  vec3 col = mix(violet, cyan, smoothstep(0.25, 0.85, w.x));
  col = mix(col, pink, smoothstep(0.45, 0.95, q.y) * 0.65);

  // Bands near the top of the viewport, fading into the page
  float band = smoothstep(0.15, 0.95, f) * smoothstep(-0.05, 0.85, uv.y);
  float glow = exp(-3.0 * length((uv - m) * vec2(r.x / r.y, 1.0))) * 0.25;
  float intensity = band * 0.75 + glow;
  vec3 base = vec3(0.02, 0.02, 0.035);
  gl_FragColor = vec4(base + col * intensity * 0.8, 1.0);
}`;

export default function Aurora({ intensity = 1 }: { intensity?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current!;
    const gl = canvas.getContext("webgl", { antialias: false, premultipliedAlpha: false, powerPreference: "low-power" });
    if (!gl) return;
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

    const compile = (type: number, src: string) => {
      const sh = gl.createShader(type)!;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    };
    const prog = gl.createProgram()!;
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;
    gl.useProgram(prog);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "p");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    const uR = gl.getUniformLocation(prog, "r");
    const uT = gl.getUniformLocation(prog, "t");
    const uM = gl.getUniformLocation(prog, "m");
    const uS = gl.getUniformLocation(prog, "s");

    const scale = 0.5; // render at half resolution: it's a soft blur anyway
    const resize = () => {
      const w = Math.max(1, Math.floor(innerWidth * scale));
      const h = Math.max(1, Math.floor(innerHeight * scale));
      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);
      gl.uniform2f(uR, w, h);
    };
    resize();
    addEventListener("resize", resize);

    const mouse = { x: 0.5, y: 0.7, tx: 0.5, ty: 0.7 };
    const onMove = (e: PointerEvent) => {
      mouse.tx = e.clientX / innerWidth;
      mouse.ty = 1 - e.clientY / innerHeight;
    };
    addEventListener("pointermove", onMove, { passive: true });

    let raf = 0;
    const start = performance.now();
    const frame = (now: number) => {
      mouse.x += (mouse.tx - mouse.x) * 0.04;
      mouse.y += (mouse.ty - mouse.y) * 0.04;
      gl.uniform1f(uT, reduce ? 12 : (now - start) / 1000 + 12);
      gl.uniform2f(uM, mouse.x, mouse.y);
      gl.uniform1f(uS, scrollY);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (!reduce) raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    const onVis = () => {
      cancelAnimationFrame(raf);
      if (!document.hidden && !reduce) raf = requestAnimationFrame(frame);
    };
    document.addEventListener("visibilitychange", onVis);
    const onScroll = () => {
      if (reduce) requestAnimationFrame(frame);
    };
    addEventListener("scroll", onScroll, { passive: true });

    return () => {
      cancelAnimationFrame(raf);
      removeEventListener("resize", resize);
      removeEventListener("pointermove", onMove);
      removeEventListener("scroll", onScroll);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, []);

  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 -z-10">
      <canvas
        ref={ref}
        className="h-full w-full transition-opacity duration-1000"
        style={{ filter: "blur(18px) saturate(120%)", opacity: 0.9 * intensity }}
      />
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_top,transparent_0%,rgb(5_5_8/0.55)_60%,#050508_100%)]" />
    </div>
  );
}
