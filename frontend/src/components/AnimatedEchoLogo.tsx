import { useEffect, useLayoutEffect, useRef } from 'react';
import hullPng from '../assets/echo-logo/base.png';
import ringPng from '../assets/echo-logo/ring.png';
import eyePng from '../assets/echo-logo/eye.png';
import glowPng from '../assets/echo-logo/eye-glow.png';
import scanPng from '../assets/echo-logo/scan-sweep.png';
import raysPng from '../assets/echo-logo/rays.png';
import shadowPng from '../assets/echo-logo/shadow.png';
import sheenPng from '../assets/echo-logo/sheen.png';
import flarePng from '../assets/echo-logo/flare.png';
import wing0 from '../assets/echo-logo/wing-0.png';
import wing1 from '../assets/echo-logo/wing-1.png';
import wing2 from '../assets/echo-logo/wing-2.png';
import wing3 from '../assets/echo-logo/wing-3.png';
import wing4 from '../assets/echo-logo/wing-4.png';
import wing5 from '../assets/echo-logo/wing-5.png';
import wing6 from '../assets/echo-logo/wing-6.png';
import wing7 from '../assets/echo-logo/wing-7.png';
import './echo-logo.css';

const WINGS = [wing0, wing1, wing2, wing3, wing4, wing5, wing6, wing7];

export type EchoLogoState =
  | 'idle' | 'listening' | 'processing' | 'speaking'
  | 'muted' | 'error' | 'off' | 'unavailable';

interface VoiceTexture {
  /** Low/mid/high spectral energy ratios (roughly summing to 1). */
  bands?: number[];
  /** Spectral centroid 0..1 (brightness of the voice). */
  tone?: number;
}

export function AnimatedEchoLogo({ state, level = 0, bands, tone = 0 }: {
  state: EchoLogoState;
  level?: number;
} & VoiceTexture) {
  const root = useRef<HTMLDivElement>(null);
  const hull = useRef<HTMLImageElement>(null);
  const pulser = useRef<HTMLDivElement>(null);
  const wings = useRef<(HTMLDivElement | null)[]>([]);
  const target = useRef({ level: 0, low: 0, mid: 0, high: 0, tone: 0 });
  const clamp01 = (value: number) => Math.max(0, Math.min(1, value));
  const band = (index: number) => {
    const ratio = bands?.[index];
    // No spectral data (older Hydro): fall back to the scalar level.
    if (typeof ratio !== 'number' || !Number.isFinite(ratio)) return clamp01(level);
    // ratio ~0.33 for a flat spectrum — rescale so speech sits in range.
    return clamp01(clamp01(level) * ratio * 3.2);
  };
  target.current = {
    level: clamp01(level),
    low: band(0),
    mid: band(1),
    high: band(2),
    tone: clamp01(tone),
  };

  // Smooth the texture vars in place (fast attack, slow release) so poll-rate
  // updates don't produce visible jumps inside the CSS keyframes.
  useEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    const smoothed = { ...target.current };
    const written = { level: -1, low: -1, mid: -1, high: -1, tone: -1 };
    let frame = 0;
    const tick = () => {
      const desired = target.current;
      let dirty = false;
      for (const key of ['level', 'low', 'mid', 'high', 'tone'] as const) {
        const attack = desired[key] > smoothed[key];
        smoothed[key] += (desired[key] - smoothed[key]) * (attack ? 0.3 : 0.09);
        if (Math.abs(smoothed[key] - written[key]) > 0.002) {
          written[key] = smoothed[key];
          dirty = true;
        }
      }
      if (dirty && root.current) {
        root.current.style.setProperty('--level', smoothed.level.toFixed(4));
        root.current.style.setProperty('--bl', smoothed.low.toFixed(4));
        root.current.style.setProperty('--bm', smoothed.mid.toFixed(4));
        root.current.style.setProperty('--bh', smoothed.high.toFixed(4));
        root.current.style.setProperty('--tone', smoothed.tone.toFixed(4));
      }
      frame = requestAnimationFrame(tick);
    };
    if (reduced.matches) {
      const { level: l, low, mid, high, tone: t } = target.current;
      root.current?.style.setProperty('--level', l.toFixed(4));
      root.current?.style.setProperty('--bl', low.toFixed(4));
      root.current?.style.setProperty('--bm', mid.toFixed(4));
      root.current?.style.setProperty('--bh', high.toFixed(4));
      root.current?.style.setProperty('--tone', t.toFixed(4));
    } else {
      frame = requestAnimationFrame(tick);
    }
    return () => cancelAnimationFrame(frame);
  }, []);

  // State handoff: CSS transitions cannot interpolate between two keyframe
  // animations, so without help every state change teleports the wings from
  // their mid-cycle pose to the new animation's neutral start. Capture the
  // outgoing pose during render (the DOM still shows the old state), freeze it
  // inline right after commit, then let the transition glide back to neutral
  // before the new choreography starts — every state begins aligned.
  const prevState = useRef(state);
  const handoff = useRef<{ forState: EchoLogoState; poses: Map<HTMLElement, string> } | null>(null);
  if (state !== prevState.current) {
    const poses = new Map<HTMLElement, string>();
    const elements: (HTMLElement | null)[] = [root.current, hull.current, pulser.current, ...wings.current];
    for (const el of elements) {
      if (!el) continue;
      const transform = getComputedStyle(el).transform;
      if (transform && transform !== 'none') poses.set(el, transform);
    }
    handoff.current = { forState: state, poses };
    prevState.current = state;
  }
  useLayoutEffect(() => {
    const pending = handoff.current;
    handoff.current = null;
    if (!pending || pending.forState !== state) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const rootEl = root.current;
    if (!rootEl) return;
    rootEl.classList.add('echo-handoff');
    for (const [el, transform] of pending.poses) el.style.transform = transform;
    // Flush so the frozen pose becomes the transition's starting point.
    void rootEl.offsetWidth;
    for (const el of pending.poses.keys()) el.style.removeProperty('transform');
    const timer = setTimeout(() => rootEl.classList.remove('echo-handoff'), 620);
    return () => {
      clearTimeout(timer);
      rootEl.classList.remove('echo-handoff');
    };
  }, [state]);

  // Living-motion driver: desynchronise the wing cycles and add small random
  // drifts so listening/speaking feel organic rather than metronomic.
  useEffect(() => {
    if (state !== 'listening' && state !== 'speaking') return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const elements = wings.current.filter((wing): wing is HTMLDivElement => wing !== null);
    const base = state === 'listening' ? 0.7 : 1.15;
    for (const wing of elements) {
      wing.style.animationDuration = `${(base * (0.88 + Math.random() * 0.3)).toFixed(3)}s`;
      wing.style.animationDelay = `${(-Math.random() * base).toFixed(3)}s`;
    }
    // Drift along each wing's own radial axis (read from its CSS geometry) so
    // the whole emblem breathes coherently instead of scattering.
    const axes = new Map<HTMLDivElement, [number, number]>();
    for (const wing of elements) {
      const style = getComputedStyle(wing);
      const parse = (name: string) => Number.parseFloat(style.getPropertyValue(name)) || 0;
      axes.set(wing, [parse('--dx'), parse('--dy')]);
    }
    let drift = 0;
    let jitter: ReturnType<typeof setTimeout>;
    const tick = () => {
      const level = target.current.level;
      for (const wing of elements) {
        const img = wing.firstElementChild as HTMLElement | null;
        const [ax, ay] = axes.get(wing) ?? [0, 0];
        if (!img || Math.random() < 0.6) continue;
        // Small radial slide outward/inward; rotation stays nearly imperceptible.
        const slide = (Math.random() - 0.35) * (0.5 + level * 0.8);
        const x = (ax / 3) * slide;
        const y = (ay / 3) * slide;
        const rotation = (Math.random() - 0.5) * (0.4 + level * 0.6);
        img.style.transform = `translate(${x.toFixed(2)}%, ${y.toFixed(2)}%) rotate(${rotation.toFixed(2)}deg)`;
      }
      jitter = setTimeout(tick, 500 + Math.random() * 350);
    };
    // Let the listening assembly finish before the drift starts.
    drift = window.setTimeout(tick, state === 'listening' ? 950 : 150) as unknown as number;
    return () => {
      clearTimeout(drift);
      clearTimeout(jitter);
      for (const wing of elements) {
        wing.style.animationDuration = '';
        wing.style.animationDelay = '';
        (wing.firstElementChild as HTMLElement | null)?.style.removeProperty('transform');
      }
    };
  }, [state]);

  return (
    <div ref={root} className={`echo-logo echo-${state}`} aria-hidden="true">
      <img className="echo-layer echo-hull" ref={hull} src={hullPng} alt="" draggable={false} />
      <img className="echo-layer echo-scan scan-a" src={scanPng} alt="" draggable={false} />
      <img className="echo-layer echo-scan scan-b" src={scanPng} alt="" draggable={false} />
      <img className="echo-layer echo-shadow" src={shadowPng} alt="" draggable={false} />
      <img className="echo-layer echo-rays" src={raysPng} alt="" draggable={false} />
      {WINGS.map((wing, i) => (
        <div className={`echo-wing w${i}`} key={i} ref={(el) => { wings.current[i] = el; }}>
          <img className="echo-layer" src={wing} alt="" draggable={false} />
        </div>
      ))}
      <img className="echo-layer echo-ring" src={ringPng} alt="" draggable={false} />
      <div className="echo-eye-pulser" ref={pulser}>
        <img className="echo-layer echo-glow" src={glowPng} alt="" draggable={false} />
        <img className="echo-layer echo-eye" src={eyePng} alt="" draggable={false} />
        <img className="echo-layer echo-flare" src={flarePng} alt="" draggable={false} />
        <div className="echo-hotspot" />
      </div>
      <img className="echo-layer echo-sheen" src={sheenPng} alt="" draggable={false} />
    </div>
  );
}
