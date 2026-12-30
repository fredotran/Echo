import { useEffect, useRef, useState } from 'react';
import { isTauri } from '../lib/api';
import { VoiceStateClient, type VoiceSnapshot, type VoiceStatus } from '../lib/voice-state';
import { CrackedPlanet } from './CrackedPlanet';
import { useOverlayTier, type OverlayTier } from './overlay-tier';
import { useOverlayWindow } from './overlay-window';
import { useTaskPopupTrigger } from './task-popups';
import './voice-overlay.css';

type DisplayStatus = VoiceStatus | { state: 'unavailable' };

function Waveform({ level, state, visible }: { level: number; state: string; visible: boolean }) {
  const bars = useRef<SVGGElement>(null);
  const target = useRef(level);
  target.current = Math.max(0, Math.min(1, level));

  useEffect(() => {
    if (!visible) return;
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let frame = 0;
    let smoothed = 0;
    const draw = (time: number) => {
      const desired = target.current;
      smoothed += (desired - smoothed) * (desired > smoothed ? 0.35 : 0.08);
      bars.current?.querySelectorAll('rect').forEach((bar, i) => {
        const shape = 0.3 + 0.7 * Math.sin((i + 1) * 2.37 + time / 650) ** 2;
        const height = 5 + (motion.matches ? desired : smoothed) * 95 * shape;
        bar.setAttribute('y', String(60 - height / 2));
        bar.setAttribute('height', String(height));
      });
      if (!motion.matches) frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [state, visible]);

  useEffect(() => {
    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    bars.current?.querySelectorAll('rect').forEach((bar) => {
      const height = 5 + target.current * 50;
      bar.setAttribute('y', String(60 - height / 2));
      bar.setAttribute('height', String(height));
    });
  }, [level]);

  return (
    <svg viewBox="0 0 220 120" className="voice-wave" aria-hidden="true">
      <g ref={bars}>
        {Array.from({ length: 19 }, (_, i) => (
          <rect key={i} x={i * 11 + 7} y="57.5" width="4" height="5" rx="2" />
        ))}
      </g>
    </svg>
  );
}

function VoiceVisual({ status }: { status: DisplayStatus }) {
  const state = status.state;
  const level = state === 'listening' ? status.input_level : state === 'speaking' ? status.output_level : 0;
  return (
    <div className={`voice-visual visual-${state === 'speaking' ? 'response' : state}`} aria-hidden="true">
      <div className="voice-aura" />
      <div className="voice-radar" />
      <div className="voice-orbit orbit-one" />
      <div className="voice-orbit orbit-two" />
      <svg className="voice-constellation" viewBox="0 0 200 200">
        <path d="M25 105 60 40 112 57 165 32 180 100 140 151 75 153 25 105 112 57 140 151 60 40 165 32" />
        {[['25', '105'], ['60', '40'], ['112', '57'], ['165', '32'], ['180', '100'], ['140', '151'], ['75', '153']].map(([x, y]) => (
          <circle key={`${x}-${y}`} cx={x} cy={y} r="3" />
        ))}
      </svg>
      <div className="voice-core" />
      <div className="voice-thinker"><span /><span /><span /></div>
      <svg className="voice-eclipse" viewBox="0 0 100 100">
        <circle className="eclipse-corona" cx="50" cy="50" r="35" />
        <circle className="eclipse-moon" cx="50" cy="50" r="33" />
        <path className="eclipse-rim" d="M27 26A33 33 0 0 1 82 42" />
        <path className="eclipse-mic" d="M50 34a6 6 0 0 1 6 6v9a6 6 0 0 1-12 0v-9a6 6 0 0 1 6-6zM38 48a12 12 0 0 0 24 0M50 60v7M43 67h14M35 33l30 35" />
      </svg>
      <CrackedPlanet className="voice-cracked" />
      <Waveform level={level} state={state} visible={state === 'listening' || state === 'speaking'} />
    </div>
  );
}

const labels: Record<DisplayStatus['state'], { title: string; detail: string }> = {
  idle: { title: 'Standing by', detail: 'Say the wake word.' },
  listening: { title: 'Listening', detail: 'Voice link active.' },
  processing: { title: 'Thinking', detail: 'Preparing a response.' },
  speaking: { title: 'Speaking', detail: 'You can interrupt.' },
  muted: { title: 'Mic muted', detail: 'Unmute to continue.' },
  error: { title: 'Error', detail: 'Check the voice channel.' },
  off: { title: 'Offline', detail: 'Start Hydro.' },
  unavailable: { title: 'Unavailable', detail: 'Check the connection.' },
};

function formatUptime(seconds: number) {
  const total = Math.max(0, Math.floor(seconds));
  if (total < 60) return `${total}s`;
  if (total < 3600) return `${Math.floor(total / 60)}m ${total % 60}s`;
  return `${Math.floor(total / 3600)}h ${Math.floor((total % 3600) / 60)}m`;
}

function VoiceMeter({ label, value }: { label: string; value?: number }) {
  const percent = value === undefined ? null : Math.round(Math.max(0, Math.min(1, value)) * 100);
  const text = percent === null ? 'unavailable' : `${percent}%`;
  return (
    <div className="voice-meter">
      <div className="voice-meter-heading"><span>{label}</span><span>{text}</span></div>
      <div
        className="voice-meter-track"
        role="progressbar"
        aria-label={`${label} level`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent ?? 0}
        aria-valuetext={text}
      >
        <span style={{ width: `${percent ?? 0}%` }} />
      </div>
    </div>
  );
}

type OverlayToggle = (label: 'debug' | 'tasks') => unknown;

function VoiceInsights({ status, tier, toggle }: { status: DisplayStatus; tier: OverlayTier; toggle: OverlayToggle }) {
  const snapshot: VoiceSnapshot | null = 'assistant_name' in status ? status : null;
  const extended = tier === 'wide' || tier === 'immersive';
  const session = snapshot ? (snapshot.session_active ? 'active' : 'standby') : 'unavailable';
  return (
    <aside className="voice-insights" aria-label="Voice telemetry">
      <div className="voice-meters">
        <VoiceMeter label="Mic" value={snapshot?.input_level} />
        <VoiceMeter label="Output" value={snapshot?.output_level} />
      </div>
      {extended && (
        <>
          <dl className="voice-facts">
            <div><dt>Channel</dt><dd>{snapshot?.channel_status ?? 'offline'}</dd></div>
            <div><dt>Session</dt><dd>{session}</dd></div>
            <div><dt>Uptime</dt><dd>{snapshot ? formatUptime(snapshot.uptime_s) : '–'}</dd></div>
          </dl>
          <div className="voice-quick-actions" aria-label="Overlay shortcuts">
            <button type="button" className="voice-quick-action" disabled={!isTauri()} onClick={() => toggle('tasks')}>
              <span aria-hidden="true">✓</span><span>Tasks</span>
            </button>
            <button type="button" className="voice-quick-action" disabled={!isTauri()} onClick={() => toggle('debug')}>
              <span aria-hidden="true">≡</span><span>Transcript</span>
            </button>
          </div>
        </>
      )}
      {tier === 'immersive' && (
        <p className="voice-privacy-note">Conversation text stays in the separate transcript panel.</p>
      )}
    </aside>
  );
}

export function VoiceOverlay({ status, tier: requestedTier }: { status: DisplayStatus; tier?: OverlayTier }) {
  const previous = useRef(status.state);
  const [interrupted, setInterrupted] = useState(false);
  const detectedTier = useOverlayTier();
  const tier = requestedTier ?? detectedTier;
  const { windowError, minimize, close, toggle, startDrag, setOverlaySize } = useOverlayWindow();
  useEffect(() => {
    const bargeIn = previous.current === 'speaking' && status.state === 'listening';
    previous.current = status.state;
    setInterrupted(bargeIn);
    if (bargeIn) {
      const timer = setTimeout(() => setInterrupted(false), 600);
      return () => clearTimeout(timer);
    }
  }, [status.state]);
  const label = labels[status.state];
  const snapshot: VoiceSnapshot | null = 'assistant_name' in status ? status : null;

  return (
    <main className={`voice-card tier-${tier} voice-${status.state}${status.state === 'speaking' ? ' voice-response' : ''}${interrupted ? ' voice-interrupted' : ''}`} onMouseDown={startDrag}>
      <header className="voice-header">
        <div className="voice-drag" role="group" aria-label="Move overlay" title="Drag anywhere to move">
          <span className="voice-drag-grip" aria-hidden="true">⠿</span>
          <span className="voice-brand" tabIndex={0} title={snapshot?.assistant_name || 'HYDRO'}>{snapshot?.assistant_name || 'HYDRO'}</span>
        </div>
        <div className="voice-controls">
          <button type="button" className="voice-control voice-control-tasks" aria-label="Toggle tasks overlay" title="Show or hide delegated tasks" disabled={!isTauri()} onClick={() => toggle('tasks')}>✓</button>
          <button type="button" className="voice-control voice-control-debug" aria-label="Toggle debug overlay" title="Show or hide transcripts" disabled={!isTauri()} onClick={() => toggle('debug')}>≡</button>
          <button type="button" className="voice-control" aria-label="Minimize overlay" title="Minimize overlay" disabled={!isTauri()} onClick={minimize}>−</button>
          <button type="button" className="voice-control" aria-label="Close overlay" title="Close overlay (Hydro keeps running)" disabled={!isTauri()} onClick={close}>×</button>
        </div>
      </header>
      <section className="voice-content" aria-label="Voice status" tabIndex={0}>
        <VoiceVisual status={status} />
        <div className="voice-copy" aria-live="polite" aria-atomic="true">
          <h1>{snapshot?.exit_requested ? 'Shutting down…' : label.title}</h1>
          <p className="voice-detail">{label.detail}</p>
        </div>
        {tier !== 'compact' && <VoiceInsights status={status} tier={tier} toggle={toggle} />}
      </section>
      <button
        type="button"
        className="voice-size-toggle"
        aria-label={tier === 'compact' ? 'Expand overlay' : 'Shrink overlay'}
        title={tier === 'compact' ? 'Switch to the large dashboard size' : 'Back to the compact size'}
        disabled={!isTauri()}
        onClick={() => setOverlaySize(tier === 'compact')}
      >
        <svg viewBox="0 0 24 24" aria-hidden="true">
          {tier === 'compact'
            ? <path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7 7" />
            : <path d="M4 14h6v6M20 10h-6V4M14 10l7-7M3 21l7 7" />}
        </svg>
      </button>
      {windowError && <p className="voice-window-error" role="alert">{windowError}</p>}
    </main>
  );
}

export default function VoiceOverlayPage() {
  const [status, setStatus] = useState<DisplayStatus>({ state: 'off' });
  useTaskPopupTrigger();
  useEffect(() => {
    document.documentElement.classList.add('voice-window');
    const port = new URLSearchParams(window.location.search).get('voice_port');
    let client: VoiceStateClient;
    try {
      client = new VoiceStateClient(port === null ? undefined : Number(port));
    } catch (error) {
      console.error('Invalid Hydro status port', error);
      setStatus({ state: 'unavailable' });
      return () => document.documentElement.classList.remove('voice-window');
    }
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      let next: DisplayStatus;
      try {
        next = await client.poll(controller.signal);
      } catch {
        if (controller.signal.aborted) return;
        next = { state: 'unavailable' };
      }
      if (controller.signal.aborted) return;
      setStatus(next);
      const active = ['listening', 'processing', 'speaking'].includes(next.state)
        && !('exit_requested' in next && next.exit_requested);
      timer = setTimeout(poll, active ? 66 : next.state === 'off' || next.state === 'unavailable' ? 2000 : 300);
    };
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
      document.documentElement.classList.remove('voice-window');
    };
  }, []);
  return <VoiceOverlay status={status} />;
}
