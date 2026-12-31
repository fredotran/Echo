import { useEffect, useRef, useState } from 'react';
import { isTauri } from '../lib/api';
import { VoiceStateClient, type VoiceSnapshot, type VoiceStatus } from '../lib/voice-state';
import { AnimatedEchoLogo } from '../components/AnimatedEchoLogo';
import logoComposite from '../assets/echo-logo/composite.png';
import { useOverlayTier, type OverlayTier } from './overlay-tier';
import { useOverlayWindow } from './overlay-window';
import { useTaskPopupTrigger } from './task-popups';
import './voice-overlay.css';

type DisplayStatus = VoiceStatus | { state: 'unavailable' };

function VoiceVisual({ status }: { status: DisplayStatus }) {
  const state = status.state;
  const listening = state === 'listening';
  const speaking = state === 'speaking';
  const level = listening && 'input_level' in status ? status.input_level
    : speaking && 'output_level' in status ? status.output_level : 0;
  const bands = listening && 'input_bands' in status ? status.input_bands
    : speaking && 'output_bands' in status ? status.output_bands : undefined;
  const tone = listening && 'input_tone' in status ? status.input_tone
    : speaking && 'output_tone' in status ? status.output_tone : 0;
  return (
    <div className={`voice-visual visual-${speaking ? 'response' : state}`} aria-hidden="true">
      <div className="voice-aura" />
      <AnimatedEchoLogo state={state} level={level} bands={bands} tone={tone} />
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
          <img className="voice-logo" src={logoComposite} alt="" aria-hidden="true" draggable={false} />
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
