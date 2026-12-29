import { useLayoutEffect, useRef } from 'react';
import { readVoiceDebug, type TranscriptEntry, type VoiceDebugSnapshot } from '../lib/voice-state';
import { OverlayPanel, useOverlayPolling } from './OverlayPanel';
import './debug-overlay.css';

const stateLabels: Record<VoiceDebugSnapshot['state'], string> = {
  idle: 'Standing by',
  listening: 'Listening',
  processing: 'Thinking',
  speaking: 'Speaking',
  muted: 'Mic muted',
  error: 'Error',
};

function speaker(role: TranscriptEntry['role'], assistantName: string) {
  if (role === 'user') return 'You';
  return role === 'assistant' ? assistantName : 'Ignored (echo)';
}

export function DebugOverlay({ snapshot, connected }: { snapshot: VoiceDebugSnapshot | null; connected: boolean }) {
  const log = useRef<HTMLDivElement>(null);
  const followLatest = useRef(true);
  const entries = snapshot?.transcript ?? [];
  const latest = entries[entries.length - 1]?.id;

  useLayoutEffect(() => {
    if (log.current && followLatest.current) log.current.scrollTop = log.current.scrollHeight;
  }, [latest]);

  return (
    <OverlayPanel title="Hydro debug" className="debug-card">
      <dl className="debug-stats">
        <div><dt>State</dt><dd>{connected && snapshot ? stateLabels[snapshot.state] : 'Unavailable'}</dd></div>
        <div><dt>Mic</dt><dd>{connected && snapshot ? `${Math.round(snapshot.input_level * 100)}%` : '–'}</dd></div>
        <div><dt>Output</dt><dd>{connected && snapshot ? `${Math.round(snapshot.output_level * 100)}%` : '–'}</dd></div>
      </dl>
      <div
        ref={log}
        className="debug-log"
        role="log"
        aria-label="Conversation transcript"
        tabIndex={0}
        onScroll={({ currentTarget: el }) => {
          followLatest.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
        }}
      >
        {entries.length === 0 && <p className="debug-empty">No transcript yet.</p>}
        {entries.map((entry, i) => (
          <div key={entry.id} className={`debug-entry debug-${entry.role}`}>
            {entries[i - 1]?.role !== entry.role && (
              <div className="debug-meta">
                <span>{speaker(entry.role, snapshot?.assistant_name || 'Hydro')}</span>
                <time>{new Date(entry.time * 1000).toLocaleTimeString('en-GB')}</time>
              </div>
            )}
            <p>{entry.text}</p>
          </div>
        ))}
      </div>
    </OverlayPanel>
  );
}

export default function DebugOverlayPage() {
  return <DebugOverlay {...useOverlayPolling(readVoiceDebug)} />;
}
