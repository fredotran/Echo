import { useEffect, useState, type ReactNode } from 'react';
import { isTauri } from '../lib/api';
import { useOverlayWindow } from './overlay-window';
import logoComposite from '../assets/echo-logo/composite.png';
import './voice-overlay.css';
import './overlay-panel.css';

/** Window frame shared by the secondary overlays. */
export function OverlayPanel({ title, className, children }: { title: string; className: string; children: ReactNode }) {
  const { windowError, minimize, close, startDrag } = useOverlayWindow();
  return (
    <main className={`voice-card overlay-panel ${className}`} onMouseDown={startDrag}>
      <header className="voice-header">
        <div className="voice-drag" role="group" aria-label="Move overlay" title="Drag anywhere to move">
          <span className="voice-drag-grip" aria-hidden="true">⠿</span>
          <img className="voice-logo" src={logoComposite} alt="" aria-hidden="true" draggable={false} />
          <span className="voice-brand">{title}</span>
        </div>
        <div className="voice-controls">
          <button type="button" className="voice-control" aria-label="Minimize overlay" title="Minimize overlay" disabled={!isTauri()} onClick={minimize}>−</button>
          <button type="button" className="voice-control" aria-label="Close overlay" title="Close overlay" disabled={!isTauri()} onClick={close}>×</button>
        </div>
      </header>
      {children}
      {windowError && <p className="voice-window-error" role="alert">{windowError}</p>}
    </main>
  );
}

/** Poll Hydro's status port; the last snapshot is kept when the connection drops. */
export function useOverlayPolling<T>(read: (port: number, signal: AbortSignal) => Promise<T>) {
  const [snapshot, setSnapshot] = useState<T | null>(null);
  const [connected, setConnected] = useState(false);
  useEffect(() => {
    document.documentElement.classList.add('voice-window');
    const port = Number(new URLSearchParams(window.location.search).get('voice_port') ?? 8010);
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      let ok = false;
      try {
        const next = await read(port, controller.signal);
        if (controller.signal.aborted) return;
        setSnapshot(next);
        ok = true;
      } catch (error) {
        if (controller.signal.aborted) return;
        console.warn('Hydro status unavailable', error);
      }
      setConnected(ok);
      timer = setTimeout(poll, ok ? 300 : 2000);
    };
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
      document.documentElement.classList.remove('voice-window');
    };
  }, [read]);
  return { snapshot, connected };
}
