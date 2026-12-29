// Must stay the first import: fills in crypto.randomUUID before any module uses it.
import './lib/polyfills';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter } from 'react-router';
import { ErrorBoundary } from './components/ErrorBoundary';
import App from './App';
import DebugOverlayPage from './pages/DebugOverlayPage';
import TaskPopupPage from './pages/TaskPopupPage';
import TasksOverlayPage from './pages/TasksOverlayPage';
import VoiceOverlayPage from './pages/VoiceOverlayPage';
import { initApiBase } from './lib/api';
import { initAnalytics } from './lib/analytics';
import './index.css';

function applyTheme() {
  try {
    const raw = localStorage.getItem('openjarvis-settings');
    const settings = raw ? JSON.parse(raw) : {};
    const theme = settings.theme || 'system';
    if (theme === 'dark') {
      document.documentElement.classList.add('dark');
      document.documentElement.classList.remove('light');
    } else if (theme === 'light') {
      document.documentElement.classList.add('light');
      document.documentElement.classList.remove('dark');
    }
  } catch { /* use system default */ }
}

applyTheme();

const params = new URLSearchParams(window.location.search);
const isVoiceOverlay = window.location.pathname === '/voice-overlay' || params.has('voice_overlay');
// The standalone overlay receives its own status port and has no desktop backend.
const overlayPage = params.has('debug_overlay') ? <DebugOverlayPage />
  : params.has('tasks_overlay') ? <TasksOverlayPage />
  : params.has('task_popup') ? <TaskPopupPage />
  : isVoiceOverlay ? <VoiceOverlayPage /> : null;
const ready = overlayPage && params.has('voice_port') ? Promise.resolve() : initApiBase();
ready.finally(() => {
  if (overlayPage) {
    createRoot(document.getElementById('root')!).render(
      <StrictMode><ErrorBoundary>{overlayPage}</ErrorBoundary></StrictMode>,
    );
    return;
  }
  // Kick off analytics init in the background — it's never awaited so
  // a slow/failed identity fetch never delays UI render.
  void initAnalytics();

  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <ErrorBoundary>
        <BrowserRouter>
          <App />
        </BrowserRouter>
      </ErrorBoundary>
    </StrictMode>,
  );
});
