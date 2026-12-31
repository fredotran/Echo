import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { VoiceOverlay } from './VoiceOverlayPage';
import type { VoiceSnapshot } from '../lib/voice-state';

const snapshot: VoiceSnapshot = {
  state: 'listening',
  channel_status: 'connected',
  input_level: 0.6,
  output_level: 0.2,
  session_active: true,
  assistant_name: 'Hydro',
  last_user_text: 'Bonjour',
  last_assistant_text: 'Salut',
  exit_requested: false,
  uptime_s: 2,
};

describe('voice overlay', () => {
  it('gives each state its own panel and visual', () => {
    for (const [state, visual] of [
      ['listening', 'listening'], ['processing', 'processing'], ['speaking', 'response'],
      ['muted', 'muted'], ['error', 'error'],
    ] as const) {
      const markup = renderToStaticMarkup(<VoiceOverlay status={{ ...snapshot, state }} />);
      expect(markup).toContain(`voice-card tier-compact voice-${state}`);
      expect(markup).toContain(`visual-${visual}"`);
      expect(markup).toContain(`echo-logo echo-${state}`);
      expect(markup).toContain('voice-logo');
    }
  });

  it('keeps controls and English status labels without conversation text', () => {
    const listening = renderToStaticMarkup(<VoiceOverlay status={snapshot} />);
    expect(listening).toContain('aria-label="Move overlay"');
    expect(listening).toContain('Drag anywhere to move');
    expect(listening).toContain('aria-label="Minimize overlay"');
    expect(listening).toContain('aria-label="Close overlay"');
    for (const [state, expected] of [
      ['idle', 'Standing by'],
      ['listening', 'Listening'],
      ['processing', 'Thinking'],
      ['speaking', 'Speaking'],
      ['muted', 'Mic muted'],
      ['error', 'Error'],
    ] as const) {
      const markup = renderToStaticMarkup(<VoiceOverlay status={{ ...snapshot, state }} />);
      expect(markup).toContain(expected);
      expect(markup).not.toContain('Bonjour');
      expect(markup).not.toContain('Salut');
    }
    expect(renderToStaticMarkup(<VoiceOverlay status={{ state: 'off' }} />)).toContain('Offline');
    expect(renderToStaticMarkup(<VoiceOverlay status={{ state: 'unavailable' }} />)).toContain('Unavailable');
    expect(renderToStaticMarkup(<VoiceOverlay status={{ ...snapshot, exit_requested: true }} />))
      .toContain('Shutting down');
  });

  it('keeps long names accessible without displaying long transcripts', () => {
    const name = 'Assistant' + 'LongName'.repeat(20);
    const transcript = `${'UnbrokenText'.repeat(100)}\nSecond line`;
    const markup = renderToStaticMarkup(
      <VoiceOverlay status={{ ...snapshot, state: 'speaking', assistant_name: name, last_assistant_text: transcript }} />,
    );
    expect(markup).toContain(name);
    expect(markup).not.toContain(transcript);
    expect(markup).toContain('aria-label="Voice status"');
    expect(markup).toContain('class="voice-copy" aria-live="polite" aria-atomic="true"');
    expect(markup).toContain('class="voice-brand" tabindex="0"');
  });

  it('progressively exposes non-sensitive information across the four tiers', () => {
    const compact = renderToStaticMarkup(<VoiceOverlay status={snapshot} tier="compact" />);
    expect(compact).toContain('tier-compact');
    expect(compact).not.toContain('voice-insights');

    const comfort = renderToStaticMarkup(<VoiceOverlay status={snapshot} tier="comfort" />);
    expect(comfort).toContain('tier-comfort');
    expect(comfort).toContain('aria-label="Voice telemetry"');
    expect(comfort).toContain('60%');
    expect(comfort).toContain('20%');
    expect(comfort).not.toContain('voice-quick-actions');

    const wide = renderToStaticMarkup(<VoiceOverlay status={snapshot} tier="wide" />);
    expect(wide).toContain('tier-wide');
    expect(wide).toContain('voice-quick-actions');
    expect(wide).toContain('Channel');
    expect(wide).toContain('connected');
    expect(wide).toContain('Session');
    expect(wide).toContain('active');
    expect(wide).toContain('Uptime');
    expect(wide).toContain('2s');

    const immersive = renderToStaticMarkup(<VoiceOverlay status={snapshot} tier="immersive" />);
    expect(immersive).toContain('tier-immersive');
    expect(immersive).toContain('Conversation text stays in the separate transcript panel.');
    for (const markup of [compact, comfort, wide, immersive]) {
      expect(markup).not.toContain('Bonjour');
      expect(markup).not.toContain('Salut');
    }
  });

  it('exposes a size toggle reflecting the current tier', () => {
    const compact = renderToStaticMarkup(<VoiceOverlay status={snapshot} tier="compact" />);
    expect(compact).toContain('aria-label="Expand overlay"');
    expect(compact).toContain('Switch to the large dashboard size');
    expect(compact).toContain('voice-size-toggle');

    const expanded = renderToStaticMarkup(<VoiceOverlay status={snapshot} tier="immersive" />);
    expect(expanded).toContain('aria-label="Shrink overlay"');
    expect(expanded).toContain('Back to the compact size');
    expect(expanded).toContain('voice-size-toggle');
  });
});
