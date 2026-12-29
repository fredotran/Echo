import { renderToStaticMarkup } from 'react-dom/server';
import { expect, it } from 'vitest';
import type { VoiceDebugSnapshot } from '../lib/voice-state';
import { DebugOverlay } from './DebugOverlayPage';

const snapshot: VoiceDebugSnapshot = {
  state: 'processing', channel_status: 'connected', input_level: 0.5, output_level: 0,
  session_active: true, assistant_name: 'Echo', last_user_text: '', last_assistant_text: '',
  exit_requested: false, uptime_s: 2,
  transcript: [
    { id: 1, role: 'user', text: 'Bonjour', time: 1 },
    { id: 2, role: 'assistant', text: 'First sentence.', time: 2 },
    { id: 3, role: 'assistant', text: 'Second sentence.', time: 3 },
    { id: 4, role: 'ignored', text: 'Second', time: 4 },
  ],
};

it('shows the transcript and groups consecutive sentences by speaker', () => {
  const markup = renderToStaticMarkup(<DebugOverlay snapshot={snapshot} connected />);
  for (const { text } of snapshot.transcript) expect(markup).toContain(`<p>${text}</p>`);
  expect(markup.match(/<span>Echo<\/span>/g)).toHaveLength(1);
  expect(markup).toContain('Ignored (echo)');
  expect(markup).toContain('Thinking');
});

it('keeps the transcript visible when the connection drops', () => {
  const markup = renderToStaticMarkup(<DebugOverlay snapshot={snapshot} connected={false} />);
  expect(markup).toContain('Unavailable');
  expect(markup).toContain('Bonjour');
});
