import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, expect, it, vi } from 'vitest';
import { readVoiceTasks, type VoiceTasksSnapshot } from '../lib/voice-state';
import { TasksOverlay } from './TasksOverlayPage';

const snapshot: VoiceTasksSnapshot = {
  state: 'idle', channel_status: 'connected', input_level: 0, output_level: 0,
  session_active: false, assistant_name: 'Hydro', last_user_text: '', last_assistant_text: '',
  exit_requested: false, uptime_s: 2,
  tasks: [
    { id: 2, request: 'Fix the login bug', category: 'coding', status: 'waiting', started_at: 2, updated_at: 2,
      steps: [{ label: 'confirmation', detail: 'Launch Devin?', status: 'waiting', result: '', steps: [] }] },
    { id: 1, request: 'Ask Sherlock', category: 'web', status: 'done', started_at: 1, updated_at: 1,
      steps: [{ label: 'Sherlock', detail: 'Find papers', status: 'done', result: 'Found three.',
        steps: [{ label: 'web search', detail: 'papers', status: 'done' }] }] },
  ],
};

afterEach(() => vi.unstubAllGlobals());

it('shows each request with its progress, nested actions and result', () => {
  const markup = renderToStaticMarkup(<TasksOverlay snapshot={snapshot} connected />);
  for (const text of ['1 active, 1 finished', 'Fix the login bug', 'Needs your OK', 'Launch Devin?',
    'Web search', 'Sherlock', 'papers', 'Found three.']) expect(markup).toContain(text);
});

it('rejects malformed tasks', async () => {
  const respond = (tasks: unknown) => vi.stubGlobal('fetch', async () => new Response(JSON.stringify({ ...snapshot, tasks })));
  const { signal } = new AbortController();
  respond(snapshot.tasks);
  await expect(readVoiceTasks(8010, signal)).resolves.toEqual(snapshot);
  respond([{ ...snapshot.tasks[0], steps: [{ label: 'x' }] }]);
  await expect(readVoiceTasks(8010, signal)).rejects.toThrow('Invalid voice tasks snapshot');
});

it('shows persisted Coder state and a delete control', async () => {
  const task = {
    id: 'a'.repeat(32), coder_task_id: 'a'.repeat(32), request: 'Build a script',
    category: 'coding' as const, status: 'cancel_requested' as const,
    started_at: 1, updated_at: 2, steps: [],
  };
  const markup = renderToStaticMarkup(
    <TasksOverlay snapshot={{ ...snapshot, tasks: [task] }} connected />
  );
  expect(markup).toContain('Cancelling');
  expect(markup).toContain('Delete');
  vi.stubGlobal('fetch', async () => new Response(JSON.stringify({ ...snapshot, tasks: [task] })));
  await expect(readVoiceTasks(8010, new AbortController().signal))
    .resolves.toMatchObject({ tasks: [task] });
});

it('offers explicit resolution for an uncertain Coder task', () => {
  const task = {
    id: 'a'.repeat(32), coder_task_id: 'a'.repeat(32), coder_recoverable: true,
    request: 'Build a script', category: 'coding' as const,
    status: 'interrupted' as const, started_at: 1, updated_at: 2, steps: [],
  };
  const markup = renderToStaticMarkup(
    <TasksOverlay snapshot={{ ...snapshot, tasks: [task] }} connected />
  );
  expect(markup).toContain('Resolve');
  expect(markup).toContain('Needs attention');
});
