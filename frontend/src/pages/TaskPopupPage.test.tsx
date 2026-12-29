import { renderToStaticMarkup } from 'react-dom/server';
import { expect, it } from 'vitest';
import type { TaskStatus, VoiceTask } from '../lib/voice-state';
import { TaskPopups } from './TaskPopupPage';
import { popupKey, popupTasks } from './task-popups';

const task = (id: number, status: TaskStatus, updated_at: number, result = ''): VoiceTask => ({
  id, request: `Request ${id}`, category: 'web', status, started_at: 0, updated_at,
  steps: [{ label: 'web search', detail: 'news', status, result, steps: [] }],
});

it('shows recent changes, and confirmations until they are answered', () => {
  const tasks = [task(1, 'waiting', 0), task(2, 'running', 98), task(3, 'running', 50), task(4, 'done', 95), task(5, 'done', 50)];
  expect(popupTasks(tasks, 100, []).map(({ id }) => id)).toEqual([1, 2, 4]);
});

it('keeps a dismissed task hidden until its status changes', () => {
  const running = task(1, 'running', 99);
  const dismissed = [popupKey(running)];
  expect(popupTasks([running], 100, dismissed)).toEqual([]);
  expect(popupTasks([task(1, 'done', 100)], 100, dismissed)).toHaveLength(1);
});

it('marks only failed tasks with the cracked planet', () => {
  const render = (status: TaskStatus) => renderToStaticMarkup(<TaskPopups tasks={[task(1, status, 0)]} onDismiss={() => {}} />);
  expect(render('failed')).toContain('cracked-planet');
  expect(render('done')).not.toContain('cracked-planet');
});

it('summarises results and limits the number of cards', () => {
  const tasks = [task(1, 'done', 0, 'x'.repeat(500)), ...[2, 3, 4, 5].map((id) => task(id, 'running', 0))];
  const markup = renderToStaticMarkup(<TaskPopups tasks={tasks} onDismiss={() => {}} />);
  expect(markup).toContain(`${'x'.repeat(159)}…`);
  expect(markup).toContain('+2 more');
  expect(markup).not.toContain('Request 4');
});
