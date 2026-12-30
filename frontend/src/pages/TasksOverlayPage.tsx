import { invoke } from '@tauri-apps/api/core';
import { useState } from 'react';
import { isTauri } from '../lib/api';
import { readVoiceTasks, type TaskAction, type TaskStatus, type VoiceTask, type VoiceTasksSnapshot } from '../lib/voice-state';
import { CrackedPlanet } from './CrackedPlanet';
import { OverlayPanel, useOverlayPolling } from './OverlayPanel';
import './tasks-overlay.css';

export const statusLabels: Record<TaskStatus, string> = {
  waiting: 'Needs your OK',
  queued: 'Queued',
  running: 'In progress',
  done: 'Done',
  failed: 'Failed',
  declined: 'Declined',
  prepared: 'Prepared',
  cancel_requested: 'Cancelling',
  cancelled: 'Cancelled',
  interrupted: 'Needs attention',
};

export const categoryLabels: Record<VoiceTask['category'], string> = {
  coding: 'Coding',
  web: 'Web search',
  research: 'Research',
  agent: 'Agent',
  other: 'Action',
};

export function Action({ action }: { action: TaskAction }) {
  return (
    <p className="task-action">
      <span className={`task-dot task-${action.status}`} role="img" aria-label={statusLabels[action.status]} title={statusLabels[action.status]} />
      <span><b>{action.label}</b>{action.detail && ` ${action.detail}`}</span>
    </p>
  );
}

function Task({ task, connected }: { task: VoiceTask; connected: boolean }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const manage = async (action: 'cancel' | 'delete' | 'resolve') => {
    const prompt = action === 'resolve'
      ? 'Have you verified that the Coder worker, Devin launcher, session and all other associated work have stopped? This marks the task as failed with an unknown outcome and may complete a previously requested deletion. It will not restart or remove files.'
      : `${action === 'cancel' ? 'Cancel' : 'Delete'} this Coder task? Its linked Devin session may also be stopped. Files and worktrees will be kept.`;
    if (!task.coder_task_id || !window.confirm(
      prompt
    )) return;
    setBusy(true);
    setError('');
    try {
      const token = await invoke<string>('coder_task_token');
      const port = Number(new URLSearchParams(window.location.search).get('voice_port'));
      if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid Hydro port');
      const response = await fetch(`http://127.0.0.1:${port}/voice/coder-tasks`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ action, task_id: task.coder_task_id }),
      });
      const payload: { error?: string } = await response.json();
      if (!response.ok) throw new Error(payload.error || 'Task action failed');
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  };
  return (
    <li className="task">
      <div className="task-meta">
        {task.status === 'failed' && <CrackedPlanet className="task-cracked" />}
        <span className="task-category">{categoryLabels[task.category]}</span>
        <span className={`task-status task-${task.status}`}>{statusLabels[task.status]}</span>
        <time>{new Date(task.started_at * 1000).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}</time>
      </div>
      <h2>{task.request}</h2>
      {task.coder_task_id && (
        <div className="task-controls" onMouseDown={(event) => event.stopPropagation()}>
          {!['cancelled', 'interrupted'].includes(task.status) && (task.coder_has_devin || !['done', 'failed'].includes(task.status)) && (
            <button type="button" disabled={!connected || busy || !isTauri()} onClick={() => void manage('cancel')}>{task.status === 'cancel_requested' ? 'Retry cancel' : 'Cancel'}</button>
          )}
          {task.coder_recoverable && (
            <button type="button" disabled={!connected || busy || !isTauri()} onClick={() => void manage('resolve')}>Resolve</button>
          )}
          <button type="button" disabled={!connected || busy || !isTauri()} onClick={() => void manage('delete')}>Delete</button>
        </div>
      )}
      {error && <p role="alert">{error}</p>}
      <ul className="task-steps">
        {task.steps.map((step, i) => (
          <li key={i}>
            <Action action={step} />
            {step.steps.length > 0 && (
              <ul className="task-substeps">
                {step.steps.map((action, j) => <li key={j}><Action action={action} /></li>)}
              </ul>
            )}
            {step.result && (
              <details className="task-result">
                <summary>{step.status === 'failed' ? 'Show error' : 'Show result'}</summary>
                <p>{step.result}</p>
              </details>
            )}
          </li>
        ))}
      </ul>
    </li>
  );
}

export function TasksOverlay({ snapshot, connected }: { snapshot: VoiceTasksSnapshot | null; connected: boolean }) {
  const tasks = snapshot?.tasks ?? [];
  const active = tasks.filter(({ status }) => ['waiting', 'queued', 'running', 'cancel_requested'].includes(status)).length;
  return (
    <OverlayPanel title="Hydro tasks" className="tasks-card">
      <p className="tasks-summary" role="status">
        {connected ? `${active} active, ${tasks.length - active} finished` : 'Hydro unavailable'}
      </p>
      <div className="tasks-list" tabIndex={0} role="region" aria-label="Delegated tasks">
        {tasks.length === 0
          ? <p className="tasks-empty">No tasks yet. Ask Hydro to search the web, write code or brief an agent.</p>
          : <ul>{tasks.map((task) => <Task key={task.id} task={task} connected={connected} />)}</ul>}
      </div>
    </OverlayPanel>
  );
}

export default function TasksOverlayPage() {
  return <TasksOverlay {...useOverlayPolling(readVoiceTasks)} />;
}
