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

function Task({ task }: { task: VoiceTask }) {
  return (
    <li className="task">
      <div className="task-meta">
        {task.status === 'failed' && <CrackedPlanet className="task-cracked" />}
        <span className="task-category">{categoryLabels[task.category]}</span>
        <span className={`task-status task-${task.status}`}>{statusLabels[task.status]}</span>
        <time>{new Date(task.started_at * 1000).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}</time>
      </div>
      <h2>{task.request}</h2>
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
  const active = tasks.filter(({ status }) => ['waiting', 'queued', 'running'].includes(status)).length;
  return (
    <OverlayPanel title="Hydro tasks" className="tasks-card">
      <p className="tasks-summary" role="status">
        {connected ? `${active} active, ${tasks.length - active} finished` : 'Hydro unavailable'}
      </p>
      <div className="tasks-list" tabIndex={0} role="region" aria-label="Delegated tasks">
        {tasks.length === 0
          ? <p className="tasks-empty">No tasks yet. Ask Hydro to search the web, write code or brief an agent.</p>
          : <ul>{tasks.map((task) => <Task key={task.id} task={task} />)}</ul>}
      </div>
    </OverlayPanel>
  );
}

export default function TasksOverlayPage() {
  return <TasksOverlay {...useOverlayPolling(readVoiceTasks)} />;
}
