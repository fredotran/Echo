import { invoke } from '@tauri-apps/api/core';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { isTauri } from '../lib/api';
import { readVoiceTasks, type VoiceTask } from '../lib/voice-state';
import { CrackedPlanet } from './CrackedPlanet';
import { useOverlayPolling } from './OverlayPanel';
import { useOverlayWindow } from './overlay-window';
import { dismissPopup, popupTasks, readDismissed } from './task-popups';
import { Action, categoryLabels, statusLabels } from './TasksOverlayPage';
import './tasks-overlay.css';
import './task-popup.css';

const MAX_CARDS = 3;
const MAX_CHARS = 160;

function shorten(text: string) {
  return text.length > MAX_CHARS ? `${text.slice(0, MAX_CHARS - 1).trimEnd()}…` : text;
}

export function TaskPopups({ tasks, onDismiss }: { tasks: VoiceTask[]; onDismiss: (task: VoiceTask) => void }) {
  return (
    <>
      {tasks.slice(0, MAX_CARDS).map((task) => {
        const step = task.steps[task.steps.length - 1];
        const action = step?.steps[step.steps.length - 1] ?? step;
        const finished = task.status === 'done' || task.status === 'failed';
        return (
          <article key={task.id} className={`popup-card popup-${task.status}`}>
            {task.status === 'failed'
              ? <CrackedPlanet className="popup-cracked" />
              : <span className="popup-planet" aria-hidden="true" />}
            <div className="popup-body">
              <div className="task-meta">
                <span className="task-category">{categoryLabels[task.category]}</span>
                <span className={`task-status task-${task.status}`}>{statusLabels[task.status]}</span>
              </div>
              <h2>{shorten(task.request)}</h2>
              {finished && step?.result
                ? <p className="popup-result">{shorten(step.result)}</p>
                : action && <Action action={{ ...action, detail: shorten(action.detail) }} />}
            </div>
            <button type="button" className="voice-control popup-dismiss" aria-label="Dismiss" title="Dismiss" onClick={() => onDismiss(task)}>×</button>
          </article>
        );
      })}
      {tasks.length > MAX_CARDS && <p className="popup-more">+{tasks.length - MAX_CARDS} more</p>}
    </>
  );
}

export default function TaskPopupPage() {
  const { snapshot, connected } = useOverlayPolling(readVoiceTasks);
  const { startDrag, close } = useOverlayWindow();
  const [dismissed, setDismissed] = useState(readDismissed);
  const stack = useRef<HTMLElement>(null);
  const tasks = connected && snapshot ? popupTasks(snapshot.tasks, Date.now() / 1000, dismissed) : [];
  const empty = tasks.length === 0;

  useLayoutEffect(() => {
    if (!stack.current || !isTauri()) return;
    const observer = new ResizeObserver(([entry]) => {
      const height = Math.ceil(entry.target.getBoundingClientRect().height);
      if (height > 0) invoke('resize_task_popup', { height }).catch((error) => console.error('Unable to resize pop-up', error));
    });
    observer.observe(stack.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!empty) return;
    // Leave time for the first response before giving up.
    const timer = setTimeout(close, connected ? 0 : 3000);
    return () => clearTimeout(timer);
    // `close` is recreated on each render and would restart the timer.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [empty, connected]);

  return (
    <main ref={stack} className="popup-stack" role="status" onMouseDown={startDrag}>
      <TaskPopups
        tasks={tasks}
        onDismiss={(task) => {
          dismissPopup(task);
          setDismissed(readDismissed());
        }}
      />
    </main>
  );
}
