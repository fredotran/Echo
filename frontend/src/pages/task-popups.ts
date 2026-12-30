import { invoke } from '@tauri-apps/api/core';
import { useEffect } from 'react';
import { isTauri } from '../lib/api';
import { readVoiceTasks, type VoiceTask } from '../lib/voice-state';

const DISMISSED_KEY = 'hydro-dismissed-task-popups';
const VISIBLE_SECONDS: Record<VoiceTask['status'], number> = {
  waiting: Infinity,
  queued: 6,
  running: 6,
  declined: 6,
  done: 10,
  failed: 15,
  prepared: 10,
  cancel_requested: 10,
  cancelled: 10,
  interrupted: 15,
};

export function popupKey(task: VoiceTask): string {
  return `${task.id}:${task.status}:${task.updated_at}`;
}

export function popupTasks(tasks: VoiceTask[], nowSeconds: number, dismissed: string[]): VoiceTask[] {
  return tasks.filter((task) => nowSeconds - task.updated_at < VISIBLE_SECONDS[task.status]
    && !dismissed.includes(popupKey(task)));
}

// Shared by both windows: the voice overlay must not reopen a dismissed pop-up.
export function readDismissed(): string[] {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(DISMISSED_KEY) ?? '[]');
    return Array.isArray(value) ? value.filter((key) => typeof key === 'string') : [];
  } catch {
    return [];
  }
}

export function dismissPopup(task: VoiceTask) {
  localStorage.setItem(DISMISSED_KEY, JSON.stringify([...readDismissed(), popupKey(task)].slice(-50)));
}

/** Open the pop-up window whenever a task has news to show. */
export function useTaskPopupTrigger() {
  useEffect(() => {
    const port = Number(new URLSearchParams(window.location.search).get('voice_port'));
    if (!isTauri() || !port) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const { tasks } = await readVoiceTasks(port, controller.signal);
        if (controller.signal.aborted) return;
        if (popupTasks(tasks, Date.now() / 1000, readDismissed()).length > 0) await invoke('open_task_popup');
      } catch (error) {
        if (controller.signal.aborted) return;
        console.warn('Unable to show task pop-ups', error);
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 700);
    };
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, []);
}
