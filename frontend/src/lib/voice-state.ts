import { apiFetch } from './api';

export type VoiceState = 'idle' | 'listening' | 'processing' | 'speaking' | 'muted' | 'error';

export interface VoiceSnapshot {
  state: VoiceState;
  channel_status: string;
  input_level: number;
  output_level: number;
  /** Low/mid/high spectral energy ratios (0..1), describing the voice tone. */
  input_bands?: number[];
  output_bands?: number[];
  /** Spectral centroid normalized 0..1 — brighter voices score higher. */
  input_tone?: number;
  output_tone?: number;
  session_active: boolean;
  assistant_name: string;
  last_user_text: string;
  last_assistant_text: string;
  exit_requested: boolean;
  uptime_s: number;
}

export interface TranscriptEntry {
  id: number;
  role: 'user' | 'assistant' | 'ignored';
  text: string;
  time: number;
}

export interface VoiceDebugSnapshot extends VoiceSnapshot {
  transcript: TranscriptEntry[];
}

export type TaskStatus = 'waiting' | 'queued' | 'running' | 'done' | 'failed' | 'declined'
  | 'prepared' | 'cancel_requested' | 'cancelled' | 'interrupted';

export interface TaskAction {
  label: string;
  detail: string;
  status: TaskStatus;
}

export interface TaskStep extends TaskAction {
  result: string;
  steps: TaskAction[];
}

export interface VoiceTask {
  id: number | string;
  coder_task_id?: string;
  coder_has_devin?: boolean;
  coder_recoverable?: boolean;
  request: string;
  category: 'coding' | 'web' | 'research' | 'agent' | 'other';
  status: TaskStatus;
  started_at: number;
  /** When `status` last changed. */
  updated_at: number;
  steps: TaskStep[];
}

export interface VoiceTasksSnapshot extends VoiceSnapshot {
  tasks: VoiceTask[];
}

export type VoiceStatus = VoiceSnapshot | { state: 'off' };
type Endpoint = { kind: 'serve' } | { kind: 'standalone'; url: string };

function parseStatus(value: unknown): VoiceStatus {
  if (!value || typeof value !== 'object' || !('state' in value)) {
    throw new Error('Invalid voice status');
  }
  const record = value as Record<string, unknown>;
  if (record.state === 'off') return { state: 'off' };
  if (
    typeof record.state !== 'string'
    || !['idle', 'listening', 'processing', 'speaking', 'muted', 'error'].includes(record.state)
    || typeof record.input_level !== 'number'
    || !Number.isFinite(record.input_level)
    || typeof record.output_level !== 'number'
    || !Number.isFinite(record.output_level)
    || typeof record.assistant_name !== 'string'
    || typeof record.last_user_text !== 'string'
    || typeof record.last_assistant_text !== 'string'
    || typeof record.session_active !== 'boolean'
    || typeof record.channel_status !== 'string'
    || typeof record.exit_requested !== 'boolean'
    || typeof record.uptime_s !== 'number'
  ) throw new Error('Invalid voice snapshot');
  return value as VoiceSnapshot;
}

function isTranscriptEntry(value: unknown): value is TranscriptEntry {
  if (!value || typeof value !== 'object') return false;
  const entry = value as Record<string, unknown>;
  return typeof entry.id === 'number'
    && typeof entry.role === 'string'
    && ['user', 'assistant', 'ignored'].includes(entry.role)
    && typeof entry.text === 'string'
    && typeof entry.time === 'number';
}

export async function readVoiceDebug(port: number, signal: AbortSignal): Promise<VoiceDebugSnapshot> {
  const value = await readJson({ kind: 'standalone', url: `http://127.0.0.1:${port}/voice/debug` }, signal);
  const status = parseStatus(value);
  const transcript = (value as { transcript?: unknown }).transcript;
  if (status.state === 'off' || !Array.isArray(transcript) || !transcript.every(isTranscriptEntry)) {
    throw new Error('Invalid voice debug snapshot');
  }
  return { ...status, transcript };
}

function isTaskStatus(value: unknown): value is TaskStatus {
  return typeof value === 'string'
    && ['waiting', 'queued', 'running', 'done', 'failed', 'declined',
      'prepared', 'cancel_requested', 'cancelled', 'interrupted'].includes(value);
}

function isTaskAction(value: unknown): value is TaskAction {
  if (!value || typeof value !== 'object') return false;
  const action = value as Record<string, unknown>;
  return typeof action.label === 'string'
    && typeof action.detail === 'string'
    && isTaskStatus(action.status);
}

function isTaskStep(value: unknown): value is TaskStep {
  if (!isTaskAction(value)) return false;
  const { result, steps } = value as Partial<TaskStep>;
  return typeof result === 'string' && Array.isArray(steps) && steps.every(isTaskAction);
}

function isVoiceTask(value: unknown): value is VoiceTask {
  if (!value || typeof value !== 'object') return false;
  const task = value as Record<string, unknown>;
  return (typeof task.id === 'number' || typeof task.id === 'string')
    && (task.coder_task_id === undefined || typeof task.coder_task_id === 'string')
    && (task.coder_has_devin === undefined || typeof task.coder_has_devin === 'boolean')
    && (task.coder_recoverable === undefined || typeof task.coder_recoverable === 'boolean')
    && typeof task.request === 'string'
    && typeof task.category === 'string'
    && ['coding', 'web', 'research', 'agent', 'other'].includes(task.category)
    && isTaskStatus(task.status)
    && typeof task.started_at === 'number'
    && typeof task.updated_at === 'number'
    && Array.isArray(task.steps)
    && task.steps.every(isTaskStep);
}

export async function readVoiceTasks(port: number, signal: AbortSignal): Promise<VoiceTasksSnapshot> {
  const value = await readJson({ kind: 'standalone', url: `http://127.0.0.1:${port}/voice/tasks` }, signal);
  const status = parseStatus(value);
  const tasks = (value as { tasks?: unknown }).tasks;
  if (status.state === 'off' || !Array.isArray(tasks) || !tasks.every(isVoiceTask)) {
    throw new Error('Invalid voice tasks snapshot');
  }
  return { ...status, tasks };
}

async function read(endpoint: Endpoint, signal: AbortSignal): Promise<VoiceStatus> {
  return parseStatus(await readJson(endpoint, signal));
}

async function readJson(endpoint: Endpoint, signal: AbortSignal): Promise<unknown> {
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (signal.aborted) abort();
  else signal.addEventListener('abort', abort, { once: true });
  const timeout = setTimeout(abort, 1500);
  try {
    const response = endpoint.kind === 'serve'
      ? await apiFetch('/v1/voice/state', { signal: controller.signal, cache: 'no-store' })
      : await fetch(endpoint.url, { signal: controller.signal, cache: 'no-store' });
    if (!response.ok) throw new Error(`Voice endpoint returned ${response.status}`);
    return await response.json();
  } finally {
    clearTimeout(timeout);
    signal.removeEventListener('abort', abort);
  }
}

function standaloneUrl(port: number): string {
  return `http://127.0.0.1:${port}/voice/state`;
}

export class VoiceStateClient {
  private endpoint: Endpoint | null = null;

  constructor(private readonly hydroPort?: number) {
    if (hydroPort !== undefined && (!Number.isInteger(hydroPort) || hydroPort < 1 || hydroPort > 65535)) {
      throw new RangeError('Invalid Hydro status port');
    }
  }

  async poll(signal: AbortSignal): Promise<VoiceStatus> {
    if (this.hydroPort !== undefined) {
      return read({ kind: 'standalone', url: standaloneUrl(this.hydroPort) }, signal);
    }
    if (this.endpoint) {
      try {
        const status = await read(this.endpoint, signal);
        if (status.state !== 'off') return status;
      } catch (error) {
        if (signal.aborted) throw error;
      }
      this.endpoint = null;
    }

    let serveError: unknown;
    try {
      const endpoint: Endpoint = { kind: 'serve' };
      const status = await read(endpoint, signal);
      if (status.state !== 'off') {
        this.endpoint = endpoint;
        return status;
      }
    } catch (error) {
      if (signal.aborted) throw error;
      serveError = error;
    }

    try {
      const endpoint: Endpoint = { kind: 'standalone', url: standaloneUrl(8010) };
      const status = await read(endpoint, signal);
      if (status.state !== 'off') {
        this.endpoint = endpoint;
        return status;
      }
    } catch (error) {
      if (signal.aborted) throw error;
    }
    if (serveError) throw serveError;
    return { state: 'off' };
  }
}
