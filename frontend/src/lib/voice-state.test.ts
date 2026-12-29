import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('./api', () => ({
  apiFetch: vi.fn(),
  isTauri: () => false,
}));

import { apiFetch } from './api';
import { VoiceStateClient } from './voice-state';

const snapshot = {
  state: 'listening', channel_status: 'connected', input_level: 0.5,
  output_level: 0, session_active: true, assistant_name: 'Hydro',
  last_user_text: '', last_assistant_text: '', exit_requested: false, uptime_s: 1,
};

afterEach(() => {
  vi.clearAllMocks();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('voice status resolution', () => {
  it('uses the authenticated serve endpoint first', async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(new Response(JSON.stringify(snapshot)))
      .mockResolvedValueOnce(new Response(JSON.stringify({ ...snapshot, state: 'speaking' })));
    const fetchSpy = vi.fn();
    vi.stubGlobal('fetch', fetchSpy);
    const client = new VoiceStateClient();
    expect((await client.poll(new AbortController().signal)).state).toBe('listening');
    expect((await client.poll(new AbortController().signal)).state).toBe('speaking');
    expect(apiFetch).toHaveBeenCalledWith('/v1/voice/state', expect.any(Object));
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('falls back to the separate standalone endpoint without auth', async () => {
    vi.mocked(apiFetch).mockResolvedValue(new Response(JSON.stringify({ state: 'off' })));
    const fetchSpy = vi.fn().mockResolvedValue(new Response(JSON.stringify(snapshot)));
    vi.stubGlobal('fetch', fetchSpy);
    const client = new VoiceStateClient();
    expect((await client.poll(new AbortController().signal)).state).toBe('listening');
    expect(fetchSpy).toHaveBeenCalledWith(
      'http://127.0.0.1:8010/voice/state',
      expect.not.objectContaining({ headers: expect.anything() }),
    );
  });

  it('uses the exact Hydro port without consulting the desktop backend', async () => {
    const fetchSpy = vi.fn().mockResolvedValue(new Response(JSON.stringify(snapshot)));
    vi.stubGlobal('fetch', fetchSpy);
    const client = new VoiceStateClient(8017);
    expect((await client.poll(new AbortController().signal)).state).toBe('listening');
    expect(fetchSpy).toHaveBeenCalledWith(
      'http://127.0.0.1:8017/voice/state',
      expect.any(Object),
    );
    expect(apiFetch).not.toHaveBeenCalled();
  });

  it('does not connect to a different backend if the Hydro endpoint fails', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('offline')));
    const client = new VoiceStateClient(8017);
    await expect(client.poll(new AbortController().signal)).rejects.toThrow('offline');
    expect(apiFetch).not.toHaveBeenCalled();
    expect(() => new VoiceStateClient(0)).toThrow(RangeError);
  });
});
