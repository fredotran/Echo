import { invoke } from '@tauri-apps/api/core';
import { LogicalSize } from '@tauri-apps/api/dpi';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { useState, type MouseEvent } from 'react';
import { isTauri } from '../lib/api';
import { COMPACT_OVERLAY_SIZE, EXPANDED_OVERLAY_SIZE } from './overlay-tier';

export function useOverlayWindow() {
  const [windowError, setWindowError] = useState<string | null>(null);

  const run = async (verb: string, action: () => Promise<unknown>) => {
    if (!isTauri()) return;
    setWindowError(null);
    try {
      await action();
    } catch (error) {
      console.error(`Unable to ${verb} overlay`, error);
      setWindowError(`Unable to ${verb} the overlay.`);
    }
  };

  const startDrag = (event: MouseEvent<HTMLElement>) => {
    if (!isTauri() || event.button !== 0 || event.buttons !== 1) return;
    const target = event.target;
    if (!(target instanceof Element) || target.closest('button, summary, a, input, textarea, select, [contenteditable="true"]')) return;
    for (let element: Element | null = target; element && element !== event.currentTarget; element = element.parentElement) {
      if (!(element instanceof HTMLElement)) continue;
      const rect = element.getBoundingClientRect();
      const verticalScrollbar = element.scrollHeight > element.clientHeight
        && event.clientX >= rect.right - Math.max(element.offsetWidth - element.clientWidth, 12);
      const horizontalScrollbar = element.scrollWidth > element.clientWidth
        && event.clientY >= rect.bottom - Math.max(element.offsetHeight - element.clientHeight, 12);
      if (verticalScrollbar || horizontalScrollbar) return;
    }
    event.preventDefault();
    void run('move', () => getCurrentWindow().startDragging());
  };

  const setOverlaySize = (expanded: boolean) => {
    const preset = expanded ? EXPANDED_OVERLAY_SIZE : COMPACT_OVERLAY_SIZE;
    void run('resize', () => getCurrentWindow().setSize(new LogicalSize(preset.width, preset.height)));
  };

  return {
    windowError,
    startDrag,
    setOverlaySize,
    minimize: () => run('minimize', () => getCurrentWindow().minimize()),
    close: () => run('close', () => invoke('close_overlay')),
    toggle: (label: 'debug' | 'tasks') => run('toggle', () => invoke('toggle_overlay', { label })),
  };
}
