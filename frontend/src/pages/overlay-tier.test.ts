import { describe, expect, it } from 'vitest';
import { COMPACT_OVERLAY_SIZE, EXPANDED_OVERLAY_SIZE, overlayTierForSize } from './overlay-tier';

describe('overlayTierForSize', () => {
  it('keeps the default overlay compact', () => {
    expect(overlayTierForSize(280, 200)).toBe('compact');
    expect(overlayTierForSize(419, 400)).toBe('compact');
    expect(overlayTierForSize(500, 259)).toBe('compact');
  });

  it('uses comfort once both dimensions leave the compact range', () => {
    expect(overlayTierForSize(420, 260)).toBe('comfort');
    expect(overlayTierForSize(679, 379)).toBe('comfort');
    expect(overlayTierForSize(1200, 300)).toBe('comfort');
    expect(overlayTierForSize(500, 700)).toBe('comfort');
  });

  it('uses wide for medium expanded windows', () => {
    expect(overlayTierForSize(680, 380)).toBe('wide');
    expect(overlayTierForSize(959, 559)).toBe('wide');
  });

  it('uses immersive only when both dimensions are large', () => {
    expect(overlayTierForSize(960, 560)).toBe('immersive');
    expect(overlayTierForSize(1920, 1080)).toBe('immersive');
    expect(overlayTierForSize(1920, 300)).toBe('comfort');
  });

  it('falls back to compact for invalid dimensions', () => {
    expect(overlayTierForSize(0, 500)).toBe('compact');
    expect(overlayTierForSize(Number.NaN, 500)).toBe('compact');
  });

  it('maps the two window presets to the compact and immersive tiers', () => {
    expect(overlayTierForSize(COMPACT_OVERLAY_SIZE.width, COMPACT_OVERLAY_SIZE.height)).toBe('compact');
    expect(overlayTierForSize(EXPANDED_OVERLAY_SIZE.width, EXPANDED_OVERLAY_SIZE.height)).toBe('immersive');
  });
});
