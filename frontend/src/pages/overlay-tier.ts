import { useEffect, useState } from 'react';

export type OverlayTier = 'compact' | 'comfort' | 'wide' | 'immersive';

export const COMPACT_OVERLAY_SIZE = { width: 280, height: 200 } as const;
export const EXPANDED_OVERLAY_SIZE = { width: 980, height: 600 } as const;

const tiers: OverlayTier[] = ['compact', 'comfort', 'wide', 'immersive'];

export function overlayTierForSize(width: number, height: number): OverlayTier {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return 'compact';
  const widthRank = width >= 960 ? 3 : width >= 680 ? 2 : width >= 420 ? 1 : 0;
  const heightRank = height >= 560 ? 3 : height >= 380 ? 2 : height >= 260 ? 1 : 0;
  return tiers[Math.min(widthRank, heightRank)];
}

function currentOverlayTier(): OverlayTier {
  if (typeof window === 'undefined') return 'compact';
  return overlayTierForSize(window.innerWidth, window.innerHeight);
}

export function useOverlayTier(): OverlayTier {
  const [tier, setTier] = useState<OverlayTier>(currentOverlayTier);
  useEffect(() => {
    const update = () => {
      const next = currentOverlayTier();
      setTier((current) => current === next ? current : next);
    };
    update();
    window.addEventListener('resize', update);
    return () => window.removeEventListener('resize', update);
  }, []);
  return tier;
}
