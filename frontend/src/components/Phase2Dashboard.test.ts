import { describe, expect, it } from 'vitest';
import { asNumber, featurePatch } from './Phase2Dashboard';
import type { Phase2FeatureVector } from '../types/phase2';

const features: Phase2FeatureVector = {
  avg_cpu: 20,
  min_cpu: 17,
  max_cpu: 24,
  avg_cpu_lag_1: 20,
  avg_cpu_lag_2: 19,
  avg_cpu_lag_3: 18,
  avg_cpu_roll_min_3: 17,
  avg_cpu_roll_max_3: 24,
  avg_cpu_roll_mean_3: 20,
  avg_cpu_roll_std_3: 1,
  avg_cpu_roll_min_6: 16,
  avg_cpu_roll_max_6: 25,
  avg_cpu_roll_mean_6: 19,
  avg_cpu_roll_std_6: 1.5,
  cpu_delta_1: 0.5,
  cpu_spread: 7,
  peak_to_avg_ratio: 1.2,
};

describe('Phase 2 dashboard numeric helpers', () => {
  it('returns finite numeric values and falls back for unavailable values', () => {
    expect(asNumber(12.5)).toBe(12.5);
    expect(asNumber(undefined, 7)).toBe(7);
    expect(asNumber(Number.NaN, 3)).toBe(3);
  });

  it('patches one feature without mutating the original vector', () => {
    const updated = featurePatch(features, 'avg_cpu', 31);
    expect(updated.avg_cpu).toBe(31);
    expect(features.avg_cpu).toBe(20);
  });
});
