import { afterEach, describe, expect, it, vi } from 'vitest';
import { phase2Api } from './api';
import type { Phase2Status } from '../types/phase2';

const unavailableStatus: Phase2Status = {
  status: 'unavailable',
  models_ready: false,
  forecasting_ready: false,
  anomaly_reference_available: false,
  anomaly_detector_fitted: false,
  supported_horizons: [1, 3, 6],
  supported_optimizers: [],
  available_horizons: [],
  unavailable_horizons: [1, 3, 6],
  expected_feature_count: 17,
  expected_feature_cols: [],
  models_dir: 'models',
  anomaly_reference_path: 'reference',
  errors: {},
  anomaly_error: null,
  bundles: {},
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('Phase 2 backend status API', () => {
  it('parses the documented unavailable status response returned with HTTP 503', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(unavailableStatus), {
          status: 503,
          headers: { 'Content-Type': 'application/json' },
        }),
      ),
    );

    await expect(phase2Api.getStatus()).resolves.toEqual(unavailableStatus);
  });

  it('continues to reject unexpected backend status errors', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: 'Internal failure' }), {
          status: 500,
          headers: { 'Content-Type': 'application/json' },
        }),
      ),
    );

    await expect(phase2Api.getStatus()).rejects.toThrow('Internal failure');
  });
});
