/**
 * What the GUI shows of the board's classifier (MAX78002/docs/CLASSIFIER.md): the model, whether
 * it runs (`classify` setting) and the latest CLASS record of Ch0. Kept free of browser imports
 * so node:test can check it.
 */

/** Drone probability from which the GUI highlights a drone. On the held-out data of 2026-12-02 (8-bit
 * networks), the audio model: 99-100 % of the drone recordings, 0.7 % of speech windows; the spectrogram
 * model: 100 % and 0 %. */
export const DRONE_THRESHOLD = 0.9;

/** A result counts as current for three classifier periods plus 2 s (the CLASS records stop when the
 * accelerator hangs or the beam's audio stops). */
export function staleAfterS(periodMs) {
  return 3 * periodMs / 1000 + 2;
}

const MISMATCH = 'Self-test failed at boot: do not trust the results';

/** @returns {{state: 'none'|'error'|'off'|'waiting'|'stale'|'result', text: string, model?: string,
 *   warning?: string, label?: string, confidence?: number, drone?: number|null, isDrone?: boolean,
 *   sector?: number|null, inferenceUs?: number, classes?: Array<[string, number]>}} */
export function classifierView(frame) {
  const model = frame?.model;
  if (!model || !model.name || model.state === 'none') return {state: 'none', text: 'No model in the firmware'};
  // mismatch: the accelerator failed its known-answer test at boot; the board still classifies.
  if (model.state !== 'ready' && model.state !== 'mismatch') {
    return {state: 'error', model: model.name, text: `Model not ready (${model.state})`};
  }
  const warning = model.state === 'mismatch' ? {warning: MISMATCH} : {};
  const period = Number(frame?.settings?.classify || 0);
  if (period <= 0) return {state: 'off', model: model.name, text: 'Classifier off', ...warning};
  const latest = frame?.classes?.['0'];
  if (!latest) return {state: 'waiting', model: model.name, text: 'Waiting for the first result', ...warning};
  const age = frame?.class_age_s;
  if (Number.isFinite(age) && age > staleAfterS(period)) {
    return {state: 'stale', model: model.name, text: 'No recent result', ...warning};
  }
  const drone = Number.isFinite(latest.drone_probability) ? latest.drone_probability : null;
  // A drone model: the decision (as the board's top class) with its confidence, and both shares.
  const classes = drone === null ? [[latest.label, latest.confidence]] : [['Drone', drone], ['No drone', 1 - drone]];
  const [word, share] = drone === null ? classes[0] : classes[drone >= 0.5 ? 0 : 1];
  return {state: 'result', model: model.name, label: latest.label, confidence: latest.confidence, drone,
    isDrone: drone !== null && drone >= DRONE_THRESHOLD, sector: latest.sector, inferenceUs: latest.inference_us,
    classes, text: `${word} ${Math.round(100 * share)}%${warning.warning ? ' (unverified)' : ''}`, ...warning};
}
