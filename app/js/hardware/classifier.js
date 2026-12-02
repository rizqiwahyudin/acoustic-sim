/**
 * What the GUI shows of the board's classifier (MAX78002/docs/CLASSIFIER.md): the model, whether
 * it runs (`classify` setting) and the latest CLASS record of Ch0. Kept free of browser imports
 * so node:test can check it.
 */

/** Drone probability from which the GUI shows a drone. On the held-out data of 2026-12-02 (8-bit network):
 * 99-100 % of the drone recordings, 0.7 % of speech windows, 0 % of crowd and room. */
export const DRONE_THRESHOLD = 0.9;

/** @returns {{state: 'none'|'error'|'off'|'waiting'|'result', text: string, model?: string,
 *   label?: string, confidence?: number, drone?: number|null, isDrone?: boolean, sector?: number|null,
 *   inferenceUs?: number}} */
export function classifierView(frame) {
  const model = frame?.model;
  if (!model || !model.name || model.state === 'none') return {state: 'none', text: 'No model in the firmware'};
  if (model.state !== 'ready') return {state: 'error', model: model.name, text: `Model not ready (${model.state})`};
  if (Number(frame?.settings?.classify || 0) <= 0) return {state: 'off', model: model.name, text: 'Classifier off'};
  const latest = frame?.classes?.['0'];
  if (!latest) return {state: 'waiting', model: model.name, text: 'Waiting for the first result'};
  const drone = Number.isFinite(latest.drone_probability) ? latest.drone_probability : null;
  const isDrone = drone !== null && drone >= DRONE_THRESHOLD;
  const text = drone === null ? `${latest.label} ${Math.round(100 * latest.confidence)}%` : `Drone ${Math.round(100 * drone)}%`;
  return {state: 'result', model: model.name, label: latest.label, confidence: latest.confidence, drone, isDrone,
    sector: latest.sector, inferenceUs: latest.inference_us, text};
}
