import { test } from 'node:test';
import assert from 'node:assert/strict';

import { DRONE_THRESHOLD, classifierView, staleAfterS } from '../js/hardware/classifier.js';

const model = {name: 'drone-2026-12-02', state: 'ready', samples: 16384, labels: ['drone', 'not_drone']};
const result = (drone, label = drone >= 0.5 ? 'drone' : 'not_drone') => ({
  model, settings: {classify: 500},
  classes: {0: {channel: 0, label, confidence: Math.max(drone, 1 - drone), sector: 24, inference_us: 2100,
    drone_probability: drone}},
});

test('no model, a model that failed, the classifier off, and before the first result', () => {
  assert.equal(classifierView({model: {name: null, state: 'none'}}).state, 'none');
  assert.equal(classifierView({}).state, 'none');
  assert.deepEqual(classifierView({model: {...model, state: 'timer_tmr0'}}),
    {state: 'error', model: model.name, text: 'Model not ready (timer_tmr0)'});
  assert.equal(classifierView({model, settings: {classify: 0}}).text, 'Classifier off');
  assert.equal(classifierView({model, settings: {classify: 500}, classes: {}}).state, 'waiting');
});

test('drone or no drone with its confidence, both shares, and a drone marked from the threshold on', () => {
  const drone = classifierView(result(0.97));
  assert.equal(drone.isDrone, true);
  assert.equal(drone.text, 'Drone 97%');
  assert.equal(drone.sector, 24);
  assert.deepEqual(drone.classes.map(([name]) => name), ['Drone', 'No drone']);
  assert.ok(Math.abs(drone.classes[1][1] - 0.03) < 1e-12);
  const unsure = classifierView(result(DRONE_THRESHOLD - 0.05));
  assert.equal(unsure.isDrone, false);
  assert.equal(unsure.text, 'Drone 85%');
  const none = classifierView(result(0.08));
  assert.equal(none.isDrone, false);
  assert.equal(none.text, 'No drone 92%');
});

test('a model that failed its self-test still classifies, marked unverified', () => {
  const frame = {...result(0.97), model: {...model, state: 'mismatch'}};
  const view = classifierView(frame);
  assert.equal(view.state, 'result');
  assert.equal(view.text, 'Drone 97% (unverified)');
  assert.match(view.warning, /Self-test failed/);
  assert.equal(classifierView({...frame, settings: {classify: 0}}).warning, view.warning);
  assert.equal(classifierView({model: {...model, state: 'timeout'}}).state, 'error');
  assert.equal(classifierView(result(0.97)).warning, undefined);
});

test('a result that stopped coming is dropped', () => {
  assert.equal(staleAfterS(500), 3.5);
  assert.equal(classifierView({...result(0.97), class_age_s: 3.4}).state, 'result');
  const stale = classifierView({...result(0.97), class_age_s: 3.6});
  assert.deepEqual([stale.state, stale.text, stale.isDrone], ['stale', 'No recent result', undefined]);
});

test('a model without a drone output shows its own label', () => {
  const frame = {model: {...model, name: 'sdk-kws20-test', labels: ['up', 'down']}, settings: {classify: 500},
    classes: {0: {channel: 0, label: 'yes', confidence: 0.81, sector: -1, inference_us: 2300, drone_probability: null}}};
  const view = classifierView(frame);
  assert.equal(view.text, 'yes 81%');
  assert.equal(view.isDrone, false);
  assert.deepEqual(view.classes, [['yes', 0.81]]);
});
