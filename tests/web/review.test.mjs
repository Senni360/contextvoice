import test from 'node:test';
import assert from 'node:assert/strict';
import { KEEP_HEARD, reviewOptions, reviewProgress, chooseWording, reviewShortcut, processingPolicy } from '../../web/review.mjs';
import { outputText } from '../../web/protocol.mjs';

const result = () => ({
  plain: 'Ask Claude about useState.', annotated: 'original evidence', resolved: 'server resolved',
  rich: { spans: [
    { heard: 'Ask', candidates: [] },
    { heard: 'cloud', candidates: [{ text: 'Claude', score: .8 }, { text: 'cloud' }, { text: 'Claud' }, { text: 'Claude' }] },
    { heard: 'about', candidates: [] },
    { heard: 'use state.', candidates: [{ text: 'useState.' }] },
  ] },
});

test('pending suggestions keep heard wording, including a single differing candidate', () => {
  const data = result();
  assert.equal(outputText(data, 'plain'), 'Ask cloud about use state.');
  assert.deepEqual(reviewProgress(data, new Map()), { total: 2, reviewed: 0, pending: [1, 3] });
  assert.deepEqual(reviewOptions(data.rich.spans[1]).map(option => option.index), [0, 2]);
});

test('accept candidate zero explicitly, keep heard even when absent from candidates, revise choices', () => {
  const data = result(); const decisions = new Map();
  assert.equal(chooseWording(data, decisions, 1, 0), true);
  assert.equal(outputText(data, 'plain', decisions), 'Ask Claude about use state.');
  assert.equal(chooseWording(data, decisions, 3, KEEP_HEARD), true);
  assert.equal(reviewProgress(data, decisions).pending.length, 0);
  assert.equal(chooseWording(data, decisions, 1, KEEP_HEARD), true);
  assert.equal(outputText(data, 'plain', decisions), 'Ask cloud about use state.');
  assert.equal(outputText(data, 'annotated', decisions), data.annotated);
  assert.equal(outputText(data, 'resolved', decisions), data.resolved);
});

test('invalid choices cannot remove pending state or alter a safe copy draft', () => {
  const data = result(); const decisions = new Map();
  for (const [index, choice] of [[1, 128], [1, 1], [1, 3], [0, 0], [3, '0'], [99, -1]]) {
    assert.equal(chooseWording(data, decisions, index, choice), false);
  }
  assert.equal(decisions.size, 0);
  assert.equal(outputText(data, 'plain', decisions), 'Ask cloud about use state.');
});

test('keep remaining retains prior accept and clearing decisions resets the review', () => {
  const data = result(); const decisions = new Map([[1, 2]]);
  for (const index of reviewProgress(data, decisions).pending) chooseWording(data, decisions, index, KEEP_HEARD);
  assert.equal(outputText(data, 'plain', decisions), 'Ask Claud about use state.');
  decisions.clear();
  assert.deepEqual(reviewProgress(data, decisions).pending, [1, 3]);
  assert.equal(outputText(null, 'plain', decisions), '');
});

test('no alternative keeps exact server whitespace; empty result stays empty', () => {
  const data = { plain: 'exact  spacing\nkept', rich: { spans: [{ heard: 'exact', candidates: [{ text: 'exact' }] }] } };
  assert.equal(outputText(data, 'plain'), data.plain);
  assert.equal(outputText({ plain: '', rich: { spans: [] } }, 'plain'), '');
});

test('native contiguous spans preserve punctuation and whitespace through accept and keep', () => {
  const data = {
    plain: '  use state(),\n  cloud?  ',
    rich: { base: { text: '  use state(),\n  cloud?  ' }, spans: [
      { heard: '  ', candidates: [] },
      { heard: 'use state', candidates: [{ text: 'use state' }, { text: 'useState' }] },
      { heard: '(),\n  ', candidates: [] },
      { heard: 'cloud', candidates: [{ text: 'cloud' }, { text: 'Claude' }] },
      { heard: '?  ', candidates: [] },
    ] },
  };
  const decisions = new Map();
  assert.equal(outputText(data, 'plain', decisions), data.rich.base.text);
  chooseWording(data, decisions, 1, 1);
  chooseWording(data, decisions, 3, KEEP_HEARD);
  assert.equal(outputText(data, 'plain', decisions), '  useState(),\n  cloud?  ');
});

test('word spans preserve original gaps and unsupported anchors keep the ASR text', () => {
  const data = result();
  data.rich.base = { text: 'Ask  cloud\nabout use state.' };
  assert.equal(outputText(data, 'plain'), data.rich.base.text);
  const decisions = new Map([[1, 0]]);
  assert.equal(outputText(data, 'plain', decisions), 'Ask  Claude\nabout use state.');
  data.rich.spans[1].heard = 'missing anchor';
  assert.equal(outputText(data, 'plain', decisions), data.rich.base.text);
});

test('one-key choices ignore repeats, composition, modifiers and typing fields', () => {
  const span = result().rich.spans[1];
  assert.equal(reviewShortcut({ key: 'a' }, span), 0);
  assert.equal(reviewShortcut({ key: 'k' }, span), KEEP_HEARD);
  assert.equal(reviewShortcut({ key: '2' }, span), 2);
  assert.equal(reviewShortcut({ key: '9' }, span), null);
  for (const flag of ['ctrlKey', 'metaKey', 'altKey', 'shiftKey', 'repeat', 'isComposing']) {
    assert.equal(reviewShortcut({ key: 'a', [flag]: true }, span), null);
  }
  assert.equal(reviewShortcut({ key: 'a', target: { closest: () => ({}) } }, span), null);
});

test('processing policy never equates cloud permission with reported usage', () => {
  assert.equal(processingPolicy({ local_only: true }), 'Local-only server policy');
  assert.equal(processingPolicy({ local_only: false }), 'Cloud permitted · usage not reported');
  assert.equal(processingPolicy({}), 'Processing policy not reported');
});
