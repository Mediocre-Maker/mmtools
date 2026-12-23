import test from 'node:test';
import assert from 'node:assert/strict';
import { compose, GROUP, isUpright } from '../src/core/index.js';
import { baked } from '../src/core/baked.js';

const SEEDS = 3000;
const CORPUS = [
  'MAKE IT!',
  'WORDART FORGE!',
  '게임과로봇과에이아이',
  'ゲームとロボット!',
  '游戏和机器人!',
  'AI & ROBOT!',
  'II!!11ll',
  'LAB 01',
];

test(`adjacency contrast holds across ${SEEDS} seeds with 0 conflicts`, () => {
  let pairsChecked = 0;
  let conflicts = 0;
  const examples: string[] = [];

  for (let seed = 1; seed <= SEEDS; seed++) {
    for (const text of CORPUS) {
      const { stickers } = compose(text, { seed, glyphs: baked });
      for (let i = 1; i < stickers.length; i++) {
        const a = stickers[i - 1];
        const b = stickers[i];
        if (!a || !b) continue;
        pairsChecked++;
        const sameStyle = a.style === b.style;
        const sameGroup = GROUP[a.style] === GROUP[b.style];
        const sameTone = a.tone === b.tone;
        const sameFace = !isUpright(a.ch) && !isUpright(b.ch) && a.face === b.face;
        if (sameStyle || sameGroup || sameTone || sameFace) {
          conflicts++;
          if (examples.length < 5) {
            examples.push(`seed=${seed} text=${text} i=${i} ${a.style}/${a.tone}/${a.face} vs ${b.style}/${b.tone}/${b.face}`);
          }
        }
      }
    }
  }

  console.log(
    `[adjacency] tested_seeds=${SEEDS} corpus_size=${CORPUS.length} total_pairs=${pairsChecked} conflicts=${conflicts}`,
  );
  assert.equal(conflicts, 0, `Found ${conflicts} adjacency conflicts:\n${examples.join('\n')}`);
});
