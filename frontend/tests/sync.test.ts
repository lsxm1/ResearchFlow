/**
 * 双栏同步滚动算法的测试（node --test --experimental-strip-types）。
 *
 * 要守住的边界：
 * 1. 锚点只能随滚动单调前进，不能来回跳；
 * 2. 锚点块起点必须严格对齐，块内按比例插值；
 * 3. 跟随侧的滚动位置必须落在可滚范围内，不能让浏览器把超界值吞成 0 造成跳回顶部。
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { anchorIndex, mapScroll, syncedScrollTop } from '../src/sync.ts';

const en = [
  { top: 0, height: 120 },
  { top: 120, height: 300 },
  { top: 420, height: 80 },
  { top: 500, height: 240 },
];
const zh = [
  { top: 0, height: 60 },
  { top: 60, height: 90 },
  { top: 150, height: 40 },
  { top: 190, height: 110 },
];

test('焦线落在首块时锚点为 0', () => {
  assert.equal(anchorIndex(en, 0, 400), 0);
});

test('滚过第二块起点后锚点切到第二块', () => {
  assert.equal(anchorIndex(en, 100, 400), 1);
});

test('锚点随滚动单调不减', () => {
  let last = -1;
  for (let top = 0; top <= 800; top += 7) {
    const index = anchorIndex(en, top, 400);
    assert.ok(index >= last, `锚点在 ${top} 处回退了`);
    last = index;
  }
});

test('滚过头时停在最后一块，不越界', () => {
  assert.equal(anchorIndex(en, 5000, 400), en.length - 1);
});

test('空列表返回 -1 而不是崩溃', () => {
  assert.equal(anchorIndex([], 100, 400), -1);
  assert.equal(syncedScrollTop([], zh, 100, 400, 999), 100);
});

test('块起点严格对齐：进度为 0 时两栏块顶齐平', () => {
  assert.equal(mapScroll(120, en[1], zh[1], 9999), 60);
});

test('块内按块高比例缩放：英文段滚一半，中文段也滚一半', () => {
  // en[1] 高 300、zh[1] 高 90：比例 0.3。滚到 120+150=270 时中文落在 60+45=105。
  assert.equal(mapScroll(270, en[1], zh[1], 9999), 105);
});

test('锚点块还没滚到顶部时，块顶的负偏移必须照搬而不是被钳成 0', () => {
  // 驱动侧滚在 100（块顶 120 还在视口下方 20px），跟随侧也必须偏下 20*0.3=6px。
  assert.equal(mapScroll(100, en[1], zh[1], 9999), 54);
  assert.ok(mapScroll(100, en[1], zh[1], 9999) < 60, '块顶被拉到视口顶部就是错位');
});

test('换算结果被可滚范围钳制，不会把浏览器顶回 0', () => {
  assert.equal(mapScroll(9999, en[1], zh[1], 500), 500);
});

test('跟随侧目标被可滚范围钳制', () => {
  // en[1] 起点 120、高 300，滚到 400 时进度 0.933，zh 应落 60+84=144，未被 200 的上限截断。
  assert.equal(mapScroll(400, en[1], zh[1], 200), 144);
  // 同一进度映射到 zh[3]（起点 190、高 110）本应是 190+102=292，超过可滚上限 120 必须压回 120。
  assert.equal(mapScroll(400, en[1], zh[3], 120), 120);
});

test('完整换算：驱动侧滚到第三块，跟随侧按同块高比例跟进', () => {
  const target = syncedScrollTop(en, zh, 430, 400, 9999);
  // 焦线 430+100=530 落在 en[3]（起点 500、高 240），比例 110/240≈0.458，
  // 块顶偏上 70px 换算成追随侧偏上 32px：190-32=158。
  assert.equal(Math.round(target), 158);
});

test('中译更短时不会把跟随侧顶到负数', () => {
  const target = syncedScrollTop(en, zh, 0, 400, 9999);
  assert.ok(target >= 0);
});
