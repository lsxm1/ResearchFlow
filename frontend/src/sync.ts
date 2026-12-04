/**
 * 双栏同步滚动的对齐算法。
 *
 * 为什么不用「已滚高度 ÷ 总高度」的百分比同步：
 * 百分比同步隐含假设两侧内容等高、段落数相同。中译文通常比英文原文短 30%–50%，
 * 段落数也不同（英文 1 段可能对应中文 2 句），于是滚到第 3 段时右侧还停在
 * 第 1 段，越往下偏差越大——看着在动，其实早就错了位。
 *
 * 这里的做法：两侧由同一个 block_id 一一对应（结构层保证），
 * 先取"阅读焦线"所在的块作为锚点，锚点块的块顶在两栏里必须落在同一视口位置，
 * 块内部再按两栏块高之比做仿射缩放。块边界上两侧严格对齐，块内部误差不累积到下一块。
 */
export type Anchor = { top: number; height: number };

/** 阅读焦线：视口高度的这个比例处，是用户眼睛停留的位置。 */
export const FOCUS_RATIO = 0.25;

function clamp(value: number, low: number, high: number): number {
  return Math.min(Math.max(value, low), high);
}

/**
 * 焦线落在哪个块里。返回该块的下标。
 * 只往下扫到第一个起点超过焦线的块为止，保证单调：滚动越大，下标不减。
 */
export function anchorIndex(anchors: Anchor[], scrollTop: number, viewport: number): number {
  if (!anchors.length) return -1;
  const focus = scrollTop + Math.max(0, viewport) * FOCUS_RATIO;
  let found = 0;
  for (let index = 0; index < anchors.length; index += 1) {
    if (anchors[index].top > focus) break;
    found = index;
  }
  return found;
}

/**
 * 把驱动侧的滚动位置映射到跟随侧。
 *
 * 映射用的是"锚点块内的仿射变换"：块的起点严格对齐（保留块顶在视口中的偏移，
 * 负偏移也照搬），块内的进度按两栏块高之比缩放。
 *
 * 为什么不能把进度先钳到 [0,1] 再插值：锚点块还没滚到顶部时（块顶在视口下方，
 * 偏移为负），钳到 0 会把跟随栏的块硬拉到视口顶部，两栏立刻错开一大截。
 * 这正是"看起来在联动、其实错了位"的典型成因。
 */
export function mapScroll(
  driverScrollTop: number,
  driver: Anchor | undefined,
  follower: Anchor | undefined,
  followerMax: number,
): number {
  if (!driver || !follower) return driverScrollTop;
  const scale = follower.height / Math.max(1, driver.height);
  const target = follower.top + (driverScrollTop - driver.top) * scale;
  return clamp(target, 0, Math.max(0, followerMax));
}

/** 一次完整的「驱动侧 -> 跟随侧」换算，供滚动事件直接调用。 */
export function syncedScrollTop(
  driverAnchors: Anchor[],
  followerAnchors: Anchor[],
  driverScrollTop: number,
  driverViewport: number,
  followerMax: number,
): number {
  const index = anchorIndex(driverAnchors, driverScrollTop, driverViewport);
  if (index < 0) return driverScrollTop;
  return mapScroll(driverScrollTop, driverAnchors[index], followerAnchors[index], followerMax);
}
