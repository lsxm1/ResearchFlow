import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { UIEvent } from 'react';
import { api, post } from './api';
import { syncedScrollTop } from './sync';
import type { Anchor } from './sync';

type State = 'translated' | 'guarded' | 'pending' | 'echo';

type Segment = {
  id: string; page: number; seq: number; kind: string; level: number | null;
  section: string | null; text: string; latex: string | null;
  bbox: [number, number, number, number] | null; visual: boolean;
  translation: string | null; warning: string | null; state: State;
};

type Payload = {
  document_id: string; language: string; range: {start: number; end: number};
  segments: Segment[]; stats: {blocks: number; translated: number; pending: number; echo: number};
};

type Batch = {
  translated: number; remaining: number;
  items: Record<string, {text: string; warning: string | null}>; warnings: string[];
};

const KIND_LABEL: Record<string, string> = {
  title: '标题', heading: '小节标题', paragraph: '正文', list: '列表', caption: '图表标题',
  formula: '公式', reference: '参考文献', table: '表格', figure: '图',
};

function message(error: unknown) {
  return error instanceof Error ? error.message : '请求未完成。';
}

function warningText(warning: string | null) {
  if (!warning || warning === 'same_as_source') return '';
  if (warning === 'empty') return '模型返回空译文';
  if (warning === 'not_translated') return '译文里没有目标语言，疑似未翻译';
  if (warning.startsWith('numbers:')) return `数字与原文不一致：${warning.slice(8).split(',').join('、')}`;
  return '译文校验未通过，请对照原文';
}

/** 一栏的锚点位置：块顶相对滚动内容原点的偏移，以及块高。 */
function readAnchors(pane: HTMLElement): Anchor[] {
  const origin = pane.getBoundingClientRect().top + pane.clientTop - pane.scrollTop;
  return Array.from(pane.querySelectorAll<HTMLElement>('[data-bid]')).map(element => {
    const rect = element.getBoundingClientRect();
    return {top: rect.top - origin, height: rect.height};
  });
}

export function Bilingual({docId, start, end, language, focusId, onOpenPage}: {
  docId: string; start: number; end: number; language: 'Chinese' | 'English';
  focusId?: string; onOpenPage?: (page: number) => void;
}) {
  const [payload, setPayload] = useState<Payload>();
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState('');
  const [error, setError] = useState('');
  const [sync, setSync] = useState(true);
  const [active, setActive] = useState('');
  const origin = useRef<HTMLDivElement>(null);
  const target = useRef<HTMLDivElement>(null);
  // 我们自己写进去的 scrollTop。跟随栏被程序改动后也会触发 scroll 事件，
  // 靠这个值判定"这次移动是同步造成的"，不用时间窗口去猜——浏览器派发滚动事件的时机不保证。
  const written = useRef({origin: -1, target: -1});
  const frame = useRef(0);
  const queued = useRef<{side: 'origin' | 'target'; top: number}>({side: 'origin', top: -1});
  const cache = useRef<{key: string; origin: Anchor[]; target: Anchor[]}>({key: '', origin: [], target: []});

  useEffect(() => {
    let live = true;
    setError('');
    setProgress('');
    api<Payload>(`/read/${docId}/aligned?${new URLSearchParams({start: String(start), end: String(end), language})}`)
      .then(value => {if (live) setPayload(value);})
      .catch(e => {if (live) {setPayload(undefined); setError(message(e));}});
    return () => {live = false;};
  }, [docId, start, end, language]);

  const segments = payload?.segments ?? [];
  const translatedCount = payload?.stats.translated ?? 0;

  // 译文陆续到达会改变右侧块高，锚点必须重算；窗口尺寸变化同理。
  useEffect(() => {
    cache.current.key = '';
    setActive('');
  }, [segments.length, translatedCount]);

  // 中译文通常比英文短，可滚范围也就更小。不补齐的话，较短的一栏会先滚到底，
  // 长的一栏继续滚时对侧只能钉在底部——双栏在末尾必然脱节。
  // 这里给较短的一栏补等量的底部留白，让两侧可滚范围相等，同步才在全篇成立。
  // 图表裁图是异步加载的，加载完高度会变，所以 onLoad 里也要再平衡一次。
  const balance = useCallback(() => {
    const left = origin.current;
    const right = target.current;
    if (!left || !right) return;
    left.style.paddingBottom = '';
    right.style.paddingBottom = '';
    const base = Number.parseFloat(window.getComputedStyle(left).paddingBottom) || 0;
    const leftMax = left.scrollHeight - left.clientHeight;
    const rightMax = right.scrollHeight - right.clientHeight;
    // 基线留白来自 CSS（.bi-pane 的 8px），必须在基线上加差额，不能直接覆盖成差异值，
    // 否则短的一栏会差出一个基线的高度。
    if (leftMax > rightMax) right.style.paddingBottom = `${base + leftMax - rightMax}px`;
    else if (rightMax > leftMax) left.style.paddingBottom = `${base + rightMax - leftMax}px`;
    cache.current.key = '';
  }, []);

  useLayoutEffect(() => {
    balance();
  }, [payload, balance]);

  useEffect(() => {
    const resize = () => {cache.current.key = '';};
    window.addEventListener('resize', resize);
    return () => window.removeEventListener('resize', resize);
  }, []);

  const measure = useCallback(() => {
    const left = origin.current;
    const right = target.current;
    if (!left || !right) return null;
    const key = `${segments.length}:${translatedCount}:${left.clientWidth}:${right.scrollHeight}`;
    if (cache.current.key !== key) {
      cache.current = {key, origin: readAnchors(left), target: readAnchors(right)};
    }
    return {left, right, origin: cache.current.origin, target: cache.current.target};
  }, [segments.length, translatedCount]);

  const locate = useCallback((id: string) => {
    const measured = measure();
    if (!measured) return;
    const index = segments.findIndex(item => item.id === id);
    if (index < 0) return;
    const place = (pane: HTMLDivElement, anchors: Anchor[]) => {
      const block = anchors[index];
      if (block) pane.scrollTop = Math.max(0, block.top - 8);
    };
    place(measured.left, measured.origin);
    place(measured.right, measured.target);
    written.current = {origin: measured.left.scrollTop, target: measured.right.scrollTop};
    setActive(id);
  }, [measure, segments]);

  useEffect(() => {
    if (focusId) locate(focusId);
  }, [focusId, locate]);

  const apply = useCallback((driver: HTMLDivElement, side: 'origin' | 'target', top: number) => {
    const measured = measure();
    if (!measured) return;
    const left = side === 'origin';
    const follower = left ? measured.right : measured.left;
    const to = syncedScrollTop(
      left ? measured.origin : measured.target,
      left ? measured.target : measured.origin,
      top, driver.clientHeight,
      follower.scrollHeight - follower.clientHeight,
    );
    if (Math.abs(follower.scrollTop - to) < 1) return;
    written.current[left ? 'target' : 'origin'] = to;
    follower.scrollTop = to;
  }, [measure]);

  function follow(event: UIEvent<HTMLDivElement>, side: 'origin' | 'target') {
    if (!sync) return;
    const top = event.currentTarget.scrollTop;
    if (Math.abs(top - written.current[side]) < 2) return;  // 是我们刚写进去的值，不是用户操作
    queued.current = {side, top};
    if (frame.current) return;
    frame.current = requestAnimationFrame(() => {
      frame.current = 0;
      const pending = queued.current;
      const driver = pending.side === 'origin' ? origin.current : target.current;
      if (driver && pending.top >= 0) apply(driver, pending.side, pending.top);
    });
  }

  async function translate() {
    if (!payload) return;
    setBusy(true); setError('');
    let remaining = payload.stats.pending;
    let done = 0;
    const notes: string[] = [];
    try {
      while (remaining > 0) {
        const batch = await post<Batch>(`/read/${docId}/aligned/translate`, {start, end, language, limit: 12});
        if (!batch.translated) {
          setError(batch.warnings[0] ?? '模型没有返回可用译文，请稍后重试。');
          break;
        }
        done += batch.translated;
        remaining = batch.remaining;
        notes.push(...batch.warnings);
        setProgress(`已译 ${done} 段${remaining ? `，剩 ${remaining} 段…` : '，完成'}`);
        setPayload(current => {
          if (!current) return current;
          const merged = current.segments.map(item => {
            const hit = batch.items[item.id];
            if (!hit) return item;
            // 模型原样返回的段（作者名、邮箱）是"本来就不该翻"，落到 echo，
            // 不能标成 guarded —— 否则每篇论文的作者栏都挂一个 ⚠。
            const state: State = !hit.warning ? 'translated' : hit.warning === 'same_as_source' ? 'echo' : 'guarded';
            return {...item, translation: hit.text, state,
              warning: hit.warning === 'same_as_source' ? null : hit.warning};
          });
          return {...current, segments: merged, stats: {
            ...current.stats,
            translated: merged.filter(item => item.state === 'translated' || item.state === 'guarded').length,
            pending: merged.filter(item => item.state === 'pending').length,
          }};
        });
      }
      if (notes.length) setError(notes.slice(0, 3).join(' '));
    } catch (e) {setError(message(e));}
    finally {setBusy(false);}
  }

  const pending = payload?.stats.pending ?? 0;

  function renderSide(side: 'origin' | 'target', item: Segment) {
    if (item.visual && item.bbox) {
      const query = new URLSearchParams({page: String(item.page), bbox: JSON.stringify(item.bbox), dpi: '140'});
      return <img className="bi-visual" loading="lazy" onLoad={balance} alt={`第 ${item.page} 页的${KIND_LABEL[item.kind] ?? item.kind}`}
        src={`/api/documents/${docId}/region?${query}`}/>;
    }
    if (side === 'origin') return <>{item.kind === 'formula' ? (item.latex || item.text) : item.text}</>;
    if (item.state === 'echo') {
      return <span className="bi-echo">{item.kind === 'formula' ? (item.latex || item.text) : item.text}</span>;
    }
    if (item.state === 'pending') return <span className="bi-pending">{item.text}<em>待翻译</em></span>;
    return <>
      {item.translation}
      {item.warning && <span className="bi-warn" title="译文的数字或语种校验未通过，请对照左侧原文">⚠ {warningText(item.warning)}</span>}
    </>;
  }

  if (!payload) {
    return error ? <p className="banner error" role="alert">{error}</p>
      : <p className="compose-note" role="status">正在对齐结构块…</p>;
  }
  if (!payload.stats.blocks) {
    return <p className="compose-note">这一页还没有结构块。扫描件需要先完成 OCR，或稍等解析完成后重试。</p>;
  }

  return <div className="bi-wrap">
    <div className="bi-bar">
      <strong>中英对照</strong>
      <span className="bi-stat">
        {payload.range.start === payload.range.end ? `第 ${payload.range.start} 页` : `第 ${payload.range.start}–${payload.range.end} 页`}
        {' · '}{payload.stats.blocks} 个结构块 · 已译 {payload.stats.translated}{pending ? ` · 待译 ${pending}` : ''}
      </span>
      <label className="bi-switch"><input type="checkbox" checked={sync} onChange={e => setSync(e.target.checked)}/>两侧同步滚动</label>
      <button disabled={busy || !pending} onClick={() => void translate()}>
        {busy ? (progress || '翻译中…') : pending ? `翻译这 ${pending} 段` : '译文已齐'}
      </button>
    </div>
    {error && <p className="banner error" role="alert">{error}</p>}
    <div className="bi-panes">
      <div className="bi-col">
        <div className="bi-col-head">原文<small>按结构块切分</small></div>
        <div className="bi-pane" ref={origin} onScroll={event => follow(event, 'origin')}>
          {segments.map(item => <article key={item.id} data-bid={item.id}
            className={`bi-block kind-${item.kind}${active === item.id ? ' active' : ''}`}
            onClick={() => {locate(item.id); onOpenPage?.(item.page);}}>
            {(item.kind === 'heading' || item.kind === 'title') && <span className="bi-tag">{KIND_LABEL[item.kind]}</span>}
            {item.visual && <span className="bi-tag">{KIND_LABEL[item.kind] ?? '版式块'} · 第 {item.page} 页</span>}
            {renderSide('origin', item)}
          </article>)}
        </div>
      </div>
      <div className="bi-col">
        <div className="bi-col-head">{language === 'Chinese' ? '译文 · 中文' : '译文 · 英文'}<small>同一个 block_id 一一对应</small></div>
        <div className="bi-pane" ref={target} onScroll={event => follow(event, 'target')}>
          {segments.map(item => <article key={item.id} data-bid={item.id}
            className={`bi-block kind-${item.kind}${active === item.id ? ' active' : ''}`}
            onClick={() => {locate(item.id); onOpenPage?.(item.page);}}>
            {renderSide('target', item)}
          </article>)}
        </div>
      </div>
    </div>
    <p className="bi-foot">两侧共用结构层的 block_id，滚动按「锚点块 + 块内进度」换算，不用整页百分比——
      中译文比英文短时也不会错位。点任意一段，两侧同时定位到该段。</p>
  </div>;
}
