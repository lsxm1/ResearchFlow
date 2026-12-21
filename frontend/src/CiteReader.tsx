import { useEffect, useState, type ReactNode } from 'react';
import { api } from './api';

/** 参考文献条目 —— 从 PDF 的一个"参考文献大块"里按 [n] 切出来的。 */
type Entry = {number: number; page: number; block_id: string; seq: number; text: string;
  cited: number; first_citation: {block_id: string; page: number} | null};
/** 正文块。kind 决定渲染成标题、段落还是公式。 */
type Block = {id: string; page: number; seq: number; kind: string; text: string;
  section?: string | null; level?: number | null;
  bbox?: number[] | null;
  /** figure 块：同页配上的图注（由后端 intext.pair_figures_captions 给），没有配对则缺省。 */
  caption?: {id: string; text: string};
  /** caption 块：它配到的那张图的块 id。 */
  figure_id?: string};
type Index = {entries: Entry[]; stats: {entries: number; markers: number; citations: number;
  unresolved: number[]; orphan: number[]}; note: string};

const CITE = /\[(\d{1,3})(?:\s*[,，]\s*\d{1,3})?(?:\s*[–—−-]\s*\d{1,3})?\]/g;

/** 把正文里的 [12] 变成可点按钮。
 *
 * 只对**索引里有条目**的编号生效。跳不过去的地方保持原样，不给一个会点错的按钮 ——
 * "一键无损"里的"无损"就是这个意思：宁可少一个可点的，也不带人去错地方。
 */
function withCites(text: string, known: Set<number>, onCite: (n: number) => void) {
  const parts: ReactNode[] = [];
  let cursor = 0;
  for (const match of text.matchAll(CITE)) {
    const start = match.index ?? 0;
    const numbers = (match[0].match(/\d+/g) ?? []).map(Number);
    const first = numbers[0];
    const anyKnown = numbers.some(n => known.has(n));
    if (start > cursor) parts.push(text.slice(cursor, start));
    if (anyKnown) {
      parts.push(<button key={`${start}`} className="cite-jump" title={`跳到参考文献 [${first}]`}
        onClick={() => onCite(first)}>{match[0]}</button>);
    } else {
      parts.push(match[0]);
    }
    cursor = start + match[0].length;
  }
  if (cursor < text.length) parts.push(text.slice(cursor));
  return parts.length ? parts : text;
}

export function CiteReader({doc, page, jump}: {doc: string; page: number; jump: (p: number) => void}) {
  const [index, setIndex] = useState<Index | null>(null);
  // 块和它属于哪一页一起存：只存 blocks 的话，跨页跳转时旧页的块还在渲染，
  // 锚点找不到就被当成"不存在"清掉，人已经换了页却停在页首（实测踩到）。
  const [view, setView] = useState<{page: number; blocks: Block[]} | null>(null);
  const [pending, setPending] = useState<{id: string; page: number} | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    let alive = true;
    setIndex(null);
    api<Index>(`/read/${doc}/citations`)
      .then(payload => { if (alive) setIndex(payload); })
      .catch(() => { if (alive) setIndex(null); });
    return () => { alive = false; };
  }, [doc]);

  useEffect(() => {
    let alive = true;
    setView(null);
    api<{blocks: Block[]}>(`/read/${doc}/blocks?page=${page}`)
      .then(payload => { if (alive) setView({page, blocks: payload.blocks}); })
      .catch(failure => { if (alive) { setView({page, blocks: []}); setError(String(failure)); } });
    return () => { alive = false; };
  }, [doc, page]);

  // 跳过去之后要真的停在目标上：等**目标那一页**的块渲染完再滚。若这一页已渲染
  // 却仍找不到锚点，说明目标确实不在（索引与正文不一致），此时才清掉，避免死等。
  useEffect(() => {
    if (!pending || !view || view.page !== pending.page) return;
    const node = document.getElementById(pending.id);
    if (!node) { setPending(null); return; }
    node.scrollIntoView({block: 'center'});
    node.classList.add('flash');
    // 2.6 秒：太短的话人还没看清就没了，截图也常常抓空。
    const timer = window.setTimeout(() => node.classList.remove('flash'), 2600);
    setPending(null);
    return () => window.clearTimeout(timer);
  }, [pending, view]);

  const known = new Set((index?.entries ?? []).map(entry => entry.number));
  const entryOf = (number: number) => index?.entries.find(entry => entry.number === number);

  // 同页内图注 ↔ 图块互跳：目标就在当前页，不需要走 pending 的跨页等待，直接滚并闪一下。
  const flashBlock = (id: string) => {
    const node = document.getElementById(id);
    if (!node) return;
    node.scrollIntoView({block: 'center'});
    node.classList.add('flash');
    window.setTimeout(() => node.classList.remove('flash'), 2600);
  };

  const goCite = (number: number) => {
    const entry = entryOf(number);
    if (!entry) return;
    setPending({id: `ref-${number}`, page: entry.page});
    if (entry.page !== page) jump(entry.page);
  };
  const goBack = (entry: Entry) => {
    if (!entry.first_citation) return;
    const {page: target, block_id} = entry.first_citation;
    setPending({id: `blk-${block_id}`, page: target});
    if (target !== page) jump(target);
  };

  const blocks = view?.blocks;
  if (!index && !blocks) return <p className="reader-note">{error || '正在建立引用索引…'}</p>;

  const reference = (blocks ?? []).filter(block => block.kind === 'reference');
  const body = (blocks ?? []).filter(block => block.kind !== 'reference');
  const onPage = (index?.entries ?? []).filter(entry => entry.page === page);

  return <div className="cite-reader">
    <p className="result-note">{index?.note ?? '引用索引不可用，本页只按纯文本显示。'}
      {index?.stats.entries ? ` 当前共 ${index.stats.entries} 条参考文献、${index.stats.citations} 处内文引用。` : ''}
    </p>

    {body.map(block => {
      const className = `struct-block kind-${block.kind}`;
      if (block.kind === 'heading') {
        const Tag = (block.level && block.level <= 2 ? 'h4' : 'h5') as 'h4';
        return <Tag key={block.id} id={`blk-${block.id}`} className={className}>{block.text}</Tag>;
      }
      if (block.kind === 'figure') {
        // 图块本身没有文字（只有版面框）。图注配上了就把图注挂在图下面并可互跳；
        // 没配上就明说没配上，不拿相邻文字冒充图注——图注可能是图题错、也可能在邻页。
        const caption = block.caption;
        return <figure key={block.id} id={`blk-${block.id}`} className={className}>
          <div className="figure-frame" aria-hidden="true">图 · 原文图像区域</div>
          {caption
            ? <figcaption><button className="cite-jump figure-caption-link"
                onClick={() => flashBlock(`blk-${caption.id}`)}>图注：{caption.text}</button></figcaption>
            : <figcaption className="reader-note">这一页没有配到图注（可能在相邻页，或原文没有 Figure 编号）。</figcaption>}
        </figure>;
      }
      if (block.kind === 'caption' && block.figure_id) {
        return <p key={block.id} id={`blk-${block.id}`} className={`${className} caption-linked`}>
          {block.text}{' '}
          <button className="cite-jump" title="跳到对应的图"
            onClick={() => flashBlock(`blk-${block.figure_id}`)}>看图 ↑</button></p>;
      }
      if (block.kind === 'formula' || block.kind === 'table') {
        return <pre key={block.id} id={`blk-${block.id}`} className={className}>{block.text}</pre>;
      }
      return <p key={block.id} id={`blk-${block.id}`} className={className}>
        {withCites(block.text, known, goCite)}</p>;
    })}

    {!!onPage.length && <section className="ref-list">
      <h4>本页参考文献</h4>
      {onPage.map(entry => <article key={entry.number} id={`ref-${entry.number}`} className="ref-entry">
        <div className="ref-head">
          <strong>[{entry.number}]</strong>
          {entry.cited
            ? <span className="cite-badge cited">被正文引用 {entry.cited} 次</span>
            : <span className="cite-badge unknown">正文未引用</span>}
          {entry.first_citation && <button className="cite-jump" onClick={() => goBack(entry)}>
            回到正文第 {entry.first_citation.page} 页 ↗</button>}
        </div>
        <p>{entry.text}</p>
      </article>)}
    </section>}
    {!!reference.length && !onPage.length && <p className="reader-note">
      本页有参考文献块，但没有解析出编号条目，已按原文显示。</p>}
  </div>;
}
