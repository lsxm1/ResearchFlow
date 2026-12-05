import { useEffect, useMemo, useState } from 'react';
import { api } from './api';

type Paper = {id: string; title: string; filename: string; page_count: number; status: string;
  version?: number | null; archived?: boolean; arxiv_id?: string | null};

type Segment = {t: 'same' | 'del' | 'ins'; text: string};
type Unit = {page: number; section: string; kind: string; block_id: string; text: string};
type DiffItem = {type: 'changed' | 'added' | 'removed'; score: number;
  old: Unit | null; new: Unit | null; diff?: {old: Segment[]; new: Segment[]}};
type Chunk = {type: DiffItem['type']; section: string; page_old: number | null;
  page_new: number | null; items: DiffItem[]};
type SectionRow = {section: string; changed: number; added: number; removed: number;
  total: number; page_old: number | null; page_new: number | null};
type Version = {id: string; title: string; filename: string; version?: number | null;
  page_count: number; arxiv_id?: string | null; archived?: number; reason?: string};
type Repo = {owner: string; repo: string; url: string; page: number; context: string;
  state: 'official' | 'likely' | 'third_party' | 'unverified' | 'archived'; reachable: boolean;
  claims_paper: boolean; authored: boolean; stars?: number; pushed_at?: string;
  description?: string; archived?: boolean; language?: string; error?: string};
type Repro = {document_id: string; title: string | null; arxiv_id: string | null;
  verdict: 'official' | 'likely' | 'unverified' | 'promised' | 'silent';
  why: string; repos: Repo[]; network: boolean};
type ReproChange = {old: Repro; new: Repro; moved: number; changed: boolean};

// 结论 -> 徽章文案与配色。断网（unverified）必须是灰的，不能和"有代码"混色。
const REPRO: Record<Repro['verdict'],[string,string]> = {
  official: ['官方实现已核验', 'cited'], likely: ['疑似实现·归属未证实', 'unknown'],
  unverified: ['未联网核验', 'absent'], promised: ['仅承诺公开', 'partial'],
  silent: ['正文未提代码', 'absent'],
};

type Diff = {
  old: Version; new: Version;
  stats: {old_units: number; new_units: number; unchanged: number; renumbered: number;
    substantive: number; added: number; removed: number; changed: number;
    same_ratio: number; chunks: number; truncated: number; threshold: number;
    body_overlap?: number | null};
  sections: SectionRow[];
  chunks: Chunk[];
  warnings: string[];
  reading: string;
};

const TYPE_LABEL = {changed: '改写', added: '新增', removed: '删除'} as const;
const THRESHOLDS = [[0.5, '宽松（0.50，多判为改写）'], [0.6, '标准（0.60）'],
  [0.75, '严格（0.75，只认高度相似）']] as const;

function message(error: unknown) {
  return error instanceof Error ? error.message : '请求未完成。';
}

function label(papers: Paper[], id: string) {
  const paper = papers.find(item => item.id === id);
  if (!paper) return id;
  return `v${paper.version ?? '?'} · ${paper.title.slice(0, 34)}`;
}

/** 未指定版本时，自动找「同一篇论文的两个不同版本」，否则退回前两篇。 */
function suggestPair(papers: Paper[]): [string, string] | null {
  const ready = papers.filter(paper => !paper.archived);
  const groups = new Map<string, Paper[]>();
  for (const paper of ready) {
    const key = (paper.arxiv_id || paper.title.toLowerCase().replace(/[^a-z0-9]+/g, ' ')).trim();
    if (!key) continue;
    groups.set(key, [...(groups.get(key) ?? []), paper]);
  }
  const cross = [...groups.values()]
    .filter(group => group.length > 1)
    .sort((a, b) => b.length - a.length)[0];
  if (cross) {
    const sorted = [...cross].sort((a, b) => (a.version ?? 0) - (b.version ?? 0));
    return [sorted[0].id, sorted[sorted.length - 1].id];
  }
  return ready.length > 1 ? [ready[1].id, ready[0].id] : null;
}

export function VersionDiff({papers, open}: {papers: Paper[]; open: (id: string, page: number) => void}) {
  const initial = useMemo(() => suggestPair(papers), [papers]);
  const [oldId, setOldId] = useState(initial?.[0] ?? '');
  const [newId, setNewId] = useState(initial?.[1] ?? '');
  const [threshold, setThreshold] = useState(0.6);
  const [diff, setDiff] = useState<Diff | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [only, setOnly] = useState<SectionRow['section'] | ''>('');
  const [types, setTypes] = useState<Record<DiffItem['type'], boolean>>({changed: true, added: true, removed: true});
  const [pages, setPages] = useState<{old: number | null; new: number | null}>({old: null, new: null});
  const [repro, setRepro] = useState<ReproChange | null>(null);

  useEffect(() => {
    if (initial) { setOldId(initial[0]); setNewId(initial[1]); }
  }, [initial]);

  useEffect(() => {
    if (!oldId || !newId || oldId === newId) { setDiff(null); return; }
    let alive = true;
    setLoading(true); setError(''); setOnly(''); setPages({old: null, new: null});
    api<Diff>(`/documents/${oldId}/diff/${newId}?threshold=${threshold}`)
      .then(payload => { if (alive) setDiff(payload); })
      .catch(failure => { if (alive) { setDiff(null); setError(message(failure)); } })
      .finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
  }, [oldId, newId, threshold]);

  // 代码复现性单独拉：它要访问 GitHub，慢于本地逐句对齐，不能拖住版本差异的渲染。
  useEffect(() => {
    if (!oldId || !newId || oldId === newId) { setRepro(null); return; }
    let alive = true;
    api<ReproChange>(`/documents/${oldId}/reproducibility/${newId}`)
      .then(payload => { if (alive) setRepro(payload); })
      .catch(() => { if (alive) setRepro(null); });
    return () => { alive = false; };
  }, [oldId, newId]);

  const chunks = (diff?.chunks ?? []).filter(chunk =>
    types[chunk.type] && (!only || chunk.section === only));

  return <section className="diff">
    <div className="diff-bar">
      <label>旧版<select aria-label="旧版" value={oldId} onChange={event => setOldId(event.target.value)}>
        {papers.map(paper => <option key={paper.id} value={paper.id}>{label(papers, paper.id)}</option>)}
      </select></label>
      <span className="diff-arrow" aria-hidden="true">→</span>
      <label>新版<select aria-label="新版" value={newId} onChange={event => setNewId(event.target.value)}>
        {papers.map(paper => <option key={paper.id} value={paper.id}>{label(papers, paper.id)}</option>)}
      </select></label>
      <label>改写门槛<select aria-label="改写门槛" value={threshold}
        onChange={event => setThreshold(Number(event.target.value))}>
        {THRESHOLDS.map(([value, text]) => <option key={value} value={value}>{text}</option>)}
      </select></label>
    </div>

    {repro && <section className="repro-card">
      <div className="diff-bar"><strong>代码复现性</strong>
        <span className={`cite-badge ${REPRO[repro.old.verdict][1]}`}>旧版：{REPRO[repro.old.verdict][0]}</span>
        <span className="diff-arrow" aria-hidden="true">→</span>
        <span className={`cite-badge ${REPRO[repro.new.verdict][1]}`}>新版：{REPRO[repro.new.verdict][0]}</span>
        {repro.changed && <span className="result-note">{repro.moved > 0
          ? '两版之间这项有推进' : '两版之间这项出现退步'}</span>}
        {!repro.new.network && <span className="result-note">本次未访问 GitHub，只按正文判断，不代表没有代码。</span>}
      </div>
      {[['旧版', repro.old], ['新版', repro.new]].map(([side, item]) => {
        const report = item as Repro;
        return <div key={side as string}>
          <p className="result-note"><strong>{side as string}</strong>：{report.why}</p>
          {report.repos.map(repo => <div className="repro-repo" key={`${side}-${repo.url}`}>
            <a href={repo.url} target="_blank" rel="noreferrer">{repo.owner}/{repo.repo}</a>
            <span className={`cite-badge ${repo.state === 'official' ? 'cited' : repo.state === 'third_party' ? 'absent' : 'unknown'}`}>
              {repo.state === 'official' ? '官方' : repo.state === 'likely' ? '疑似'
                : repo.state === 'third_party' ? '第三方' : repo.state === 'archived' ? '已归档' : '未核验'}</span>
            {typeof repo.stars === 'number' && <span className="result-note">{repo.stars.toLocaleString()} ★</span>}
            {repo.pushed_at && <span className="result-note">最后提交 {repo.pushed_at.slice(0, 10)}</span>}
            {repo.description && <span className="result-note">{repo.description}</span>}
            {repo.error && <span className="result-note">{repo.error}</span>}
            <button onClick={() => open(report.document_id, repo.page)}>论文第 {repo.page} 页</button>
          </div>)}
        </div>;
      })}
    </section>}

    {!papers.length && <p className="compose-note">文献库里还没有可检索的文献。</p>}
    {papers.length === 1 && <p className="compose-note">库里只有一篇文献。版本对比需要同一篇论文的两个版本（例如 arXiv 的 v1 与 v7），先导入另一版。</p>}
    {oldId && newId && oldId === newId && <p className="banner error" role="alert">两侧选中了同一篇文献，请换一个版本。</p>}
    {loading && <p className="compose-note" role="status">正在逐句对齐两个版本…</p>}
    {error && <p className="banner error" role="alert">{error}</p>}
    {diff?.warnings.map(text => <p className="banner" role="status" key={text}>{text}</p>)}

    {diff && <>
      <div className="diff-stats">
        <div className="diff-stat"><strong>{Math.round(diff.stats.same_ratio * 100)}%</strong><span>句子一致率</span></div>
        <div className="diff-stat"><strong>{diff.stats.changed}</strong><span>改写</span></div>
        <div className="diff-stat"><strong>{diff.stats.added}</strong><span>新增</span></div>
        <div className="diff-stat"><strong>{diff.stats.removed}</strong><span>删除</span></div>
        <div className="diff-stat muted"><strong>{diff.stats.renumbered}</strong><span>仅引用编号变化</span></div>
        <div className="diff-stat muted"><strong>{diff.stats.chunks}</strong><span>变化片段</span></div>
      </div>
      <p className="diff-note">
        {diff.old.title.slice(0, 40)} <b>v{diff.old.version ?? '?'}</b>（{diff.stats.old_units} 句）
        → <b>v{diff.new.version ?? '?'}</b>（{diff.stats.new_units} 句）
        {typeof diff.stats.body_overlap === 'number' && ` · 正文重合度 ${Math.round(diff.stats.body_overlap * 100)}%`}
        {' · '}{diff.reading}
        {' '}编号变化不计入实质修订，是因为 v1→v7 参考文献表增删会让编号整体偏移，
        若不归一，一次重编号会伪装成上百句改写。
      </p>

      <div className="diff-body">
        <aside className="diff-sections">
          <h3>修订集中在哪些小节</h3>
          <p className="diff-hint">点小节只看那一节的改动。</p>
          <button className={only ? 'diff-section' : 'diff-section active'} onClick={() => setOnly('')}>
            <span>全部改动</span><b>{diff.stats.substantive}</b>
          </button>
          {diff.sections.map(row => <button key={row.section || 'none'}
            className={only === row.section ? 'diff-section active' : 'diff-section'}
            onClick={() => setOnly(row.section)}>
            <span>§ {row.section || '（无小节标题）'}</span><b>{row.total}</b>
          </button>)}
        </aside>

        <div className="diff-chunks">
          <div className="diff-filters">
            {(Object.keys(TYPE_LABEL) as DiffItem['type'][]).map(type =>
              <label key={type} className={`diff-chip ${type}`}>
                <input type="checkbox" checked={types[type]}
                  onChange={() => setTypes(current => ({...current, [type]: !current[type]}))}/>
                {TYPE_LABEL[type]} {diff.stats[type]}
              </label>)}
            {diff.stats.truncated > 0 && <span className="diff-hint">另有 {diff.stats.truncated} 个片段未显示（统计数字仍为全量）</span>}
          </div>
          {!chunks.length && <p className="compose-note">这个筛选条件下没有改动。</p>}
          {chunks.map((chunk, index) => <article className={`diff-chunk ${chunk.type}`} key={`${chunk.section}:${index}`}>
            <header>
              <span className={`diff-tag ${chunk.type}`}>{TYPE_LABEL[chunk.type]}</span>
              <span>§ {chunk.section || '（无小节标题）'}</span>
              <span className="diff-pages">
                {chunk.page_old && <button onClick={() => setPages({old: chunk.page_old, new: chunk.page_new})}>v{diff.old.version ?? '?'} 第 {chunk.page_old} 页</button>}
                {chunk.page_new && <button onClick={() => setPages({old: chunk.page_old, new: chunk.page_new})}>v{diff.new.version ?? '?'} 第 {chunk.page_new} 页</button>}
              </span>
            </header>
            {chunk.items.map((item, order) => <div className="diff-item" key={order}>
              {item.type === 'changed' && item.diff
                ? <>
                  <p className="diff-line old"><span className="diff-side">旧</span>{item.diff.old.map((segment, i) =>
                    segment.t === 'del' ? <del key={i}>{segment.text}</del> : <span key={i}>{segment.text}</span>)}</p>
                  <p className="diff-line new"><span className="diff-side">新</span>{item.diff.new.map((segment, i) =>
                    segment.t === 'ins' ? <ins key={i}>{segment.text}</ins> : <span key={i}>{segment.text}</span>)}</p>
                </>
                : <p className={`diff-line ${item.new ? 'new' : 'old'}`}>
                    <span className="diff-side">{item.new ? '新' : '旧'}</span>
                    {(item.new ?? item.old)?.text}
                    <button className="diff-open" onClick={() => open((item.new ? diff.new : diff.old).id,
                      (item.new ?? item.old)!.page)}>原文 ↗</button>
                  </p>}
              {item.type === 'changed' && <small className="diff-score"
                title={`高于门槛 ${diff.stats.threshold} 才会判成"同一句被改写"；低于门槛会拆成"删除 + 新增"。调高门槛可减少误配，调低可多抓改写。`}>
                相似度 {item.score.toFixed(2)} ≥ 门槛 {diff.stats.threshold}
              </small>}
            </div>)}
          </article>)}
        </div>
      </div>

      {pages.old || pages.new
        ? <div className="diff-preview">
            <div className="diff-preview-head"><h3>原版页面</h3>
              <button onClick={() => setPages({old: null, new: null})}>收起</button></div>
            <div className="tool-columns">
              <div>{pages.old && <>
                <h3>v{diff.old.version ?? '?'} · 第 {pages.old} 页</h3>
                <div className="read-scroll"><div className="pdf-page">
                  <img src={`/api/read/${diff.old.id}/pages/${pages.old}/image`} alt={`旧版第 ${pages.old} 页`}/>
                </div></div></>}</div>
              <div>{pages.new && <>
                <h3>v{diff.new.version ?? '?'} · 第 {pages.new} 页</h3>
                <div className="read-scroll"><div className="pdf-page">
                  <img src={`/api/read/${diff.new.id}/pages/${pages.new}/image`} alt={`新版第 ${pages.new} 页`}/>
                </div></div></>}</div>
            </div>
          </div>
        : null}
    </>}
  </section>;
}
