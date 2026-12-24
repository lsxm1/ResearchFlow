import { useEffect, useRef, useState } from 'react';
import { api, post } from './api';
import { Bilingual } from './Bilingual';

type OpenPaper = (id: string, page: number) => void;
type Paper = {id: string; title: string; filename: string; page_count: number; status: string; archived: boolean};
type Ref = {label: string; page: number; text: string; citation_page: number | null};
type Index = {title: string; metadata: {author: string}; abstract: string; outline: {title: string; page: number; level: number}[]; references: Ref[]};
type Page = {text: string; source: string; translation: string | null; citations: string[]; highlight?: [number, number, number, number] | null};
type Structure = {tables: {rows: (string | null)[][]}[]; figures: {bbox: number[]}[]; formula_candidates: {text: string}[]};
type TaskStatus = {status: string; events: {message: string}[]; result?: {warnings: string[]}};

function message(error: unknown) {
  return error instanceof Error ? error.message : '请求未完成。';
}

function saveText(filename: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], {type:'text/plain;charset=utf-8'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function ErrorNote({error}: {error: string}) {
  return error ? <p className="banner error" role="alert">{error}</p> : null;
}

export function Reading({papers, paperId, page, open, evidenceId, returnToTask, returnLabel}: {
  papers: Paper[]; paperId: string; page: number; open: OpenPaper; evidenceId?: string;
  returnToTask?: () => void; returnLabel: string;
}) {
  const paper = papers.find(item => item.id === paperId) ?? papers[0];
  const [index, setIndex] = useState<Index>();
  const [data, setData] = useState<Page>();
  const [structure, setStructure] = useState<Structure>();
  const [reference, setReference] = useState<Ref>();
  const [returnPage, setReturnPage] = useState<number>();
  const [translation, setTranslation] = useState('');
  const [language, setLanguage] = useState<'Chinese' | 'English'>('Chinese');
  const [job, setJob] = useState('');
  const [progress, setProgress] = useState('');
  const [refresh, setRefresh] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const original = useRef<HTMLDivElement>(null);
  const pageImage = useRef<HTMLImageElement>(null);
  const evidenceHighlight = useRef<HTMLSpanElement>(null);
  const pageNumber = Math.max(1, Math.min(page, paper?.page_count || 1));

  function focusEvidence() {
    const panel = original.current;
    const highlight = evidenceHighlight.current;
    if (panel && highlight && pageImage.current?.naturalWidth) {
      const context = Math.min(112, panel.clientHeight / 4);
      panel.scrollTop += highlight.getBoundingClientRect().top - panel.getBoundingClientRect().top - context;
    }
  }

  useEffect(focusEvidence, [data?.highlight]);

  useEffect(() => {
    let live = true;
    setIndex(undefined);
    setReference(undefined);
    setReturnPage(undefined);
    if (paper?.id) api<Index>(`/read/${paper.id}`).then(value => {if (live) setIndex(value);}).catch(e => {if (live) setError(message(e));});
    return () => { live = false; };
  }, [paper?.id]);

  useEffect(() => {
    let live = true;
    setData(undefined);
    setStructure(undefined);
    setTranslation('');
    const query = new URLSearchParams({language});
    if (evidenceId) query.set('evidence_id', evidenceId);
    if (paper?.id) api<Page>(`/read/${paper.id}/pages/${pageNumber}?${query}`).then(value => {if (live) setData(value);}).catch(e => {if (live) setError(message(e));});
    return () => { live = false; };
  }, [paper?.id, pageNumber, language, refresh, evidenceId]);

  useEffect(() => {
    if (!job) return;
    let live = true;
    const poll = async () => {
      try {
        const task = await api<TaskStatus>(`/tasks/${job}`);
        if (!live) return;
        setProgress(task.events.at(-1)?.message ?? '翻译排队中…');
        if (task.status === 'completed' || task.status === 'failed') {
          setJob('');
          setRefresh(count => count + 1);
          if (task.result?.warnings.length) setError(task.result.warnings.join(' '));
          else if (task.status === 'failed') setError('翻译失败。');
        }
      } catch (e) {if (live) {setError(message(e)); setJob('');}}
    };
    const timer = window.setInterval(() => void poll(), 1500);
    void poll();
    return () => { live = false; window.clearInterval(timer); };
  }, [job]);

  if (!paper) return <p className="tool-box">上传并解析一篇文献后，可以在这里联动阅读。</p>;

  async function queueTranslation(id: string, start: number, end: number) {
    setError(''); setBusy(true);
    try {
      setJob((await post<{id: string}>(`/read/${id}/translate`, {start,end,language})).id);
      setProgress('翻译排队中…');
    } catch(e) {setError(message(e));}
    finally {setBusy(false);}
  }

  async function translateSelection() {
    const selection = window.getSelection();
    if (!selection || !original.current?.contains(selection.anchorNode) || !original.current.contains(selection.focusNode) || !selection.toString().trim()) {
      setError('请先在左侧原文文本中划选需要翻译的内容。');
      return;
    }
    setError(''); setBusy(true);
    try {setTranslation((await post<{translation: string}>('/translate', {text: selection.toString().trim(), language})).translation);}
    catch(e) {setError(message(e));}
    finally {setBusy(false);}
  }

  function jumpReference(ref: Ref) {
    setReference(ref);
    setReturnPage(pageNumber);
    open(paper!.id, ref.page);
  }

  return <section className="tool-box">
    <h2>联动阅读与翻译</h2>
    <div className="tool-actions">
      {returnToTask && <button onClick={returnToTask}>← {returnLabel}</button>}
      <select aria-label="译文语言" value={language} disabled={busy || !!job} onChange={e => setLanguage(e.target.value as 'Chinese' | 'English')}>
        <option value="Chinese">中文</option><option value="English">学术英文</option>
      </select>
      <select aria-label="阅读文献" value={paper.id} onChange={e => open(e.target.value,1)}>{papers.map(item => <option key={item.id} value={item.id}>{item.title}{item.archived ? ' · 归档' : ''}</option>)}</select>
      <button disabled={pageNumber <= 1} onClick={() => open(paper.id,pageNumber-1)}>上一页</button>
      <span>{pageNumber} / {paper.page_count}</span>
      <button disabled={pageNumber >= paper.page_count} onClick={() => open(paper.id,pageNumber+1)}>下一页</button>
      <select aria-label="目录" value="" onChange={e => open(paper.id,Number(e.target.value))}>
        <option value="" disabled>目录跳转</option>
        {index?.outline.map((item,i) => <option key={i} value={item.page}>{'　'.repeat(Math.min(2,item.level-1))}{item.title} · {item.page}</option>)}
      </select>
    </div>
    <ErrorNote error={error}/>
    <div className="tool-actions">
      <button disabled={busy || !!job} onMouseDown={e => e.preventDefault()} onClick={() => void translateSelection()}>翻译划选</button>
      <button disabled={busy || !!job} onClick={() => void queueTranslation(paper.id,1,paper.page_count)}>翻译整篇（用于导出）</button>
      <a href={`/api/read/${paper.id}/translation.md?language=${language}`}>导出已完成译文</a>
      <button onClick={() => void api<Structure>(`/read/${paper.id}/pages/${pageNumber}/structure`).then(setStructure).catch(e => setError(message(e)))}>查看页面结构</button>
    </div>
    {progress && <p className="compose-note" role="status">{progress}</p>}
    {index?.abstract && <details><summary>摘要与元信息</summary><p>{index.metadata.author}</p><p>{index.abstract}</p></details>}
    {structure && <details open><summary>当前页结构</summary>
      <p>{structure.tables.length} 个表格候选，{structure.figures.length} 个图像区域，{structure.formula_candidates.length} 个公式候选。</p>
      {structure.tables.map((table,i) => <Grid key={i} rows={table.rows}/>)}
      {structure.formula_candidates.map((item,i) => <pre key={i}>{item.text}</pre>)}
    </details>}
    <div className="tool-columns reader-scan">
      <div><h3>PDF 原版 · 第 {pageNumber} 页</h3><div className="read-scroll reader-scan-scroll" ref={original}>
        <div className="pdf-page">
          <img ref={pageImage} onLoad={focusEvidence} src={`/api/read/${paper.id}/pages/${pageNumber}/image`} alt={`原始 PDF 第 ${pageNumber} 页`}/>
          {data?.highlight && <span className="pdf-highlight" ref={evidenceHighlight} role="img" aria-label="原文证据位置"
            style={{left: `${data.highlight[0] * 100}%`, top: `${data.highlight[1] * 100}%`,
              width: `${data.highlight[2] * 100}%`, height: `${data.highlight[3] * 100}%`}}/>}
        </div>
      </div></div>
      <div><h3>本页原始提取文本</h3><div className="read-scroll reader-raw"><pre>{data?.text || '本页暂无可提取文本。'}</pre></div></div>
    </div>
    <Bilingual docId={paper.id} start={pageNumber} end={pageNumber} language={language}
      focusId={evidenceId} onOpenPage={target => {if (target !== pageNumber) open(paper.id, target);}}/>
    {translation && <div className="tool-result"><p>{translation}</p><button onClick={() => setTranslation('')}>收起划选译文</button></div>}
    <div className="tool-actions">{data?.citations.map(label => {
      const item = index?.references.find(ref => ref.label === label);
      return item && <button key={label} onClick={() => jumpReference(item)}>引用 {label}</button>;
    })}</div>
    {reference && <div className="tool-result"><p>{reference.text}</p><button onClick={() => open(paper.id,returnPage || reference.citation_page || 1)}>返回正文</button></div>}
    <details><summary>参考文献（{index?.references.length ?? 0} 项或页）</summary>
      {index?.references.map((ref,i) => <div className="tool-result" key={i}><p>{ref.text.slice(0,700)}</p>
        <button onClick={() => jumpReference(ref)}>参考文献第 {ref.page} 页</button>
        {ref.citation_page && <button onClick={() => open(paper.id,ref.citation_page!)}>正文第 {ref.citation_page} 页</button>}
      </div>)}
    </details>
  </section>;
}

type SearchPaper = {id: string; title: string; authors: string[]; published: string; abstract: string; url: string; code_url?: string; rating?: number; reason?: string};
type Topic = {id: string; query: string; interval_minutes: number; error?: string; results: SearchPaper[]};

export function Discovery({open}: {open: OpenPaper}) {
  const [query,setQuery] = useState('');
  const [results,setResults] = useState<SearchPaper[]>([]);
  const [topics,setTopics] = useState<Topic[]>([]);
  const [interval,setIntervalMinutes] = useState(60);
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  const update = (topic: Topic) => setTopics(items => [...items.filter(item => item.id !== topic.id),topic]);

  useEffect(() => {
    let live = true;
    const load = () => api<Topic[]>('/literature/topics').then(items => {if (live) setTopics(items);}).catch(e => {if (live) setError(message(e));});
    void load();
    const timer = window.setInterval(load, 20000);
    return () => {live = false; window.clearInterval(timer);};
  }, []);

  async function action(operation: () => Promise<void>) {
    setBusy(true); setError('');
    try {await operation();} catch(e) {setError(message(e));} finally {setBusy(false);}
  }

  function card(paper: SearchPaper, topic?: Topic) {
    return <article key={paper.id} className="tool-result">
      <h3><a href={paper.url} target="_blank" rel="noreferrer">{paper.title}</a></h3>
      <p>{paper.authors.slice(0,4).join('、')} · {paper.published}</p>
      {paper.reason && <p>{paper.reason}</p>}
      <details><summary>摘要</summary><p>{paper.abstract}</p></details>
      <div className="tool-actions">
        <button disabled={busy} onClick={() => void action(async () => {
          const imported = await post<{id:string}>('/literature/import',{arxiv_id:paper.id}); open(imported.id,1);
        })}>导入 PDF</button>
        {paper.code_url && <a href={paper.code_url} target="_blank" rel="noreferrer">摘要中的代码链接</a>}
        {topic && [1,-1].map(rating => <button key={rating} disabled={busy} aria-pressed={paper.rating===rating} onClick={() => void action(async () => {
          update(await post<Topic>(`/literature/topics/${topic.id}/feedback`,{paper_id:paper.id,rating:paper.rating===rating ? 0 : rating}));
        })}>{rating===1 ? '赞' : '踩'}</button>)}
      </div>
    </article>;
  }

  return <section className="tool-box">
    <h2>arXiv 检索与主题追踪</h2>
    <ErrorNote error={error}/>
    <div className="tool-actions">
      <input aria-label="arXiv 检索词" value={query} maxLength={240} placeholder="标题、英文关键词或 arXiv 编号" onChange={e => setQuery(e.target.value)}/>
      <button disabled={busy || !query.trim()} onClick={() => void action(async () => setResults(await api<SearchPaper[]>(`/literature/search?query=${encodeURIComponent(query)}`)))}>检索</button>
      <label>刷新间隔 <select value={interval} onChange={e => setIntervalMinutes(Number(e.target.value))}>
        <option value={30}>30 分钟</option><option value={60}>1 小时</option><option value={1440}>每天</option>
      </select></label>
      <button disabled={busy || !query.trim()} onClick={() => void action(async () => {
        const topic = await post<Topic>('/literature/topics',{query,interval_minutes:interval});
        update(topic);
        update(await post<Topic>(`/literature/topics/${topic.id}/refresh`,{}));
      })}>追踪并刷新</button>
    </div>
    {results.map(item => card(item))}
    {topics.map(topic => <section key={topic.id} className="tool-result">
      <h3>{topic.query} · 每 {topic.interval_minutes} 分钟</h3>
      <div className="tool-actions">
        <button disabled={busy} onClick={() => void action(async () => update(await post<Topic>(`/literature/topics/${topic.id}/refresh`,{})))}>立即刷新</button>
        <button disabled={busy} onClick={() => void action(async () => {
          await api(`/literature/topics/${topic.id}`,{method:'DELETE'}); setTopics(items => items.filter(item => item.id!==topic.id));
        })}>停止追踪</button>
      </div>
      {topic.error && <ErrorNote error={topic.error}/>}
      {topic.results.map(item => card(item,topic))}
    </section>)}
  </section>;
}

type Idea = {document_id: string; title: string; page: number; quote: string; cue: string; timeline: string | null;
  duplicates: number; terms: string[]; verdict: 'solved' | 'partial' | 'open' | 'unchecked'; why: string;
  model_rejected?: {document_id: string; title: string; page: number; quote: string; timeline: string; model_reason?: string}[];
  covers?: {wanted: string[]; covered: string[]};
  sources: {document_id: string; title: string; page: number; quote: string; arxiv_id: string; timeline: string | null}[];
  solved_by: {document_id: string; title: string; page: number; quote: string; timeline: string; shared_phrases?: string[]; shared_terms?: string[];
    checked_by?: 'words' | 'words-unverified' | 'model' | 'model-rejected'; model_reason?: string}[];
  still_open_in: {document_id: string; title: string; page: number; timeline: string}[];
  examined: {document_id: string; title: string; timeline: string}[]};

type GraphNode = Pick<Paper,'id'|'title'> & {rank: number; pagerank: number; in_degree: number; out_degree: number;
  betweenness: number | null; closeness: number | null; role: Role; reason: string;
  versions: {id: string; version: number | null; title: string}[];
  cited_span: {from: string; to: string; years: number; count: number} | null};
type Role = 'foundation' | 'bridge' | 'hub' | 'source' | 'member' | 'frontier' | 'isolated';
type GraphData = {nodes: GraphNode[]; edges: {source: string; target: string; page: number; quote: string; from_document?: string}[];
  overview: string[]; ideas: Idea[]; summary: {raw: number; deduped: number; merged: number; clustered?: number; hidden?: number; solved: number; partial: number;
    open: number; unchecked: number; by_model: number}; method: string;
  core: string[]; diagnosis: {nodes: number; edges: number; components: number; isolated: string[];
    cycle: boolean; note: string; foundation_count?: number; bridge_count?: number}};

// 角色 -> 颜色 + 中文名。图上和图例必须用同一套，否则"深色那个是什么"要另外解释。
// 每个角色配好底色与字色：浅底配白字会糊成一片，深底配深字同样读不出。
const ROLE: Record<Role,{label: string; color: string; ink: string}> = {
  foundation: {label: '基石', color: '#31573e', ink: '#ffffff'},
  bridge: {label: '桥梁', color: '#4f7a5f', ink: '#ffffff'},
  hub: {label: '综述/入口', color: '#7d9a72', ink: '#ffffff'},
  source: {label: '源头', color: '#9ab08d', ink: '#24301f'},
  member: {label: '成员', color: '#c3cfb8', ink: '#24301f'},
  frontier: {label: '最新一层', color: '#d8dfd2', ink: '#24301f'},
  isolated: {label: '孤立', color: '#e5e7e0', ink: '#5a6255'},
};

// 生成图谱要现算四中心性，20 篇文献时会有明显停顿。白屏会让人以为按钮没反应，
// 所以给一个占据同等高度的骨架：不是装饰，是"它确实在工作"的唯一信号。
function GraphSkeleton() {
  return <div className="graph-skeleton" role="status" aria-label="正在计算引用图谱">
    <div className="skeleton-ring"/>
    <div className="skeleton-lines">{[0,1,2,3].map(i => <span key={i}/>)}</div>
  </div>;
}

export function Graph({ids,open}: {ids: string[]; open: OpenPaper}) {
  const [data,setData] = useState<GraphData>();
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  // 点开一个节点看它凭什么被这样判：角色理由、中心性、与谁有引用关系。
  // 只画不解释的话，"深色那个为什么是基石"就得靠嘴说，那不算可视化。
  const [picked,setPicked] = useState('');
  const [exported,setExported] = useState<{format: string; text: string}>();
  // 椭圆环的半径随节点数自适应。
  // 固定 215×134 在 5 个节点时很好看，到 20 个就挤成一片——实测最小间距是 0，
  // 两个圆正好相切（椭圆短轴方向最密）。节点越多环越大，同时把圆缩小一点，
  // 因为这时"看清全貌"比"圆大好点"更重要。
  const count = data?.nodes.length ?? 0;
  const spread = Math.min(1, Math.max(0, (count - 6) / 18));   // 6 篇起开始扩，24 篇到最大
  const ringX = 215 + 45 * spread;
  const ringY = 134 + 26 * spread;
  const points = new Map(data?.nodes.map((node,i) => {
    const angle = 2*Math.PI*i/data.nodes.length - Math.PI/2;
    return [node.id,{x:320+ringX*Math.cos(angle),y:185+ringY*Math.sin(angle)}];
  }));
  const title = (id: string) => data?.nodes.find(node => node.id === id)?.title ?? id;
  const peak = Math.max(1e-6, ...(data?.nodes.map(node => node.pagerank) ?? [1]));
  const role = (node: GraphNode) => ROLE[node.role] ?? ROLE.member;
  const pickedNode = data?.nodes.find(node => node.id === picked);
  // 某个节点的邻居：direction='in' 是被谁引用，'out' 是它引用了谁。去重，
  // 因为 v1 和 v7 常常各引一次同一篇，同一篇会连着出现两遍。
  const neighbours = (id: string, direction: 'in' | 'out') => Array.from(new Set(
    (data?.edges ?? []).filter(edge => direction === 'in' ? edge.target === id : edge.source === id)
      .map(edge => direction === 'in' ? edge.source : edge.target)));
  const exportAs = async (format: string) => {
    setBusy(true); setError('');
    try {setExported(await post('/graph/diagram',{document_ids:ids,format}));}
    catch(e) {setError(message(e));} finally {setBusy(false);}
  };
  return <section className="tool-box">
    <h2>局域引用图谱</h2>
    <div className="tool-actions"><span>当前纳入 {ids.length} 篇。可在文献库中勾选范围。</span>
      <button disabled={busy || !ids.length} onClick={async () => {
        setBusy(true); setError('');
        try {setData(await post('/graph',{document_ids:ids}));} catch(e) {setError(message(e));} finally {setBusy(false);}
      }}>生成图谱</button>
    </div>
    <ErrorNote error={error}/>
    {busy && !data && <GraphSkeleton/>}
    {data && <>
      <div className="tool-columns">
        <svg className="tool-figure" viewBox="0 0 640 370" aria-label="局域引用图谱">
          <defs><marker id="citation-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#83a06a"/></marker></defs>
          {data.edges.map((edge,i) => {
            const a = points.get(edge.source)!, b = points.get(edge.target)!;
            const length = Math.hypot(b.x-a.x,b.y-a.y) || 1;
            // 与选中节点相连的边加深：在 20 个节点里顺着一条线找关系，比看表快。
            const active = picked && (edge.source === picked || edge.target === picked);
            return <line key={i} x1={a.x} y1={a.y} x2={b.x-18*(b.x-a.x)/length} y2={b.y-18*(b.y-a.y)/length}
              stroke={active ? '#31573e' : '#83a06a'}
              // 20 个节点、64 条边在环上必然交叉，全部实心画出来是一团网，
              // 反而看不清结构。默认压到 0.35，选中后与它无关的边再降到 0.1——
              // 于是"没选中时看分布，选中后看关系"，同一张图承担两次判断。
              strokeOpacity={picked ? (active ? 1 : 0.1) : 0.35}
              strokeWidth={active ? 3 : 1.4} markerEnd="url(#citation-arrow)"/>;
          })}
          {data.nodes.map((node,i) => {
            const point = points.get(node.id)!;
            const {color} = role(node);
            // 圆半径按 PageRank 缩放：一眼能看出差距，而不是所有节点一样大只换编号。
            // 节点多时整体收一档，否则 20 个圆会把环挤满、边全被遮住。
            const radius = (11 + 13 * (node.pagerank / peak)) * (1 - 0.18 * spread);
            const core = data.core.includes(node.id);
            const light = ['member','frontier','isolated'].includes(node.role);
            return <g key={node.id} role="button" tabIndex={0} style={{cursor:'pointer'}}
              onClick={() => {
                const next = picked === node.id ? '' : node.id;
                setPicked(next);
                // 详情面板在右侧栏底部，1440 高的视口里常常在折线以下。
                // 点了看不见等于没点，所以拉进视野。
                if (next) {window.requestAnimationFrame(() => {
                  document.querySelector('.node-detail')?.scrollIntoView({block:'nearest', behavior:'smooth'});});}
              }}
              onKeyDown={event => {if (event.key === 'Enter' || event.key === ' ') setPicked(node.id);}}>
              <title>{node.title}</title>
              {picked === node.id && <circle cx={point.x} cy={point.y} r={radius+8} fill="none" stroke="#b4762a" strokeWidth="2"/>}
              {core && <circle cx={point.x} cy={point.y} r={radius+4.5} fill="none" stroke="#31573e" strokeWidth="1.4" strokeDasharray="3 3"/>}
              <circle cx={point.x} cy={point.y} r={radius} fill={color} stroke={core ? '#1f3325' : 'none'} strokeWidth="2"/>
              <text x={point.x} y={point.y+4} textAnchor="middle" fill={light ? '#24301f' : '#fff'} fontSize="10">{i+1}</text>
            </g>;
          })}
        </svg>
        <div>
          <h3>核心文献筛选</h3>
          <p className="result-note">虚线外圈是核心节点（共 {data.core.length} 个 = 基石 {data.diagnosis.foundation_count ?? '-'} + 桥接 {data.diagnosis.bridge_count ?? '-'}）。基石要求 PageRank 与被引次数同时进前列，单一指标不算；桥接负责把几块文献连起来。点节点可看判据。</p>
          <table className="metric-table"><thead><tr><th>#</th><th>文献</th><th>角色</th><th>PageRank</th><th>被引</th><th>引</th><th>介数</th><th>被引跨度</th></tr></thead>
            <tbody>{data.nodes.map((node,i) => <tr key={node.id} className={data.core.includes(node.id) ? 'core-row' : ''}>
              <td>{i+1}</td>
              <td><button onClick={() => open(node.id,1)}>{node.title}</button>
                {node.versions.length > 1 && <span className="result-note"> · 合并 {node.versions.length} 个版本</span>}</td>
              <td><span className="role-chip" style={{background: role(node).color, color: role(node).ink}}>{role(node).label}</span></td>
              <td>{node.pagerank.toFixed(3)}</td><td>{node.in_degree}</td><td>{node.out_degree}</td>
              <td>{node.betweenness === null ? '—' : node.betweenness.toFixed(3)}</td>
              <td>{node.cited_span ? `${node.cited_span.from} → ${node.cited_span.to}（${node.cited_span.years} 年）` : '—'}</td>
            </tr>)}</tbody>
          </table>
          {pickedNode && <div className="node-detail">
            <div className="node-detail-head"><strong>{pickedNode.title}</strong>
              <button onClick={() => setPicked('')}>关闭</button></div>
            <p className="result-note">
              <span className="role-chip" style={{background: role(pickedNode).color, color: role(pickedNode).ink}}>{role(pickedNode).label}</span>
              {' '}{pickedNode.reason}</p>
            <dl className="node-stats">
              <div><dt>PageRank</dt><dd>{pickedNode.pagerank.toFixed(3)}</dd></div>
              <div><dt>入度 / 出度</dt><dd>{pickedNode.in_degree} / {pickedNode.out_degree}</dd></div>
              <div><dt>介数</dt><dd>{pickedNode.betweenness === null ? '图太小不计算' : pickedNode.betweenness.toFixed(3)}</dd></div>
              <div><dt>被引跨度</dt><dd>{pickedNode.cited_span ? `${pickedNode.cited_span.from} → ${pickedNode.cited_span.to}` : '库内无更晚引用'}</dd></div>
            </dl>
            <p className="result-note">被这些文献引用：
              {neighbours(pickedNode.id,'in').map(id => <button key={id} onClick={() => open(id,1)}>{title(id)}</button>)}
              {!neighbours(pickedNode.id,'in').length && '无（库里没有更晚的论文引用它）'}
            </p>
            <p className="result-note">它引用了：
              {neighbours(pickedNode.id,'out').map(id => <button key={id} onClick={() => open(id,1)}>{title(id)}</button>)}
              {!neighbours(pickedNode.id,'out').length && '无（库里没有它的参考文献）'}
            </p>
            <button onClick={() => open(pickedNode.id,1)}>打开这篇文献</button>
          </div>}
          {data.nodes.slice(0,4).map(node => <p className="result-note" key={node.id}>
            <strong>{node.title}</strong>：{node.reason}</p>)}
          <p className="result-note">{data.diagnosis.note}</p>
          <div className="tool-actions"><span>导出图脚本（贴进论文）：</span>
            {(['tikz','dot','mermaid'] as const).map(fmt => <button key={fmt} disabled={busy} onClick={() => void exportAs(fmt)}>
              {fmt === 'dot' ? 'Graphviz' : fmt === 'tikz' ? 'TikZ' : 'Mermaid'}</button>)}
          </div>
          {exported && <div className="tool-result"><p className="result-note">已按真实引用边生成 {exported.format.toUpperCase()} 脚本，可直接编译：</p>
            <pre className="figure-script">{exported.text}</pre></div>}
        </div>
      </div>
      <h3>引用证据与简述</h3>
      {!data.edges.length && <p>当前范围内没有找到可核对的引用边。</p>}
      {data.edges.map((edge,i) => <details className="tool-result" key={i}><summary>{title(edge.source)} → {title(edge.target)}</summary>
        <p>{edge.quote.slice(0,750)}</p><button onClick={() => open(edge.source,edge.page)}>核对第 {edge.page} 页</button>
      </details>)}
      {data.overview.map((line,i) => <p key={i}>{line}</p>)}
      <h3>Future Work 创见（去重后按时间线消歧）</h3>
      <p className="result-note">原文共 {data.summary.raw} 条自述方向，跨论文/跨版本去重合并 {data.summary.merged} 条后剩 {data.summary.clustered ?? data.summary.deduped} 条，展示前 {data.summary.deduped} 条：
        {data.summary.solved} 条已被后续论文解决
        {data.summary.partial ? `、${data.summary.partial} 条部分解决` : ''}
        、{data.summary.open} 条仍开放、{data.summary.unchecked} 条无法判定
        {data.summary.by_model ? `（其中 ${data.summary.by_model} 条由模型复核确认，非词面硬匹配）` : ''}。
        {data.method}</p>
      {data.ideas.map((item,i) => {
        const check = item.solved_by[0]?.checked_by;
        // 标签口径（第四轮复审）：区分「回应了同一个问题」与「实现了指定方法」，只有后者才是「已解决」。
        //  - 模型复核确认 → 已被解决（模型复核）
        //  - 词面命中但未复核（含离线/预算用尽的 words）→ 一律只显示「候选回应」，不当结论
        //  - 模型高置信度否决 → 无法判定，并在下方展示否决理由（如主题相近但机制不同）
        const tone = item.verdict === 'solved' ? (check === 'model' ? 'cited' : 'partial')
          : item.verdict === 'partial' ? 'partial'
          : item.verdict === 'open' ? 'unknown' : 'absent';
        const label = item.verdict === 'solved'
          ? (check === 'model' ? '已被解决（模型复核）' : '候选回应（未复核）')
          : item.verdict === 'partial' ? '部分已解决'
          : item.verdict === 'open' ? '仍开放' : '无法判定';
        return <article className="tool-result idea" key={i}>
          <div className="lineage-head"><strong>{item.verdict === 'solved' && item.solved_by.length
            ? `原提出：${item.title}（${item.timeline}）`
            : `${item.title}（${item.timeline ?? '无编号'}）`}</strong>
            <span className={`cite-badge ${tone}`}>{label}</span></div>
          <blockquote>{item.quote}</blockquote>
          <button onClick={() => open(item.document_id,item.page)}>原文第 {item.page} 页</button>
          {!!item.duplicates && <span className="result-note">另有 {item.duplicates} 处提出同一方向。
            {item.sources.filter(source => source.document_id !== item.document_id).map(source => {
              // 同名通常是同一篇论文的另一个版本（v1/v7）。写成"另一篇"会让人以为有两篇论文在提同一件事。
              const same = source.title.trim() === item.title.trim();
              return <button key={source.document_id} onClick={() => open(source.document_id,source.page)}>
                {same ? '同一论文另一版本' : source.title.slice(0,20)}（{source.timeline ?? '无编号'}）第 {source.page} 页</button>;
            })}</span>}
          {!!item.covers?.wanted.length && <span className="result-note">
            原文落点：{item.covers.wanted.join('、')}　证据覆盖：{item.covers.covered.length
              ? item.covers.covered.join('、') : '一个都没提到'}</span>}
          <span className="result-note">{item.why}</span>
          {item.model_rejected?.map(hit => <div key={`rej-${hit.document_id}`}>
            <blockquote><strong>复核否决：{hit.title}（{hit.timeline}）第 {hit.page} 页</strong> · {hit.quote.slice(0,160)}
              <span className="result-note">模型理由：{hit.model_reason ?? ''}（已降为「无法判定」，不再展示为已解决）</span></blockquote>
          </div>)}
          {item.solved_by.map(hit => <div key={hit.document_id}>
            <blockquote><strong>{hit.title}（{hit.timeline}）第 {hit.page} 页</strong> · {hit.quote.slice(0,240)}
              <span className="result-note">共用词：{(hit.shared_phrases?.length ? hit.shared_phrases : hit.shared_terms ?? []).join('、') || '无（模型复核，非词面命中）'}
                {hit.checked_by === 'model' ? ` · 模型复核：${hit.model_reason ?? ''}` : ''}</span></blockquote>
            <button onClick={() => open(hit.document_id,hit.page)}>核对成果句</button>
          </div>)}
        </article>;
      })}
      {!data.ideas.length && <p>当前范围内未提取到明确的未来工作段落。</p>}
    </>}
  </section>;
}

type Chart = {columns: string[]; numeric_columns: string[]; label: string; value: string; labels: string[]; values: number[]; kind: 'bar'|'line'|'radar'; rows: string[][]; caption: string; script: string};

function Grid({headers,rows}: {headers?: string[]; rows: (string | null)[][]}) {
  return <div className="comparison-scroll"><table className="comparison-table">
    {headers && <thead><tr>{headers.map((header,i) => <th key={i}>{header}</th>)}</tr></thead>}
    <tbody>{rows.slice(0,20).map((row,i) => <tr key={i}>{row.map((cell,j) => <td key={j}>{cell}</td>)}</tr>)}</tbody>
  </table></div>;
}

function ChartPreview({chart}: {chart: Chart}) {
  const values = chart.values.slice(0,60);
  const low = Math.min(0,...values), high = Math.max(0,...values), span = high-low || 1;
  const y = (value: number) => 220-(value-low)*170/span;
  const step = 570/values.length;
  const points = values.map((value,i) => {
    if (chart.kind !== 'radar') return [54+step*(i+.5), y(value)];
    const angle = i*2*Math.PI/values.length;
    return [330+160*Math.cos(angle),170+58*Math.sin(angle)-85*(value-low)/span];
  });
  return <svg className="tool-figure" viewBox="0 0 660 255" aria-label={chart.caption}>
    {chart.kind !== 'radar' && <line x1="54" y1={y(0)} x2="624" y2={y(0)} stroke="#83947d"/>}
    {chart.kind === 'bar' ? points.map(([x,top],i) => <rect key={i} x={x-step*.32} y={Math.min(top,y(0))} width={step*.64} height={Math.max(1,Math.abs(top-y(0)))} fill="#62824b"><title>{chart.labels[i]}：{values[i]}</title></rect>)
      : <><polyline fill={chart.kind==='radar' ? '#d4e4c8' : 'none'} stroke="#47724b" strokeWidth="2" points={(chart.kind==='radar' ? [...points,points[0]] : points).map(point => point.join(',')).join(' ')}/>
        {points.map(([x,top],i) => <circle key={i} cx={x} cy={top} r="3" fill="#31573e"><title>{chart.labels[i]}：{values[i]}</title></circle>)}</>}
    {points.length <= 14 && points.map(([x,top],i) => <text key={i} x={x} y={chart.kind==='radar' ? top-10 : 243} textAnchor="middle" fontSize="10">{chart.labels[i].slice(0,12)}</text>)}
  </svg>;
}

export function Writing({ids}: {ids: string[]}) {
  const [idea,setIdea] = useState('');
  const [outline,setOutline] = useState<{markdown: string; mermaid: string}>();
  const [translation,setTranslation] = useState('');
  const [file,setFile] = useState<File>();
  const [chart,setChart] = useState<Chart>();
  const [kind,setKind] = useState<Chart['kind']>('bar');
  const [label,setLabel] = useState('');
  const [value,setValue] = useState('');
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  async function action(operation: () => Promise<void>) {
    setBusy(true); setError('');
    try {await operation();} catch(e) {setError(message(e));} finally {setBusy(false);}
  }
  return <section className="tool-box">
    <h2>写作与绘图</h2>
    <ErrorNote error={error}/>
    <label>研究构想或待译中文摘要<textarea value={idea} onChange={e => setIdea(e.target.value)} maxLength={2500}/></label>
    <div className="tool-actions">
      <button disabled={busy || idea.trim().length < 2 || !ids.length} onClick={() => void action(async () => setOutline(await post('/write/outline',{idea,document_ids:ids})))}>用 {ids.length} 篇文献生成提纲</button>
      <button disabled={busy || !idea.trim()} onClick={() => void action(async () => setTranslation((await post<{translation:string}>('/translate',{text:idea,language:'English'})).translation))}>学术英文翻译</button>
    </div>
    {outline && <div className="tool-result"><pre>{outline.markdown}</pre><div className="tool-actions">
      <button onClick={() => saveText('outline.md',outline.markdown)}>下载提纲</button>
      <button onClick={() => saveText('architecture.mmd',outline.mermaid)}>下载 Mermaid 架构图</button>
    </div></div>}
    {translation && <pre className="tool-result">{translation}</pre>}
    <h3>CSV 图表与图注</h3>
    <div className="tool-actions">
      <input aria-label="上传 CSV" type="file" accept=".csv,text/csv" onChange={e => {setFile(e.target.files?.[0]); setChart(undefined); setLabel(''); setValue('');}}/>
      <select aria-label="图表类型" value={kind} onChange={e => setKind(e.target.value as Chart['kind'])}><option value="bar">柱状图</option><option value="line">折线图</option><option value="radar">三维雷达图</option></select>
      {chart && <><select aria-label="标签列" value={label || chart.label} onChange={e => setLabel(e.target.value)}>{chart.columns.map(name => <option key={name}>{name}</option>)}</select>
        <select aria-label="数值列" value={value || chart.value} onChange={e => setValue(e.target.value)}>{chart.numeric_columns.map(name => <option key={name}>{name}</option>)}</select></>}
      <button disabled={busy || !file} onClick={() => void action(async () => {
        const form = new FormData(); form.append('file',file!); form.append('kind',kind); form.append('label',label); form.append('value',value);
        setChart(await api<Chart>('/write/chart',{method:'POST',body:form}));
      })}>生成图表</button>
    </div>
    {chart && <><ChartPreview chart={chart}/><p>{chart.caption}</p>
      <button onClick={() => saveText('draw_chart.py',chart.script)}>下载 Matplotlib 脚本</button>
      <details><summary>查看数据表（前 20 行）</summary><Grid headers={chart.columns} rows={chart.rows}/></details>
    </>}
  </section>;
}
