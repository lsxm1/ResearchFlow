import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { api, post } from './api';
import { Discovery, Graph, Reading, Writing } from './ResearchTools';
import { VersionDiff } from './VersionDiff';
import { CiteReader } from './CiteReader';
import { ReproNote } from './ReproNote';
import './style.css';
// 主题覆盖层必须排在 style.css 之后：它只覆盖观感，不改结构类名。
// 想回到旧外观，删掉这一行即可。
import './theme.css';

type Paper = {id: string; title: string; filename: string; status: string; page_count: number; processed_pages: number; text_pages: number; scan_pages?: number; ocr_pages?: number; file_url: string; error?: string; version?: number; arxiv_id?: string | null; archived: boolean};
// score 为可选：决策循环的工具（读章节、抽表格）不产生 BM25 分数，
// 章节归属则来自版面结构。前端不能假设这两者一定存在。
type Evidence = {id: string; document_id: string; title?: string; filename?: string; page: number; text: string; bbox?: number[]; score?: number | null; section?: string | null; kind?: string | null; block_id?: string | null; file_url?: string; source?: 'native' | 'ocr'; table?: {caption: string; row: number; column: number; heading: string; model?: string}};
type Citation = {source_id: string; quote: string};
type ComparisonExcerpt = {label: string; display?: string; source_id?: string; quote?: string; searched_queries: string[];
  alternatives?: {label: string; display: string; source_id: string; quote: string}[]};
type ComparisonCell = {document_id: string; status: 'missing' | 'candidate' | 'cited_summary' | 'verified_excerpt' | 'partial' | 'conflict'; source_id?: string; quote?: string; text?: string; searched_queries?: string[]; excerpts?: ComparisonExcerpt[]};
type Comparison = {
  papers: {id: string; title: string; filename: string}[];
  rows: {key: string; label: string; cells: ComparisonCell[]}[];
  findings?: {label: string; text: string; citations: Citation[]}[];
};
type IdeaStatus = {verdict: 'solved' | 'partial' | 'open' | 'unchecked'; why: string; covers?: {wanted: string[]; covered: string[]}; solved_by: {document_id: string; title: string; page: number; quote: string; timeline: string; shared_phrases?: string[]; shared_terms?: string[]}[]; still_open_in: {document_id: string; title: string; page: number; timeline: string}[]; examined: {document_id: string; title: string; timeline: string}[]};
type Lineage = {target: {document_id: string; title: string; arxiv_id?: string}; open_problems: {page: number; section: string | null; quote: string; cue: string; status?: IdeaStatus}[]; successors: {document_id: string; title: string; arxiv_id?: string | null; cites_target: boolean | null; quote: string; page: number | null; why?: string; evidence_id?: string}[]; external: {id: string; title: string; in_library?: string | null}[]; note?: string; future_work?: {raw: number; deduped: number; merged: number; solved: number; partial: number; open: number; unchecked: number}};
type Task = {id: string; question: string; document_ids: string[]; status: string; events: {step: string; message: string; tool: string; time: string}[]; result: null | {mode: string; claims: {text: string; source_id: string; quote: string; verified?: boolean; sources?: {source_id: string; quote: string}[]}[]; evidence: Evidence[]; warnings: string[]; comparison?: Comparison; trace?: {status: string; origin?: string; limitation: string; queries: string[]; steps: {index: number; action: string; args: Record<string, unknown>; reason: string; elapsed_ms: number; degraded?: string | null; trigger?: string; effect?: string}[]}; lineage?: Lineage; guardrails?: {guardrail: string; reason?: string; page?: number; document_id?: string; patterns?: string[]; kinds?: string[]; action?: string}[]}};
type Health = {model_mode: string; model_name?: string; version: string; ocr_available: boolean;
  ocr?: {available: boolean; language: string; tessdata: string; reason?: string | null}};
type Duplicate = {document_id: string; title: string; filename: string; version?: number; similarity: number; recommendation: string};

const statuses: Record<string, string> = {queued: '等待解析', parsing: '解析中', ready: '可检索', partial: '含OCR页', needs_ocr: '需要OCR', failed: '失败'};
// 护栏类型 -> 中文。和 guardrails.py 里的取值一一对应，改一边就要改另一边。
const GUARDRAIL_LABEL: Record<string, string> = {
  injection: '证据含指令注入', integrity: '学术诚信边界',
  tool_scope: '工具越权', tool_format: '参数格式',
};

// 决策输出是 JSON，逐 token 打出来是 {"act / ion": "se / arch… 这样的碎片。
// 直接显示等于给用户看电报码，所以边收边解析出"它选了什么动作、查什么词"，
// 原始输出折叠在下面备查——这才是"思考过程可视化"，而不是把 JSON 糊上去。
const ACTION_LABEL: Record<string, string> = {
  search_evidence: '检索原文', read_section: '读整节', extract_table: '抽表格',
  compare_papers: '逐字段对比', search_arxiv: '查 arXiv', trace_lineage: '追溯脉络',
  lookup_metadata: '查学术元数据', make_diagram: '生成图脚本', finish: '准备作答',
};

function describeDelta(raw: string) {
  const action = /"action"\s*:\s*"([a-z_]+)"/.exec(raw)?.[1];
  const query = /"(?:query|section|fetch_id)"\s*:\s*"([^"]{1,60})/.exec(raw)?.[1];
  const reason = /"reason"\s*:\s*"([^"]{1,80})/.exec(raw)?.[1];
  return {action, query, reason};
}

/** 订阅任务 SSE：拿 step 事件与模型 token 增量，任务结束时回调刷新详情。 */
function useTaskStream(taskId: string, onDone: () => void) {
  const [tokens, setTokens] = useState('');
  const [live, setLive] = useState<{step?: string; message: string; tool?: string}[]>([]);
  const [open, setOpen] = useState(false);
  // 回调放进 ref：否则每次渲染父组件换个箭头函数，effect 就会重连一次 SSE。
  const done = useRef(onDone);
  done.current = onDone;
  useEffect(() => {
    setTokens(''); setLive([]); setOpen(false);
    if (!taskId) return;
    const source = new EventSource(`/api/tasks/${taskId}/stream`);
    setOpen(true);
    source.onmessage = event => {
      let payload: {phase?: string; delta?: string; step?: string; message?: string; tool?: string};
      try { payload = JSON.parse(event.data); } catch { return; }
      if (payload.phase === 'token' && payload.delta) {
        setTokens(prev => prev + payload.delta!);
      } else if (payload.message) {
        setLive(prev => [...prev.slice(-40), {step: payload.step, message: payload.message!, tool: payload.tool}]);
      }
    };
    source.addEventListener('end', () => {source.close(); setOpen(false); done.current();});
    // SSE 断了不能让界面卡住：关掉连接，轮询兜底仍在跑。
    source.onerror = () => {source.close(); setOpen(false);};
    return () => source.close();
  }, [taskId]);
  return {tokens, live, open};
}
const views = {
  workspace: '文献与任务', reading: '联动阅读', versions: '版本对比', discovery: '检索与追踪',
  graph: '引用图谱', writing: '写作与绘图', roadmap: '模块计划',
} as const;
type View = keyof typeof views;
const roadmap = [
  ['01', '文献入库与解析', '增强版', '批量上传、OCR、正文相似提醒、目录与页面结构候选。同一论文多版本（v1/v7）自动识别，逐句差异对比：按句子而非块对齐，参考文献整体重编号不计入修订。'],
  ['02', '证据问答与对比', '基础版', '按问题选对比字段、补查证据缺口、原文溯源。模型摘要需配置服务。'],
  ['03', '联动阅读与翻译', '增强版', '中英对照按结构块一一对齐，两侧双向同步滚动（不按整页百分比）；译文逐段校验数字与语种，图表块原位裁图。划选与整篇翻译需配置模型。'],
  ['04', '论文搜索与追踪', '基础版', 'arXiv 搜索导入、定期刷新主题、推荐理由和反馈。'],
  ['05', '引用图谱与综述', '增强版', '引用证据、局域 PageRank、简述；Future Work 按句提炼、跨论文与跨版本去重，按 arXiv 时间线判定是否已被后续论文解决，判不准的写「无法判定」并列出查过哪几篇。'],
  ['06', '写作与图表', '基础版', '带引用提纲、CSV 图表和图注、Mermaid 与 Matplotlib 脚本。'],
];

function EvidenceCards({sources, openEvidence}: {sources: Evidence[]; openEvidence: (source: Evidence) => void}) {
  return <>{sources.map((source, index) => <article className="evidence" key={source.id}>
    <div className="evidence-head">
      <span className="source-number">{String(index + 1).padStart(2, '0')}</span>
      <button onClick={() => openEvidence(source)}>第 {source.page} 页 ↗</button>
    </div>
    <strong>{source.title}</strong>
    <p>{source.text}</p>
    <small>{typeof source.score === 'number' ? `BM25 ${source.score.toFixed(2)}` : (source.section ? `第 ${source.section} 节` : '原文块已定位')} · {source.source === 'ocr' ? 'OCR 识别片段' : '原文块已定位'}</small>
  </article>)}</>;
}

function SourceExcerpt({source, quote, openEvidence, title}: {source: Evidence; quote?: string; openEvidence: (source: Evidence) => void; title?: string}) {
  const table = source.table;
  return <div className="source-excerpt">
    <button className="source-jump" onClick={() => openEvidence(source)}>
      {title && `${title} · `}第 {source.page} 页{table ? ` · 表格第 ${table.row} 行第 ${table.column} 列` : '原文'} ↗
    </button>
    <details><summary>{table ? '查看表格证据' : source.source === 'ocr' ? '查看 OCR 引句' : '查看引句'}</summary>
      {table && <p>{table.caption}</p>}<p>{table?.model && `${table.model} · `}{table && `${table.heading} · `}{quote}</p>
    </details>
  </div>;
}

function LineageMap({lineage, evidence, openEvidence}: {lineage: Lineage; evidence: Evidence[]; openEvidence: (source: Evidence) => void}) {
  const tone = (value: boolean | null) => value === true ? ['已引用', 'cited'] : value === null ? ['无法核对', 'unknown'] : ['未出现', 'absent'];
  // 三态只用颜色 + 文案区分，不做隐藏：判不了的那条也要留在面板上，否则等于把"没查到"说成"没有了"。
  const ideaTone = (status?: IdeaStatus) => !status ? ['未判定', 'absent']
    : status.verdict === 'solved' ? ['已被解决', 'cited']
    : status.verdict === 'partial' ? ['部分已解决', 'partial']
    : status.verdict === 'open' ? ['仍开放', 'unknown'] : ['无法判定', 'absent'];
  return <section className="lineage">
    <div className="output-title"><h3>论文脉络</h3><span>{lineage.open_problems.length} 个遗留问题</span></div>
    <p className="result-note">遗留问题取自原文，点页码可核对；"是否已被后续论文解决"按 arXiv 时间线判断，附成果句与共用词，可人工推翻。</p>
    <div className="lineage-target"><strong>{lineage.target.title}</strong>{lineage.target.arxiv_id && <span className="result-note">arXiv:{lineage.target.arxiv_id}</span>}</div>
    {lineage.open_problems.map((item, index) => {
      const [label, state] = ideaTone(item.status);
      return <article className="claim" key={index}>
        <div className="lineage-head"><strong>遗留问题 {index + 1} · 原文措辞「{item.cue}」</strong><span className={`cite-badge ${state}`}>{label}</span></div>
        <blockquote>{item.quote}</blockquote>
        <span className="result-note">第 {item.page} 页{item.section ? ` · ${item.section} 节` : ''}</span>
        {!!item.status?.covers?.wanted.length && <span className="result-note">
          原文落点：{item.status.covers.wanted.join('、')}　证据覆盖：{item.status.covers.covered.join('、') || '一个都没提到'}</span>}
        {item.status?.why && <span className="result-note">{item.status.why}</span>}
        {item.status?.solved_by.map(hit => <blockquote key={hit.document_id}>
          <strong>{hit.title}（{hit.timeline}）第 {hit.page} 页</strong> · {hit.quote.slice(0, 220)}
          <span className="result-note">共用词：{(hit.shared_phrases?.length ? hit.shared_phrases : hit.shared_terms ?? []).join('、')}</span>
        </blockquote>)}
      </article>;
    })}
    {!!lineage.successors.length && <div className="lineage-row">
      <h4>后来者是否读过它</h4>
      <ul className="lineage-list">{lineage.successors.map(item => {
        const [label, state] = tone(item.cites_target);
        const source = item.evidence_id ? evidence.find(x => x.id === item.evidence_id) : undefined;
        return <li key={item.document_id}>
          <div className="lineage-head"><strong>{item.title}</strong><span className={`cite-badge ${state}`}>{label}</span></div>
          {item.quote && <blockquote>{item.quote}</blockquote>}
          {source && <button onClick={() => openEvidence(source)}>参考文献 · 第{source.page}页 ↗</button>}
          {item.why && <span className="result-note">{item.why}</span>}
        </li>;
      })}</ul>
    </div>}
    {!!lineage.external.length && <div className="lineage-row">
      <h4>库外候选</h4>
      <ul className="lineage-list">{lineage.external.map(item => <li key={item.id}>
        <div className="lineage-head"><strong>{item.title}</strong><span className={`cite-badge ${item.in_library ? 'cited' : 'unknown'}`}>{item.in_library ? '已在库' : '未入库'}</span></div>
        <span className="result-note">arXiv:{item.id}{item.in_library ? '' : ' · 要判断是否解决，须下载正文'}</span>
      </li>)}</ul>
    </div>}
    {lineage.note && <p className="result-note">{lineage.note}</p>}
    <p className="result-note">引用只说明读过它，不等于解决了问题。判断"是否解决"必须对照被引论文正文。</p>
  </section>;
}

function ComparisonTable({table, evidence, openEvidence}: {table: Comparison; evidence: Evidence[]; openEvidence: (source: Evidence) => void}) {
  return <section>
    {!!table.findings?.length && <div>
      <div className="output-title"><h3>跨论文结论</h3></div>
      {table.findings.map(item => <article className="claim" key={item.label}>
        <strong>{item.label}</strong><p>{item.text}</p>
        {item.citations.map(ref => {
          const source = evidence.find(candidate => candidate.id === ref.source_id);
          return source && <SourceExcerpt key={source.id} source={source} quote={ref.quote}
            openEvidence={openEvidence} title={source.title}/>;
        })}
      </article>)}
    </div>}
    <div className="output-title"><h3>分项对比证据</h3><span>{table.papers.length} 篇</span></div>
    {table.papers.length > 2 && <p className="result-note">左右滚动可查看所有论文。</p>}
    <div className="comparison-scroll">
      <table className="comparison-table" data-wide={table.papers.length > 2}>
        <thead><tr><th scope="col">字段</th>{table.papers.map(paper => <th scope="col" key={paper.id}>{paper.title}</th>)}</tr></thead>
        <tbody>{table.rows.map(row => <tr key={row.key}>
          <th scope="row">{row.label}</th>
          {row.cells.map(cell => {
            const source = evidence.find(item => item.id === cell.source_id);
            return <td key={cell.document_id}>
              {cell.excerpts?.map(excerpt => {
                const cited = evidence.find(item => item.id === excerpt.source_id);
                return <div className="facet-excerpt" key={excerpt.label}>
                  <strong>{excerpt.label}{excerpt.display && ` · ${excerpt.display}`}</strong>
                  {cited ? <SourceExcerpt source={cited} quote={excerpt.quote} openEvidence={openEvidence}/>
                    : excerpt.alternatives ? <>
                      <p className="warning">证据冲突，待核对</p>
                      {excerpt.alternatives.map(alternative => {
                        const source = evidence.find(item => item.id === alternative.source_id);
                        return source && <div key={alternative.source_id}>
                          <strong>{alternative.label} · {alternative.display}</strong>
                          <SourceExcerpt source={source} quote={alternative.quote} openEvidence={openEvidence}/>
                        </div>;
                      })}
                    </> : <p className="result-note">未检得足够证据</p>}
                  {excerpt.searched_queries.length > 1 && <details><summary>查看补查</summary>
                    <ol>{excerpt.searched_queries.map(query => <li key={query}>{query}</li>)}</ol>
                  </details>}
                </div>;
              })}
              {cell.status === 'missing' && !cell.excerpts && <span className="result-note">未检得匹配片段</span>}
              {source && <>
                {cell.text && <p>{cell.text}</p>}
                {cell.status === 'verified_excerpt'
                  ? <><p>{cell.quote}</p>{source?.source === 'ocr' && <small className="result-note">OCR 识别片段</small>}</>
                  : <details><summary>{source.source === 'ocr' ? 'OCR 识别片段' : '原文候选'}</summary><p>{cell.quote}</p></details>}
                <button className="source-jump" onClick={() => openEvidence(source)}>第 {source.page} 页 ↗</button>
              </>}
              {(cell.searched_queries?.length ?? 0) > 1 && <details>
                <summary>查看两次检索</summary>
                <ol>{cell.searched_queries?.map((query, index) => <li key={index}>{query}</li>)}</ol>
              </details>}
            </td>;
          })}
        </tr>)}</tbody>
      </table>
    </div>
  </section>;
}

function App() {
  const [papers, setPapers] = useState<Paper[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [current, setCurrent] = useState<string>('');
  const [page, setPage] = useState(1);
  const [pageInput, setPageInput] = useState('1');
  const [readingSource, setReadingSource] = useState<string>();
  const [taskPosition, setTaskPosition] = useState<{top: number; left: number}>();
  const [question, setQuestion] = useState('What hardware and training schedule were used?');
  const [targetPaper, setTargetPaper] = useState('');
  const [health, setHealth] = useState<Health | null>(null);
  // 工具链清单：不是静态文案，来自 /api/tools，与后端实际注册的工具同源。
  const [toolList, setToolList] = useState<{name: string; when: string; args: Record<string, string>}[]>([]);
  const [tasks, setTasks] = useState<Task[]>([]);
  const [taskId, setTaskId] = useState('');
  const [uploading, setUploading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [view, setView] = useState<View>('workspace');
  const [readerMode, setReaderMode] = useState<'pdf' | 'text' | 'struct'>('pdf');
  const [pageText, setPageText] = useState('');
  const [pageFromOcr, setPageFromOcr] = useState(false);
  const [duplicates, setDuplicates] = useState<Duplicate[]>([]);
  const [changingVersion, setChangingVersion] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const taskOutput = useRef<HTMLDivElement>(null);
  const paper = papers.find(x => x.id === current);
  const task = tasks.find(x => x.id === taskId);
  // 只对"正在跑"的任务开 SSE。历史任务早就结束了，订阅它只会挂一个永远等不到
  // end 的连接（进程内缓冲里没有它的记录，closed 会一直是 false）。
  const taskRunning = !!taskId && !!task && !['completed', 'failed'].includes(task.status);
  const {tokens, live, open} = useTaskStream(taskRunning ? taskId : '',
    () => { void api<Task[]>('/tasks').then(setTasks).catch(() => {}); });
  const activePapers = papers.filter(item => !item.archived);
  const archivedPapers = papers.filter(item => item.archived);
  const archivedCount = archivedPapers.length;
  const activeSelection = selected.filter(id => activePapers.some(p => p.id === id && ['ready','partial'].includes(p.status)));

  useLayoutEffect(() => {
    const output = taskOutput.current;
    if (view !== 'workspace' || !taskPosition || !output) return;
    output.scrollTop = taskPosition.top;
    const comparison = output.querySelector<HTMLElement>('.comparison-scroll');
    if (comparison) comparison.scrollLeft = taskPosition.left;
    setTaskPosition(undefined);
  }, [view, taskPosition]);

  useEffect(() => {
    let active = true;
    let busy = false;
    const refresh = async () => {
      if (busy) return;
      busy = true;
      try {
        const [docs, h, history] = await Promise.all([api<Paper[]>('/documents'), api<Health>('/health'), api<Task[]>('/tasks')]);
        if (active) {setPapers(docs); setHealth(h); setTasks(history);}
      } catch { if (active) setHealth(null); }
      finally { busy = false; }
    };
    void refresh();
    const timer = setInterval(refresh, 1800);
    return () => {active = false; clearInterval(timer);};
  }, []);

  useEffect(() => {
    let active = true;
    setDuplicates([]);
    if (current && paper && !paper.archived && !['queued', 'parsing'].includes(paper.status)) {
      api<Paper & {duplicates: Duplicate[]}>(`/documents/${current}`).then(d => {if (active) setDuplicates(d.duplicates);}).catch(() => {});
    }
    return () => {active = false;};
  }, [current, paper?.status, paper?.archived, papers.length, archivedCount]);

  useEffect(() => {
    let active = true;
    setPageText('');
    setPageFromOcr(false);
    if (current && readerMode === 'text') {
      api<{text: string; source: string}>(`/documents/${current}/pages/${page}`).then(p => {
        if (active) {
          setPageText(p.text || '本页没有可提取文本，需要OCR或本页为空白页。');
          setPageFromOcr(p.source === 'ocr');
        }
      }).catch(e => {if (active) setPageText(e.message);});
    }
    return () => {active = false;};
  }, [current, page, readerMode, paper?.processed_pages, paper?.status]);

  useEffect(() => {
    if (view !== 'roadmap' || toolList.length) return;
    let active = true;
    api<{tools: typeof toolList}>('/tools')
      .then(d => {if (active) setToolList(d.tools || []);})
      .catch(() => {});
    return () => {active = false;};
  }, [view, toolList.length]);

  function openPaper(id: string, targetPage = 1) {
    setCurrent(id); setPage(targetPage); setPageInput(String(targetPage)); setView('workspace');
  }

  function openReading(id: string, targetPage: number) {
    setCurrent(id); setPage(targetPage); setPageInput(String(targetPage)); setView('reading');
    setReadingSource(undefined);
  }

  function openEvidence(source: Evidence) {
    if (!papers.some(paper => paper.id === source.document_id)) {
      setError('该文献已移除，无法打开原文。');
      return;
    }
    setTaskPosition({
      top: taskOutput.current?.scrollTop ?? 0,
      left: taskOutput.current?.querySelector('.comparison-scroll')?.scrollLeft ?? 0,
    });
    openReading(source.document_id, source.page);
    setReadingSource(source.id);
  }

  function navigate(next: View) {
    if (next !== view && next !== 'workspace') setTaskPosition(undefined);
    setView(next);
  }

  async function upload(files: FileList | null) {
    if (!files?.length) return;
    setUploading(true); setError(''); setNotice('');
    let completed = 0;
    try {
      for (const file of Array.from(files)) {
        const form = new FormData(); form.append('file', file);
        const response = await api<{document: Paper; exact_duplicate: boolean}>('/documents', {method: 'POST', body: form});
        openPaper(response.document.id);
        completed++;
        if (response.exact_duplicate) setNotice('相同文件已存在，已打开原有文献。');
      }
      setPapers(await api<Paper[]>('/documents'));
      setNotice(`${completed}份文件已处理，解析在后台继续。`);
    } catch (e) {setError(`${completed}份文件已处理。${(e as Error).message}`);}
    finally {setUploading(false); if (fileInput.current) fileInput.current.value = '';}
  }

  async function submit(compare = false) {
    setError(''); setSubmitting(true);
    try {
      const response = await api<{id: string}>(compare ? '/tasks/compare' : '/tasks', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({question, document_ids: activeSelection,
          ...(compare && activeSelection.length === 1 ? {target_paper: targetPaper.trim()} : {})}),
      });
      setTaskId(response.id);
      setTasks(await api<Task[]>('/tasks'));
    } catch(e) {setError((e as Error).message);}
    finally {setSubmitting(false);}
  }

  async function remove(id: string) {
    try {
      await api(`/documents/${id}`, {method: 'DELETE'});
      setPapers(p => p.filter(x => x.id !== id)); setSelected(p => p.filter(x => x !== id));
      if (current === id) setCurrent('');
    } catch(e) {setError((e as Error).message);}
  }

  async function resolveVersion(keepId: string, archiveId: string) {
    setChangingVersion(true); setError('');
    try {
      await post('/documents/resolve-version', {keep_id: keepId, archive_id: archiveId});
      setPapers(items => items.map(item => item.id === archiveId ? {...item, archived: true} : item));
      setSelected(ids => ids.filter(id => id !== archiveId));
      setDuplicates([]);
      openPaper(keepId);
      setNotice('已保留选中的版本。另一份可在文献库的「归档版本」中恢复。');
    } catch (e) {setError((e as Error).message);}
    finally {setChangingVersion(false);}
  }

  async function restoreVersion(id: string) {
    setChangingVersion(true); setError('');
    try {
      await post(`/documents/${id}/restore`, {});
      setPapers(items => items.map(item => item.id === id ? {...item, archived: false} : item));
      openPaper(id);
      setNotice('已恢复版本，可重新加入研究任务。');
    } catch (e) {setError((e as Error).message);}
    finally {setChangingVersion(false);}
  }

  async function retryOcr(id: string) {
    setError('');
    try {
      await api(`/documents/${id}/retry-ocr`, {method: 'POST'});
      setPapers(await api<Paper[]>('/documents'));
    } catch (e) {setError((e as Error).message);}
  }

  function jump(value: number) {
    const next = Math.min(paper?.page_count || 1, Math.max(1, value || 1));
    setPage(next); setPageInput(String(next));
  }

  const eligibleCount = activeSelection.length;
  const readable = papers.filter(p => ['ready', 'partial', 'needs_ocr'].includes(p.status));
  const scopedPapers = readable.filter(p => !p.archived && (!activeSelection.length || activeSelection.includes(p.id))).slice(0, 24).map(p => p.id);
  return <div className="app">
    <aside className="nav">
      <div className="brand"><span className="brand-symbol">R<span>·</span></span><div>ResearchFlow<small>科研证据工作台</small></div></div>
      <div className="nav-label">研究空间</div>
      {(Object.keys(views) as View[]).map(key => <button key={key} className={view === key ? 'nav-item active' : 'nav-item'} onClick={() => navigate(key)}>{views[key]}</button>)}
      <div className="nav-bottom"><span className="version">LOCAL WORKSPACE / V0.1</span><p>从论文出发<br/>让每一次判断有据可查。</p><span className={health ? 'connection online' : 'connection'}>● {health ? '本地服务已连接' : '等待后端服务'}</span></div>
    </aside>
    <main>
      <header><div className="breadcrumb">我的研究 / <strong>{views[view]}</strong></div><span className="mode-badge">{health?.model_mode === 'configured' ? `模型已配置 · ${health.model_name}` : '证据检索模式 · 无模型调用'}</span></header>
      <div className="page-heading"><div><div className="eyebrow">RESEARCHFLOW</div><h1>{view === 'workspace' ? '把论文，变成可追溯的证据。' : views[view]}</h1><p>导入文献，寻找证据，回到原文。</p></div></div>
      {error && <div className="banner error" role="alert">{error}<button onClick={() => setError('')} aria-label="关闭错误提示">×</button></div>}
      {notice && <div className="banner" role="status">{notice}<button onClick={() => setNotice('')} aria-label="关闭提示">×</button></div>}
      {!health && <div className="banner error">后端尚未连接。请运行项目中的 start-backend.ps1。</div>}
      {view === 'reading' ? <Reading papers={readable} paperId={current} page={page} open={openReading} evidenceId={readingSource}
        returnToTask={taskPosition ? () => navigate('workspace') : undefined}
        returnLabel={task?.result?.comparison ? '返回对比' : '返回任务'}/>
        : view === 'versions' ? <VersionDiff papers={readable} open={openReading}/>
        : view === 'discovery' ? <Discovery open={openPaper}/>
        : view === 'graph' ? <Graph ids={scopedPapers} open={openReading}/>
        : view === 'writing' ? <Writing ids={scopedPapers}/>
        : view === 'roadmap' ? <>
          {!!toolList.length && <section className="toolchain">
            <div className="toolchain-head">
              <h2>Agent 可调用的工具链 · {toolList.length}</h2>
              <p>清单与后端实际注册的工具同源。标「外部 API」的会真的发出网络请求，不是本地查表。</p>
            </div>
            <div className="tool-grid">{toolList.map(t => <article key={t.name}>
              <code>{t.name}</code>
              <p>{t.when}</p>
              {t.args && <small>{Object.keys(t.args).join(' · ')}</small>}
            </article>)}</div>
          </section>}
          <section className="roadmap">{roadmap.map(([num, title, state, desc]) => <article className="module-card" key={num}><span className="module-number">{num}</span><span className="state">{state}</span><h2>{title}</h2><p>{desc}</p></article>)}</section>
        </>
        : <div className="workspace">
        <section className="panel library"><div className="panel-heading"><div><h2>文献库 <span className="count">{activePapers.length}</span></h2><p>勾选文献，限定任务证据范围</p></div></div>
          <input ref={fileInput} type="file" accept="application/pdf,.pdf" multiple aria-label="上传PDF文件" onChange={e => void upload(e.target.files)} hidden/>
          <button className="upload" disabled={uploading || !health} onClick={() => fileInput.current?.click()}><span>＋</span>{uploading ? '上传中…' : '导入 PDF 文献'}<small>可多选 · 每份最多50MB</small></button>
          <div className="paper-list">{!papers.length ? <div className="empty small"><span>▧</span><h3>研究从一篇论文开始</h3><p>上传你的PDF，解析进度会显示在这里。</p></div> : activePapers.map(p => <article className={`paper ${current === p.id ? 'selected' : ''}`} key={p.id}>
            <div className="paper-top"><input type="checkbox" aria-label={`将${p.filename}加入任务`} checked={selected.includes(p.id)} disabled={!['ready','partial'].includes(p.status)} onChange={e => setSelected(s => e.target.checked ? [...s, p.id] : s.filter(x => x !== p.id))}/><button className="paper-title" onClick={() => openPaper(p.id)} title={p.title}>{p.title}</button></div>
            <div className="filename" title={p.filename}>{p.filename}</div><div className="paper-meta"><span className={`state ${p.status}`}>{statuses[p.status] || p.status}</span><span>{p.page_count ? `${p.processed_pages}/${p.page_count}页` : '排队中'}</span>
              {(p.ocr_pages || p.scan_pages) ? <span className={`scan-chip ${p.scan_pages ? 'warn' : ''}`}
                title={p.scan_pages
                  ? `${p.ocr_pages ?? 0} 页通过 OCR 识别出文字；${p.scan_pages} 页未识别出文字`
                  : `${p.ocr_pages} 页没有文本层，已通过 OCR 识别出文字`}>
                {p.scan_pages ? `OCR ${p.ocr_pages ?? 0} 页 · 失败 ${p.scan_pages} 页` : `OCR ${p.ocr_pages} 页`}
              </span> : null}
            </div>
            {['queued','parsing'].includes(p.status) && <progress max={p.page_count || 1} value={p.processed_pages} aria-label="解析进度"/>}
            {p.error && <p className="inline-error">{p.error}</p>}
            <div className="paper-actions"><button onClick={() => openPaper(p.id)}>打开原文 ↗</button><button onClick={() => void remove(p.id)} aria-label={`删除${p.filename}`}>移除</button></div>
          </article>)}
          {!!archivedPapers.length && <details className="archived-papers">
            <summary>归档版本（{archivedPapers.length}）</summary>
            {archivedPapers.map(item => <article className="paper" key={item.id}>
              <button className="paper-title" onClick={() => openPaper(item.id)}>{item.title}{item.version ? ` · v${item.version}` : ''}</button>
              <p className="filename">{item.filename}</p>
              <button disabled={changingVersion} onClick={() => void restoreVersion(item.id)}>恢复到文献库</button>
            </article>)}
          </details>}</div>
          <div className="library-footer">{eligibleCount} 篇已选 · 当前为单用户本地工作区</div>
        </section>
        <section className="panel reader"><div className="panel-heading"><div><h2>原文阅读</h2><p>{paper ? paper.filename : '查看证据对应的PDF页面'}</p></div><div className="segmented"><button className={readerMode === 'pdf' ? 'chosen' : ''} onClick={() => setReaderMode('pdf')}>PDF</button><button className={readerMode === 'text' ? 'chosen' : ''} onClick={() => setReaderMode('text')}>提取文本</button><button className={readerMode === 'struct' ? 'chosen' : ''} onClick={() => setReaderMode('struct')} title="按结构块阅读，正文里的 [n] 可跳到对应参考文献条目">结构·引用</button></div></div>
          {paper ? <>
            <div className="reader-toolbar"><button onClick={() => jump(page-1)} disabled={page <= 1} aria-label="上一页">←</button><form onSubmit={e => {e.preventDefault(); jump(Number(pageInput));}}><input type="number" min="1" max={paper.page_count || 1} value={pageInput} onChange={e => setPageInput(e.target.value)} aria-label="PDF页码"/> / {paper.page_count || '…'} 页 <button type="submit">跳转</button></form><button onClick={() => jump(page+1)} disabled={page >= paper.page_count} aria-label="下一页">→</button><a href={`${paper.file_url}#page=${page}`} target="_blank" rel="noreferrer">新窗口 ↗</a></div>
            {paper.archived && <div className="reader-note">当前是归档版本。 <button disabled={changingVersion} onClick={() => void restoreVersion(paper.id)}>恢复到文献库</button></div>}
            {!paper.archived && duplicates.map(d => <div className="duplicate" key={d.document_id}>
              <strong>发现正文相似文献 · {Math.round(d.similarity * 100)}%</strong>
              <span>当前 {paper.filename}{paper.version ? ` · v${paper.version}` : ''}</span>
              <span>对照 {d.filename}{d.version ? ` · v${d.version}` : ''}</span>
              <span>{d.recommendation} 另一份将归档，可随时恢复。</span>
              <div className="version-actions">
                <button onClick={() => openPaper(d.document_id)}>查看对照原文 ↗</button>
                <button disabled={changingVersion} onClick={() => void resolveVersion(d.document_id, paper.id)}>保留对照版本</button>
                <button disabled={changingVersion} onClick={() => void resolveVersion(paper.id, d.document_id)}>用当前版本替换</button>
              </div>
            </div>)}
            <ReproNote doc={paper.id}/>
            {['needs_ocr', 'partial'].includes(paper.status) && (() => {
              const scans = paper.scan_pages ?? 0;
              const recognized = paper.ocr_pages ?? 0;
              const lost = Math.max(0, scans - recognized);
              if (!lost) return null;
              return <div className={`reader-note${lost ? ' warn-note' : ''}`}>
                {health?.ocr_available
                  ? <>{scans ? `共 ${scans} 页没有文本层，其中 ${lost} 页未识别出文字。` : '本 PDF 没有文本层，尚未识别。'} <button onClick={() => void retryOcr(paper.id)}>进行 OCR ↗</button></>
                  : <>本 PDF 有 {lost} 页没有文本层，且 OCR 未就绪：{health?.ocr?.reason || '缺少语言包'}。运行 setup-ocr.ps1 后重启后端再试。</>}
              </div>;
            })()}
            {readerMode === 'text' && pageFromOcr && <div className="reader-note">本页文本来自 OCR，关键数字请对照 PDF 核实。</div>}
            {readerMode === 'pdf' ? <div className="reader-preview" key={`${current}:${page}`}>
              {['ready', 'partial', 'needs_ocr'].includes(paper.status)
                ? <img src={`/api/read/${paper.id}/pages/${page}/image`} alt={`${paper.filename} 第 ${page} 页`}/>
                : <p className="reader-note">{paper.status === 'failed' ? '预览不可用，可在新窗口打开 PDF。' : '解析完成后显示页面预览。'}</p>}
            </div> : readerMode === 'struct'
              ? <CiteReader doc={paper.id} page={page} jump={jump}/>
              : <pre className="page-text">{pageText || '正在读取本页…'}</pre>}
          </> : <div className="empty reader-empty"><div className="page-illustration"><span/><span/><span/><span/><span/></div><h3>原文始终在手边</h3><p>打开一篇文献，或点击检索结果中的出处。<br/>每条证据都保留论文、页码和原文片段。</p></div>}
        </section>
        <section className="panel agent"><div className="panel-heading"><div><h2>研究任务</h2><p>限定证据范围，让结果可核查</p></div><span className="tiny-mark">RF</span></div>
          <div className="task-compose"><label htmlFor="question">你希望从论文中找到什么？</label><textarea id="question" value={question} onChange={e => setQuestion(e.target.value)} maxLength={2000}/><div className="examples"><button onClick={() => setQuestion('What hardware and training schedule were used?')}>训练硬件</button><button onClick={() => setQuestion('这篇论文的 Adam β₁ 和 β₂ 分别是多少？')}>Adam β 参数</button><button onClick={() => setQuestion('Compare the BLEU results for English to German and English to French.')}>实验指标</button></div><button className="primary" onClick={() => void submit()} disabled={!health || !eligibleCount || question.trim().length < 2 || submitting}>{submitting ? '提交中…' : health?.model_mode === 'configured' ? '执行研究任务 →' : '检索原文证据 →'}</button><p className="compose-note">{health?.model_mode === 'configured' ? '使用后端配置的模型；引用校验通过仍需人工核对。' : '大模型已关闭。可检索原文，并从单篇论文直接核对 Adam β 参数。'}</p></div>
          <details className="task-compose demo-form">
            <summary>答辩演示 · 三条主线 + 一条底线</summary>
            <p className="compose-note">按钮只填问题，范围按提示勾选。每题都有一眼可查的判据，不需要看代码。</p>
            <div className="demo-list">
              <button onClick={() => { setTargetPaper(''); setQuestion('Transformer 和 BERT 各用了什么训练硬件、训练了多少步？'); }}>
                <strong>① 两篇齐：直接逐格取证</strong>
                <span>勾选 Transformer + BERT。预期 2–4 步，直接出对比表，不再有补库动作。</span>
              </button>
              <button onClick={() => { setTargetPaper('BERT'); setQuestion('Transformer 与 BERT 的训练硬件和训练步数有何不同？'); }}>
                <strong>② 缺一篇：它自己去补</strong>
                <span>只勾 Transformer，目标填 BERT。预期出现 arXiv 检索 → 下载入库 → 对比，步数明显多于①。</span>
              </button>
              <button onClick={() => { setTargetPaper(''); setQuestion('Transformer 自己说哪些事留给了未来工作？后来的 BERT 读过它吗，解决了其中哪一条？'); }}>
                <strong>③ 脉络：遗留问题与被引用</strong>
                <span>勾 Transformer + BERT。预期出现"追溯脉络"，引用结论来自 BERT 参考文献第 11 页原文，可点开核对。</span>
              </button>
              <button onClick={() => { setTargetPaper('QuantumVolumeNet'); setQuestion('Transformer 与 QuantumVolumeNet 的训练硬件有何不同？'); }}>
                <strong>④ 底线：查一个不存在的论文</strong>
                <span>任意勾选。预期明确回答检索不到，不出现任何具体数字。</span>
              </button>
            </div>
          </details>
          <details className="task-compose compare-form">
            <summary>补齐论文并对比</summary>
            <p className="compose-note">可勾选 2–4 篇直接对比。只勾选一篇时，系统会按 BERT、arXiv 编号或《完整标题》补齐目标论文。</p>
            {eligibleCount <= 1 && <>
              <label htmlFor="target-paper">目标论文（可选，优先使用此栏）</label>
              <input id="target-paper" value={targetPaper} onChange={e => setTargetPaper(e.target.value)} maxLength={240}/>
            </>}
            <div className="examples"><button onClick={() => {
              setTargetPaper('');
              setQuestion('BERT 继承了 Transformer Encoder 的什么，又改了什么？');
            }} disabled={eligibleCount > 1}>填入 BERT 架构示例</button>
              {eligibleCount >= 1 && eligibleCount <= 2 && <button onClick={() => {
                setTargetPaper('');
                setQuestion('Transformer Big 和 BERT Large 各用了什么设备，训练了多久？能据此判断哪个模型训练效率更高吗？');
              }}>填入训练实验示例</button>}
              {eligibleCount === 3 && <button onClick={() => setQuestion('比较 GPT-1、GPT-2、GPT-3 的参数量、上下文窗口和 LN 位置。')}>填入 GPT 三代示例</button>}
            </div>
            <button className="primary" onClick={() => void submit(true)}
              disabled={!health || eligibleCount < 1 || eligibleCount > 4 || question.trim().length < 2 || submitting}>
              {eligibleCount > 1 ? '比较所选论文 →' : '补齐并对比 →'}
            </button>
          </details>
          {tasks.length > 0 && <div className="task-history"><label htmlFor="history">任务记录</label><select id="history" value={taskId} onChange={e => setTaskId(e.target.value)}><option value="">选择已保存的任务</option>{tasks.map(t => <option key={t.id} value={t.id}>{t.question.slice(0,55)} · {t.status}</option>)}</select></div>}
          <div className="task-output" ref={taskOutput} aria-live="polite">{task ? <>
            <div className="output-title"><h3>执行记录</h3><span className={`state ${task.status}`}>{({queued:'排队中',running:'执行中',completed:'已完成',failed:'失败'} as Record<string,string>)[task.status]}</span></div>
            {/* 实时区放在事件列表之前：放后面会随着轨迹增长被推到视口外，
                用户看到的是历史事件在往下滚，反而看不到"现在正在做什么"。 */}
            {open && <div className="live-trace" role="status">
              {(() => {
                const seen = describeDelta(tokens);
                return <div className="live-head">
                  <span className="live-dot"/>
                  <span className="live-action">{seen.action
                    ? `正在${ACTION_LABEL[seen.action] ?? seen.action}${seen.query ? `：${seen.query}` : ''}`
                    : '模型正在判断下一步'}</span>
                  <span className="live-count">{tokens.length} 字符</span>
                </div>;
              })()}
              {live.length > 0 && <ol className="live-steps">{live.slice(-4).map((item,i) =>
                <li key={i}>{item.message}</li>)}</ol>}
              {!!tokens && <details className="live-raw"><summary>模型原始输出（边生成边显示）</summary>
                <pre>{tokens}</pre></details>}
            </div>}
            <ol className="timeline">{task.events.map((event,i) => <li key={i} data-agent={event.tool === 'agent' || event.step?.startsWith('act_') ? 'yes' : undefined}><strong>{event.tool === 'agent' ? '决策' : event.tool}</strong><span>{event.message}</span></li>)}</ol>
            {task.result?.trace && <details className="agent-trace" open>
              <summary>每步决策明细 · {task.result.trace.status === 'completed' ? (task.result.trace.origin === 'fallback' ? '已作答（证据兜底）' : '模型自主作答') : task.result.trace.status === 'no_answer' ? '明确未找到' : '预算耗尽'} · {task.result.trace.steps.length} 步</summary>
              <p className="result-note">每步的「为什么」由系统从上一步的工具返回推导，对照参数可核对；模型自述单列，仅作参考。</p>
              <ol className="timeline">{task.result.trace.steps.map(step => <li key={step.index} data-agent="yes">
                <strong>{step.index}. {step.trigger || step.action}</strong>
                {step.effect && <span className="step-effect">{step.effect}</span>}
                {step.reason && <span className="step-self">模型自述 · {step.reason}</span>}
                {step.degraded && <span className="inline-error">{step.degraded}</span>}
                <span className="result-note">{step.elapsed_ms}ms{step.args?.query ? ` · 检索「${step.args.query}」` : ''}{step.args?.section ? ` · 第 ${step.args.section} 节` : ''}</span>
              </li>)}</ol>
            </details>}
            {!!task.result?.guardrails?.length && <details className="guardrail-panel">
              <summary>本次任务触发 {task.result.guardrails.length} 次护栏检查</summary>
              <ul>{task.result.guardrails.map((item,i) => <li key={i}>
                <strong>{GUARDRAIL_LABEL[item.guardrail] ?? item.guardrail}</strong>
                {item.page ? ` · 第 ${item.page} 页` : ''}
                {item.reason ? ` — ${item.reason}` : ''}
                {item.patterns?.length ? `（命中 ${item.patterns.join('、')}）` : ''}
              </li>)}</ul>
              <p className="result-note">这些是代码层拦截，不是提示词自律：注入只打标不删证据，
                越权调用在执行前就被拦下，诚信边界只提示不拒答。</p>
            </details>}
            {task.result?.warnings.map((w,i) => <p className="warning" key={i}>{w}</p>)}
            {!!task.result?.claims.length && <><h3>有来源的结论</h3>{task.result.claims.map((claim,i) => {const items = claim.sources?.length ? claim.sources : [{source_id: claim.source_id, quote: claim.quote}]; return <article className="claim" key={i}><p>{claim.text}</p>{items.map((item, j) => {const source = task.result?.evidence.find(x => x.id === item.source_id); return <div key={j} className="claim-source">{item.quote && <blockquote>{item.quote}</blockquote>}{source && <button onClick={() => openEvidence(source)}>原文 · 第{source.page}页 ↗</button>}</div>;})}{claim.verified === false && <p className="result-note">{items.length && items[0].source_id ? '该结论为中文表述，未能逐词核对英文原文，请对照引句判断。' : '该结论未标明出处。'}</p>}</article>;})}</>}
            {task.result?.lineage && <LineageMap lineage={task.result.lineage} evidence={task.result.evidence} openEvidence={openEvidence}/>}
            {task.result?.lineage && !task.result?.comparison && <p><a href={`/api/tasks/${task.id}/report.md`}>下载脉络报告 · Markdown</a></p>}
            {task.result?.comparison ? <>
              <ComparisonTable table={task.result.comparison} evidence={task.result.evidence} openEvidence={openEvidence}/>
              <p><a href={`/api/tasks/${task.id}/report.md`}>下载研究报告 · Markdown</a></p>
            </> : task.result && task.result.mode !== 'error' && task.document_ids.length > 1 ? <>
              <div className="output-title"><h3>多文献证据对照</h3><span>{task.document_ids.length} 篇</span></div>
              <p className="result-note">各篇按关键词相关性排序。点击页码核对片段。</p>
              {task.document_ids.map(id => {
                const sources = task.result?.evidence.filter(source => source.document_id === id) ?? [];
                const filename = papers.find(p => p.id === id)?.filename ?? sources[0]?.filename ?? '已移除文献';
                return <section key={id}>
                  <div className="output-title"><h3>{filename}</h3><span>{sources.length} 条</span></div>
                  {sources.length ? <EvidenceCards sources={sources} openEvidence={openEvidence}/> : <p className="result-note">这篇文献未返回匹配片段。</p>}
                </section>;
              })}
            </> : !!task.result?.evidence.length && <>
              <div className="output-title"><h3>原文候选</h3><span>{task.result.evidence.length} 条</span></div>
              <p className="result-note">关键词相关性排序。点击页码核对片段。</p>
              <EvidenceCards sources={task.result.evidence} openEvidence={openEvidence}/>
            </>}
          </> : <div className="empty small task-empty"><span>◎</span><h3>让证据先行</h3><p>在左侧勾选已解析文献，再发起任务。<br/>执行步骤与来源将保存在这里。</p></div>}</div>
        </section>
      </div>}
      <footer>ResearchFlow / 从原文到证据，再到判断。<span>开发用公开替代数据集 · 不代表官方验收结果</span></footer>
    </main>
  </div>;
}

/**
 * 渲染异常兜底。
 *
 * 没有它的时候，任意一个组件抛错都会让整页白屏——演示时最糟的失败形态：
 * 用户看不出发生了什么，也点不了任何东西，只能刷新。官方 e3 明确写了
 * 「错误边界处理优雅」，所以这里至少要做到三件事：说清出了什么错、
 * 保留已经拿到的数据、给一个不刷新的恢复路径。
 */
class ErrorBoundary extends React.Component<{children: React.ReactNode}, {error?: Error}> {
  state: {error?: Error} = {};

  static getDerivedStateFromError(error: Error) {
    return {error};
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    // 控制台留一份完整栈，界面只给一句人话——把栈贴给用户等于没提示。
    console.error('界面渲染异常', error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return <div className="crash">
      <h2>这个界面出错了</h2>
      <p>已解析的文献和任务记录都还在。可以先重试这一屏，或刷新页面。</p>
      <pre>{this.state.error.message}</pre>
      <div>
        <button className="primary" onClick={() => this.setState({error: undefined})}>重试这一屏</button>
        <button onClick={() => window.location.reload()}>刷新页面</button>
      </div>
    </div>;
  }
}

createRoot(document.getElementById('root')!).render(
  <React.StrictMode><ErrorBoundary><App/></ErrorBoundary></React.StrictMode>);
