import { useEffect, useState } from 'react';
import { api } from './api';

/** 单篇论文的代码复现性。三句话原则：有就说有、没有就说没有、查不到就说查不到。 */
type Repo = {owner: string; repo: string; url: string; page: number; state: string;
  stars?: number; pushed_at?: string; description?: string; error?: string};
type Report = {verdict: 'official' | 'likely' | 'unverified' | 'promised' | 'silent';
  why: string; repos: Repo[]; network: boolean};

const TONE: Record<Report['verdict'],[string,string]> = {
  official: ['官方实现已核验', 'cited'], likely: ['疑似实现·归属未证实', 'unknown'],
  unverified: ['未联网核验', 'absent'], promised: ['仅承诺公开', 'partial'],
  silent: ['正文未提代码', 'absent'],
};

export function ReproNote({doc}: {doc: string}) {
  const [report, setReport] = useState<Report | null>(null);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    setReport(null);
    api<Report>(`/documents/${doc}/reproducibility`)
      .then(payload => { if (alive) setReport(payload); })
      .catch(() => { if (alive) setReport(null); });
    return () => { alive = false; };
  }, [doc]);

  if (!report) return null;
  const [label, tone] = TONE[report.verdict];
  // 第三方仓库（跑实验用的依赖）单独收起来：摆在"作者实现"旁边只会让人误以为都是它的代码。
  const own = report.repos.filter(repo => repo.state !== 'third_party');
  const third = report.repos.filter(repo => repo.state === 'third_party');
  return <div className="repro-note">
    <div className="repro-head">
      <span className={`cite-badge ${tone}`}>{label}</span>
      {own.map(repo => <a key={repo.url} href={repo.url} target="_blank" rel="noreferrer">
        {repo.owner}/{repo.repo}{typeof repo.stars === 'number' ? ` · ${repo.stars.toLocaleString()}★` : ''}</a>)}
      <button className="link-button" onClick={() => setOpen(!open)}>{open ? '收起' : '为什么'}</button>
    </div>
    {open && <div className="repro-detail">
      <p>{report.why}</p>
      {own.map(repo => <p key={repo.url}>
        {repo.state === 'official' ? '官方实现' : repo.state === 'likely' ? '疑似实现' : repo.state}：
        {repo.pushed_at ? ` 最后提交 ${repo.pushed_at.slice(0, 10)}` : ''}
        {repo.description ? ` · ${repo.description}` : ''}
        {repo.error ? ` · ${repo.error}` : ''}
        　论文第 {repo.page} 页
      </p>)}
      {!!third.length && <p className="result-note">正文还提到 {third.length} 个第三方仓库
        （{third.map(repo => `${repo.owner}/${repo.repo}`).join('、')}），它们是依赖或对照组，不是这篇的实现。</p>}
      {!report.network && <p className="result-note">本次没有访问 GitHub，只按正文判断。</p>}
    </div>}
  </div>;
}
