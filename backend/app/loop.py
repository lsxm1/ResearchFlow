"""最小决策循环：让模型自己选下一步做什么。

这是第一阶段的核心。和现有 `agent.py` 的根本区别：
- `agent.py`：代码判断 → 代码决定路径 → 模型只生成答案
- 本模块：模型看着工具返回的结果 → 自己决定下一步 → 代码只负责执行

判据（写进代码，方便答辩时指出）：
**工具返回的结果，必须影响模型下一步的选择。**
若把某一步的工具结果换掉，下一步动作应随之改变；不变则说明它没在看结果。

设计上的三条克制：
1. 工具返回值必须短（≤600 字/条），否则模型会被淹没，决策退化成"读全文"。
2. 循环硬上限（步数/耗时/重复动作），到限即停并标记为 budget_exhausted，
   绝不伪装成"未找到"。
3. 模型返回非 JSON 时用兜底提取，不因格式问题中断任务。
"""
import json
import logging
import re
import time
from dataclasses import dataclass, field

from . import guardrails, prompts, router

# 设备数量/训练步数校验来自省赛版本（qa_facts），重构时漏接了，这里接回来。
# 它们比临时写的正则可靠：能区分 '16 TPU chips' 与 '16 GPUs'、'8 块 GPU' 与 '八块 GPU'。
from .qa_facts import WORD_VALUES, hardware_quantities

MAX_STEPS = 6
MAX_SECONDS = 90
MAX_EVIDENCE_CHARS = 12000
TOOL_RESULT_CHARS = 600
MAX_REPLANS = 2

# 轨迹上面向人显示的动作名。工具名是给模型看的（英文、精确），
# 展示给评委看的是这些——"search_arxiv" 和"查 arXiv 补库"不是同一回事。
CALL_LABELS = {
    'search_evidence': '库内检索',
    'read_section': '读整节',
    'extract_table': '抽表格',
    'compare_papers': '逐字段对比',
    'search_arxiv': '查 arXiv',
    'trace_lineage': '追溯脉络',
    'lookup_metadata': '查学术元数据',
    'make_diagram': '画引用图',
    'finish': '作答',
    'synthesize': '系统兜底合成',
    'finalize': '预算收尾',
    'reuse': '重复调用',
}

log = logging.getLogger(__name__)

# 元回答：只描述"证据里有什么"，不复述事实本身。
# 这类答案形式上非空、实质没有信息，是最容易漏掉的一种空转。
META_ANSWER = re.compile(
    r'(?:evidence|passage|paper|source)\s+(?:explicitly\s+)?(?:names?|states?|mentions?|describes?|lists?|gives?|provides?|contains?)'
    r'|证据(?:中|里)?(?:明确)?(?:提到|给出|说明|列出|包含)', re.I)

# 校验"不含数字的断言"时要跳过的功能词。只跳纯功能词，
# 名词/动词/专有名词一律不跳——那些才是承载事实的部分。
STOPWORDS_EN = {
    'that', 'this', 'these', 'those', 'with', 'from', 'have', 'has', 'been', 'were', 'was',
    'which', 'their', 'there', 'then', 'than', 'them', 'they', 'will', 'would', 'could',
    'should', 'about', 'into', 'over', 'also', 'such', 'more', 'most', 'some', 'other',
    'using', 'used', 'uses', 'does', 'did', 'because', 'while', 'when', 'where', 'what',
    'according', 'reported', 'reports', 'stated', 'paper', 'papers', 'evidence',
    'author', 'authors', 'however', 'therefore', 'based', 'both', 'each', 'only', 'same',
}

# 元回答里的套话词：出现这些词不算"写到了事实"
META_VOCAB = {    'evidence', 'states', 'stated', 'names', 'named', 'mentions', 'mentioned', 'describes',
    'described', 'lists', 'listed', 'gives', 'given', 'provides', 'provided', 'contains',
    'explicitly', 'techniques', 'technique', 'details', 'information', 'answer', 'question',
    'paper', 'source', 'passage', 'reports', 'reported', 'according', 'based', 'above',
    'shows', 'shown', 'indicates', 'specified', 'available',
}


# 中文断言：规则裁判只能核对"术语是否出现在原文里"，逐词语义比对做不到
# （证据是英文原文，中文译文本来就不会逐词对应）。所以这里不假装能核，
# 只负责：① 无出处的结论一律拒；② 英文术语必须能在引用原文里找到；
# ③ 其余标为未核验，让出口如实显示，而不是当成已核实。
CJK = re.compile(r'[\u4e00-\u9fff]')
# 跨语言能核对的东西是"专名"：全大写缩写（BERT/TPU）、混合大写（PaLM）、型号（P100）。
# 不能把标题里的普通词也算进来——真实跑一次就撞上了：
# 答案写"论文（Attention Is All You Need）"，You/Need 被当成术语，
# 而它们不在引用的正文段落里，正确的答案被连拒三次。
TERM = re.compile(r'\b(?:[A-Z]{2,}[0-9-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9-]*|[A-Z][0-9]{2,})\b')


def has_cjk(text: str) -> bool:
    return bool(CJK.search(text or ''))


@dataclass
class Decision:
    action: str
    args: dict
    reason: str
    raw: str = ''


@dataclass
class Step:
    index: int
    action: str
    args: dict
    reason: str
    result_digest: str
    elapsed_ms: int
    degraded: str | None = None
    # 为什么走这一步、这一步带来了什么变化。
    # 由代码从上一步的工具返回与本步参数机械比对得出，**不是模型自述**。
    # 答辩时要能指着说"这行不是我写好的"——模型自述的理由可能是空话，
    # 而"上一步返回了 1810.04805、本步就去下载它"是可核对的因果关系。
    trigger: str = ''
    effect: str = ''


@dataclass
class Run:
    answer: str = ''
    steps: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    status: str = 'running'   # completed | no_answer | budget_exhausted | failed
    limitation: str = ''
    queries: list = field(default_factory=list)
    feedback: str = ''
    audit: list = field(default_factory=list)   # critic 的判定记录，答辩用
    # 标记答案来源：agent=模型自主完成，fallback=代码用证据兜底合成。
    # 二者不能混为一谈——前者才代表 Agent 能力，后者只是保底不崩。
    origin: str = 'agent'
    # 最终答案采用的证据引用，由 critic 裁决后写入。
    # 不能从 steps[-1].args 读：critic 更正引用时改的是它的副本，
    # 轨迹里存的是模型原始 args。实测"P1 应改为 P2"只改在裁判内部，
    # 出口仍按 P1 跳转，用户点开是另一篇论文。
    refs: list = field(default_factory=list)
    # compare_papers 的结构化产物（papers/rows/findings）。
    # 自然语言答案之外，对比表、单元格高亮、报告下载都要它——
    # 只把结果压成一段文字，等于把已有的逐格取证能力丢在出口上。
    comparison: dict | None = None
    # trace_lineage 的产物（开放问题原句、引用关系、库外候选）。
    # 与 comparison 同理：这是可核对的脉络，不该只活在给模型看的那段文字里。
    lineage: dict | None = None
    # 通过校验但未能逐词核对的结论（中文断言对照英文原文）。出口要如实标注，
    # 不能把"没核"显示成"已核"。
    unverified: bool = False
    # 本次任务触发过的护栏记录（注入、越权、诚信边界）。出口据此给用户一句提醒，
    # 也让答辩时能指着 trace 说"这条边界是代码挡的，不是模型自觉"。
    guardrails: list = field(default_factory=list)


def parse_decision(raw: str) -> Decision:
    """模型常返回带解释的 JSON、代码块，或输出被截断的 JSON，这里逐级兜底。

    实测 DeepSeek 偶尔会在 args 里写一半就断掉（如 `"document_ids":` 后无值），
    直接 json.loads 会抛 Extra data / Expecting value。这种情况应退化为
    "只保留能解析出的顶层字段"，而不是让整个任务失败。
    """
    text = (raw or '').strip()
    if text.startswith('```'):
        text = text.partition('\n')[2].rsplit('```', 1)[0]
    if not text.lstrip().startswith('{'):
        start, end = text.find('{'), text.rfind('}')
        if start < 0 or end <= start:
            raise ValueError('模型没有返回 JSON')
        text = text[start:end + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = _salvage(text)
    if not isinstance(data, dict):
        raise ValueError('模型没有返回 JSON 对象')
    # 模型偶尔直接回 {"answer": "...", "refs": [...]} 而不带 action。
    # 这其实是想收尾，硬判失败会把正确答案丢掉（实测跨论文题因此失败两次）。
    if 'action' not in data and ('answer' in data or 'found' in data):
        data['action'] = 'finish'
    if 'action' not in data:
        raise ValueError('缺少 action 字段')
    args = data.get('args') or {}
    if not isinstance(args, dict):
        args = {}
    # 顶层直接给了 answer/refs/found 时，搬进 args，否则 critic 会当成空答案。
    for key in ('answer', 'refs', 'found', 'why'):
        if key in data and key not in args:
            args[key] = data[key]
    # 模型偶尔把决策字段混进 args（实测："fetch_id" 里塞了 action/reason）。
    # 保留会原样传给工具，轨迹里出现看不出意义的键；这里清掉，工具只收真实参数。
    for key in ('action', 'reason', 'thinking'):
        args.pop(key, None)
    return Decision(action=str(data['action']).strip(),
                    args=args,
                    reason=str(data.get('reason') or data.get('thinking') or '')[:80],
                    raw=raw)


def _salvage(text: str) -> dict:
    """从残缺 JSON 里救出 action / reason 和能完整解析的 args 字段。"""
    data: dict = {}
    action = re.search(r'"action"\s*:\s*"([^"]+)"', text)
    if not action:
        raise ValueError('JSON 残缺且找不到 action')
    data['action'] = action.group(1)
    reason = re.search(r'"(?:reason|thinking)"\s*:\s*"([^"]*)"', text)
    if reason:
        data['reason'] = reason.group(1)
    args_block = re.search(r'"args"\s*:\s*\{(.*)', text, re.S)
    args: dict = {}
    if args_block:
        body = args_block.group(1)
        # 只取完整成对的 "key": "value" 或 "key": 数字，残缺的尾字段直接丢弃
        for skey, sval, nkey, nval in re.findall(
                r'"(\w+)"\s*:\s*"([^"]*)"|"(\w+)"\s*:\s*(-?\d+(?:\.\d+)?)', body):
            if skey:
                args[skey] = sval
            else:
                args[nkey] = float(nval) if '.' in nval else int(nval)
    data['args'] = args
    return data


# ---------------------------------------------------------------------------
# 中英检索词映射：模型/用户的题面常是中文，证据却是英文原文。
# 第四轮复审实测：中文问"BERT 的训练步数"时，只按英文单词切题面一个锚词都抽不到，
# 于是 best_sentence 只会挑"含数字的句子"（常常是 50% / 15% 这类阈值），
# trim 的锚词为空，证据按原顺序截断——"1,000,000 steps"和"300,000 steps"
# 恰好都在截断线之后，模型最终回答"BERT 未报告训练步数"。
# 这里建立中文概念 → 英文原文词汇的映射，题面按它展开成英文锚词。
# ---------------------------------------------------------------------------
CJK_CONCEPTS = (
    ('参数', 'parameter parameters params model size'),
    ('步数', 'steps step iterations updates epoch epochs'),
    ('迭代', 'iterations updates steps'),
    ('轮数', 'epochs epoch'),
    ('训练', 'training trained train pre-training pretrain'),
    ('硬件', 'hardware gpu tpu gpus tpus accelerator'),
    ('设备', 'hardware devices gpu tpu gpus tpus'),
    ('芯片', 'chip chips tpu gpu'),
    ('显卡', 'gpu gpus'),
    ('时长', 'time took hours days duration wall-clock'),
    ('耗时', 'time took hours days duration'),
    ('时间', 'time took hours days duration'),
    ('小时', 'hours hour'),
    ('天', 'days day'),
    ('分钟', 'minutes minute'),
    ('层数', 'layers layer'),
    ('层', 'layers layer'),
    ('头', 'heads head attention'),
    ('维度', 'dimension hidden size'),
    ('隐藏', 'hidden size'),
    ('序列', 'sequence sequences length'),
    ('长度', 'length sequence'),
    ('上下文', 'context window length'),
    ('窗口', 'window context'),
    ('批量', 'batch size'),
    ('数据', 'dataset data corpus'),
    ('语料', 'corpus words'),
    ('词', 'tokens words'),
    ('字', 'tokens'),
    ('优化器', 'optimizer adam'),
    ('学习率', 'learning rate'),
    ('损失', 'loss'),
    ('目标', 'objective loss'),
    ('结构', 'architecture layers encoder decoder'),
    ('架构', 'architecture encoder decoder'),
    ('编码', 'encoder'),
    ('解码', 'decoder'),
    ('注意力', 'attention'),
    ('归一化', 'normalization layer norm'),
    ('精度', 'accuracy metric glue squad'),
    ('指标', 'metric accuracy glue squad'),
    ('准确率', 'accuracy metric'),
    ('最大', 'largest maximum max'),
    ('最小', 'smallest minimum min'),
    ('模型', 'model models'),
    ('规模', 'size parameter'),
    ('版本', 'version variant size'),
    ('加速', 'speedup accelerate'),
    ('显存', 'memory'),
    ('能耗', 'energy power electricity'),
    ('耗电', 'electricity power energy consumption'),
    ('复现', 'reproduce reproduction'),
    ('代码', 'code github repository'),
    ('基线', 'baseline'),
)

# 题面里的型号/变体词（中英混排也常见）与英文等价的检索词
CJK_VARIANT_WORDS = {
    '基础': 'base', '小': 'small', '中': 'medium', '大': 'large', '最大': 'largest', '超大': 'xlarge',
}

_CN_VARIANT_HINTS = (
    ('base', ('base', '基础')),
    ('big', ('big',)),
    ('large', ('large',)),
    ('small', ('small', '小')),
)


def anchor_terms(question: str) -> list[str]:
    """从（可能中英混排的）题面里抽取英文锚词，供 best_sentence / trim 打分。

    英文题：直接取 >=3 字母的词；中文题：按中英检索词映射展开，
    并在题面出现型号区分时补上 base/big/large/small（证据原文里变体词是锚定的）。
    返回去重后的词表，小写。
    """
    q = question or ''
    words: list[str] = []
    for w in re.findall(r'[A-Za-z]{3,}', q):
        low = w.lower()
        if low not in words:
            words.append(low)
    if not has_cjk(q):
        return words
    for zh, en in CJK_CONCEPTS:
        if zh in q:
            for w in en.split():
                if w not in words:
                    words.append(w)
    for zh, en in CJK_VARIANT_WORDS.items():
        if zh in q and en not in words:
            words.append(en)
    # 题面里明确要求区分型号时，把几个常见变体词一并当作锚词
    if any(k in q.lower() for k in ('区分', 'variant', 'size', '版本', '档位')) or re.search(
            r'(?<![A-Za-z])(base|big|large|small)(?![A-Za-z])', q.lower()):
        for v, _zh in _CN_VARIANT_HINTS:
            if v not in words:
                words.append(v)
    return words


def trim(text: str, limit: int = TOOL_RESULT_CHARS, anchor: str = '') -> str:
    """截断工具返回，但不要砍掉关键句。

    实测教训：BERT 的硬件句在一条 1021 字符的块里、位于第 600 字符之后，
    直接截前 600 会把唯一的证据砍掉，模型于是反复检索、最终误判"没有"。

    策略（按优先级）：
    1. 优先保留"含数字或全大写缩写"的句子（硬件数量、参数量、型号大多如此）
    2. 其次保留问题关键词所在的句窗（中问题按中英检索词映射展开成英文锚词）
    3. 都不命中才按前 N 字符截

    第四轮复审实测：旧实现 `break` 在放不下的候选句上——按分数排序后，
    一条很长的最高分句会把后面所有句都挡在门外。改为跳过放不下的、继续
    装下还能装的关键句（得分高的先装），并保留开头 ≥1/3 的原文上下文。
    """
    text = ' '.join((text or '').split())
    if len(text) <= limit:
        return text
    # 关键句：含数字 + 单位，或含全大写缩写（TPU/GPU/P100），或含关键词 hardware/parameters 等
    # 切句：只看句末标点（. ! ? ;）。不能要求后面是大写字母——"Background material
    # with no figures at all. The model…" 与 "…all. Background…" 在 PDF 文本里
    # 常是数字开头的句子（"16 TPU chips"、"3.5 days"、"8 NVIDIA P100 GPUs"），
    # 旧正则要求 lookahead 是大写/数字，遇到". Background"（大写 B 前面有空格没问题）
    # 但 ". background" 或 "…at all. 8 NVIDIA" 这种数字开头的句子会被误并成一句。
    sentences = [s for s in re.split(r'(?<=[.!?;])\s+', text) if s]
    if len(sentences) <= 1:
        sentences = [s for s in re.split(r'(?<=[.;:!?])\s+', text) if s]
    anchor_words = anchor_terms(anchor)
    scored = []
    for position, sentence in enumerate(sentences):
        score = 0.0
        if re.search(r'\b\d[\d,]*(?:\.\d+)?\b', sentence):
            score += 2
        if re.search(r'\b[A-Z]{2,}\d*\b', sentence):
            score += 2
        lowered = sentence.lower()
        hits = sum(1 for word in anchor_words if word in lowered)
        score += min(hits, 6) * 1.0
        if score:
            # 同分时靠前的句子优先（原文上下文更连贯）
            scored.append((score, -position, sentence))
    if scored:
        scored.sort(key=lambda item: (-item[0], -item[1]))
        # 开头一小段原文保证上下文，再按分数从高到低追加关键句；放不下的跳过，
        # 继续看后面更短的候选句（旧实现 break，一条长句会把其余关键句全挡掉）
        head = text[:limit // 3]
        picked = head
        for _score, _neg, sentence in scored:
            if sentence in picked:
                continue
            piece = sentence if len(picked) + len(sentence) + 1 <= limit else None
            if piece is None:
                # 只截取句子的开头部分（从句首到预算用完），至少保留 60 字符
                room = limit - len(picked) - 1
                if room >= 60:
                    piece = sentence[:room]
            if piece is None:
                continue
            picked += ' ' + piece
            if len(picked) >= limit:
                break
        if len(picked) >= limit // 2:
            return picked.strip()
    return text[:limit] + '…'


# 带单位的数量和裸数字都要认。比对时只比"数值本身"，不比单位——
# 中文说"10 万步"、英文写"100,000 steps"，单位形式不同但数值相同，不该判为幻觉。
# 词边界必不可少，否则 1000000 会被切成 100 / 1000 碎片，产生误报。
# 数值抽取的三个坑（都实测踩过）：
# 1. 'GPT-2' 里的 2 不是事实数字 → 前面不能是字母或连字符
# 2. '2 model' 里的 M 不是"百万"单位 → 单位必须紧贴数字，中间不能有空格
# 3. '1,000,000' 不能切成 '1' 和 '000' → 千分位优先匹配
NUMBER = re.compile(
    r'(?<![\dA-Za-z\-_.])'
    # 科学计数法优先：'1e-4' 是学习率最常见的写法，不单独识别会整个漏掉
    r'(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)'
    # 后面必须是真正的分隔（空白/标点/结尾/汉字），不能是 '.' 或数字。
    # 单位两处分支（金额/倍率/百分比）：
    # ① 字母倍率紧跟数字且后面不能再接字母：否则 "5040 minutes" 的 m 被当 million
    #    （5,040,000,000）、"16 machines"→16,000,000、"256 batches"→256,000,000,000。
    # ② 中文量级（万/亿）可隔空格（"30 万步"）。百分号只是一段，不做倍率。
    # ③ 没有单位时要求后面是分隔符。
    r'(?:\s*(billion|million|thousand|k|m|b)(?![A-Za-z])'
    r'|\s*(万|亿)'
    r'|\s*%'
    r'|(?=\s|$|[.。]|[-–—,;:)\]）】，；：、（【]|[\u4e00-\u9fff]|=))', re.I)

# 下标不是数值：β1、β2、P100 里的数字说的是"哪个"，不是"多少"。
# 不排除会把 'β1 = 0.9' 拆出孤立的 '1'，让正确答案因"1 不在原文"被判编造（实测）。
# 第六轮复审：β₂（下标是 Unicode 上标数字 "₂" 等）同样要吃掉，
# 否则 "β₂ = 0.98" 里的 ₂ 会被当成数字 2，正确草稿被拒（"2 不在原文"）。
SUBSCRIPT = re.compile(r'[βγαλθμσφ]\s*[₀₁₂₃₄₅₆₇₈₉\d]+')

# 第七轮复审：`10–20 epochs`（en dash 区间）曾被当成 1e-20。en dash/连字符按区间处理，不参与负指数；
# 明确是负指数的写法只剩两种：U+2212 减号（−）后跟数字，或 Unicode 上标（10⁻⁹ / 10⁻⁴）。
_SCI_POW = re.compile(
    r'(?<![\d.])10(?:[⁻⁺]\s*[⁰¹²³⁴⁵⁶⁷⁸⁹]+|⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\s*[−]\s*\d{1,2})')
_SUPERSCRIPT = str.maketrans({'⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5',
                              '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9', '⁻': '-', '⁺': '+',
                              '−': '-', '‐': '-', '‑': '-'})


def _normalize_sci(text: str) -> str:
    """把 10⁻⁹ / 10−9 这类写法换成 `1e-9`，让数字抽取器把它当成**一个数**。

    第六轮复审：上一版直接删掉表达式，导致 ε=10⁻⁴（错误）也放行。
    写法上只认「10 后紧跟显式符号 + 1~2 位指数」或「10 后紧跟一串上标」：
    不会误伤 "10-20" 这种区间（数字间是 ASCII 连字符，不在此列）。
    """
    def repl(match):
        raw = match.group(0)
        rest = raw[2:]      # 去掉前导 "10"
        # "10" 后面全是上标：10⁻⁹ / 10⁹
        if rest and all(ch in '⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺' for ch in rest):
            return '1e' + rest.translate(_SUPERSCRIPT)
        rest = rest.translate(_SUPERSCRIPT).strip()
        rest = rest.lstrip('−–‐‑').lstrip('-') or rest
        sign = '-' if ('−' in raw or '–' in raw or '‐' in raw or '‑' in raw or raw[2:].lstrip()[:1] in '−–‐‑') else ''
        digits = ''.join(ch for ch in rest if ch.isdigit())
        return f'1e{sign}{digits}' if digits else match.group(0)
    return _SCI_POW.sub(repl, text or '')


def numbers_in(text: str) -> set[str]:
    """抽出数值本身（去掉千分位、单位、空格）。

    '100,000 steps' 与 '100000步' 都应得到 '100000'；
    '300k' 应得到 '300000'，与 '300,000' 相等，避免单位写法差异造成误报。
    注意先剔除 P1/D2 这类引用编号：它们不是事实，参与比对会把正确结论判成幻觉。
    """
    # 引用编号 P1..P99（含 P10+ 两位）不是事实数字；三位以上跳过，因为有 P100 GPU 型号。
    text = re.sub(r'\b[PD]\d{1,2}\b', ' ', text or '')
    # 纠错题的否定复述（"10⁻⁹（不是 10⁻⁴）" / "10⁻⁹，而非 ε = 10⁻⁴"）：
    # 括号里的"不是 X"与"而非 X"是题设里被否定的值，不是答案主张的事实数值。
    # 第七轮复审：模型答对 ε=10⁻⁹ 却在括号里复述了 10⁻⁴，整个正确答案被裁判打回三次。
    # 只剔除**否定短语里**的数值；"10⁻⁴（不是 10⁻⁹）"（否定了正确值）仍会因 10⁻⁴ 裸奔被拒。
    text = re.sub(r'[（(]\s*(?:不是|并非|非|而不是|而非|而不是|并非为|不为|not|rather\s+than)\s*[^）)]*[）)]',
                  ' ', text)
    # 否定复述的第二种写法（"10⁻⁹，而非 ε = 10⁻⁴"）：只吃否定连接词后面**到下一个逗号/句号为止**的
    # 那一小段（"不是 300 万步，而是 100 万步" 里要保住"而是 100 万步"）。
    text = re.sub(r'(?:而不是|而非|不是|并非|rather\s+than)\s*[^，,。；;\n]*', ' ', text)
    # 千分位先合并成一个数：中文答案常写 "100,000步"（逗号后紧跟汉字），
    # 而 NUMBER 的右边界只认空白/标点，会把 100,000 拆成 100 和 000。
    # 实测：正确答案"base 模型 100,000 步"被判成"数值 100 不在原文中"。
    for _ in range(2):   # 百万级有两次逗号，扫一遍会漏
        text = re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', text)
    # 列表序号 '1)' '2.' '(3)' '（3）' 不是事实数值。不剔掉会把"两项技术"这种正确回答判成编造。
    # 实测：答案写"两件事：(1) 扩展模态；(2) 研究局部注意力"，裁判抽到 1、2，
    # 在原文里当然找不到，正确结论被连拒三次。
    # 括号编号单独处理：左括号前可能是中文冒号/汉字，靠前导字符判断必漏。
    text = re.sub(r'[（(]\s*\d{1,3}\s*[)）]', ' ', text)
    # 注意 '1.5' 的小数点不能当序号：'.' 后面必须紧跟空白才算。
    # 前导字符要含全角标点，否则"（1）"前的"："不匹配。
    text = re.sub(r'(?:(?<=^)|(?<=[\s,;:，；：、]))\d{1,2}(?:\)|\.(?=\s))', ' ', text)
    # 科学计数法先归一成 "1e-9" 再处理下标/型号：否则同一句里 "ϵ = 10−9" 的 9
    # 会被 β1 的下标规则当成下标连带吃掉（实测 "β1 = 0.9, β2 = 0.98 and ϵ = 10−9"
    # 抽不出 10⁻⁹）。
    text = _normalize_sci(text or '')
    # 下标编号（β1、β2、ε1）不是"多少"，是"哪一个"。先剔除再抽数值。
    text = SUBSCRIPT.sub(' ', text)
    # P100 / A100 / V100 里的数字是型号，不是数量。只在前后都没有字母时才算数值。
    text = re.sub(r'\b[PVAH]\d{3,4}\b', ' ', text)
    # 指数（2^11）、型号后缀（T5-11B / GPT-3 / RoBERTa-large）不是数量。
    # 实测：T5 题答案 "T5-11B ... 2^11 sequences ... 1 trillion tokens" 里，
    # 2^11 的 11 与 T5-11B 的 11 被当成事实数字，裁判判"11 不在引用原文中"，
    # 正确答案被打回三次。指数整段去掉，字母-数字混写的型号整段去掉。
    text = re.sub(r'\d+\s*\^\s*\d+', ' ', text)
    # （科学计数法已在函数开头归一成 1e-9，见 _normalize_sci 与第六轮复审说明）
    text = re.sub(r'\b[A-Za-z][A-Za-z0-9]*-\d+[A-Za-z][A-Za-z0-9]*\b', ' ', text)
    text = re.sub(r'\b[A-Za-z]+-\d+\b', ' ', text)
    # 表格/图表引用编号 "Table 1"、"Figure 3"、"Sec. 2.1" 不是事实数值。
    # 实测：答案末尾 "(Table 1, page 5)" 里的 1 被抽出，裁判按 "12 layers" 判它
    # 属于 layers、答案却写着 params → 正确回答被打回四次。
    # 只去掉紧跟引用词的编号（表/图/节/式/章/节号 + 数字），不动 "Table 3 shows 65M" 里的数字。
    text = re.sub(r'\b(?:table|figure|fig\.?|section|sec\.?|appendix|equation|eq\.?|chapter)\s+\d+[a-z]?\b',
                  ' ', text, flags=re.I)
    # 第四轮复审（M2 实测）：页码 "(page 6, page 14)"、节号 "(Section 3.1)"、公式编号
    # "Equation (3)" 与前面那些一样只是定位，不是事实数值。旧实现只去掉了 Table/Figure/
    # Section + 数字，没去掉 page 14 / Section 3.1（点号把它拆成了 3 和 1）——
    # 模型答对 V100 与 4,096 却被"16/14/6 不在引用的原文中"连拒三次。
    # 页/节的复合编号要先吃掉（3.1 的 1 也要在内），再吃掉单独的页码/节号。
    text = re.sub(r'\b(?:section|sec\.?|appendix|chapter)\s+\d+(?:\.\d+)*[a-z]?\b', ' ', text, flags=re.I)
    text = re.sub(r'\bpages?\s+\d+(?:\s*[-–,]\s*\d+)*(?:\s+and\s+\d+)?\b', ' ', text, flags=re.I)
    text = re.sub(r'\b(?:pp\.?)\s*\d+(?:\s*[-–]\s*\d+)?\b', ' ', text, flags=re.I)
    # 中文答案里的"第 6 页 / 第 14、15 页 / 第 3.6 节"
    # 节号可以带点号（第 3.1 节），页号是整数：两种分开吃，复合节号里的 1 也要去掉。
    # 第七轮复审："第7页5.2节"（无空格连写）时，先替换节号再替换页号才会留下 5.2——
    # 所以先把"第 N 页"吃掉，再吃"第 x.y 节"。
    text = re.sub(r'第\s*\d+(?:\s*[-–、,，]\s*\d+)*\s*[页章]', ' ', text)
    text = re.sub(r'第\s*\d+(?:\.\d+)*\s*节', ' ', text)
    # 省略“第”的层级节号。保留普通小数及“节点”等计量词前的数字。
    text = re.sub(r'(?<![\w.])\d+(?:\.\d+)+\s*节(?!点|能|拍)', ' ', text)
    # 方括号引用编号 "[20]"（原文里的参考文献上标）与 (Smith et al., 2020) 里的年份
    # 不是事实数值。第六轮复审实测：真实原文 "Adam optimizer [20] with β1 = 0.9, β2 = 0.98
    # and ϵ = 10⁻⁹" 抽出的 20 既不是答案里的事实数字，也把 10⁻⁹ 的对齐搅乱。
    text = re.sub(r'\[\s*\d{1,3}(?:\s*[-–,，]\s*\d{1,3})*\s*\]', ' ', text)
    out = set()
    for match in NUMBER.finditer(text or ''):
        digits = (match.group(1) or '').replace(',', '')
        suffix = (match.group(2) or match.group(3) or '').strip().lower()
        multiplier = {'k': 1000, 'thousand': 1000, '万': 10 ** 4, 'm': 10 ** 6, 'million': 10 ** 6,
                      'b': 10 ** 9, 'billion': 10 ** 9, '亿': 10 ** 8}.get(suffix)
        try:
            value = float(digits)
        except ValueError:
            continue
        if multiplier:
            value *= multiplier
        out.add(str(int(value)) if value == int(value) else str(value))
    # 英文数字词（eight / twelve）与阿拉伯数字是同一个事实。
    # 不转换的话，"8 块 GPU" 的中文答案配 "eight P100 GPUs" 的英文原文会被判成数值不在原文中（实测误拒）。
    # 只收 3 以上：one/two 在英文里太常作泛指（"one of the models"、"two ways"），
    # 当成数值会制造假匹配。
    for word, word_value in WORD_VALUES.items():
        if word_value < 3:
            continue
        if re.search(rf'\b{word}\b', text, re.I):
            out.add(str(int(word_value)))
    return out


# ---------------------------------------------------------------------------
# 归属核验：数字在原文里 ≠ 这个数字在原文里说的是你说的那个对象。
#
# 外部评审直接调用裁判构造的三组反例（旧实现全部放行）：
#   1. 证据同时有 "BERT-base has 110M parameters. BERT-large has 340M parameters."
#      答案写 "BERT-base has 340M parameters." —— 两个数字都在原文里，归属错了；
#   2. 两段证据分别是 base=110M、large=340M，答案把两者对调 —— 同样放行；
#   3. 原文 "1,000,000 steps" 写成 "1,000,000 epochs" —— 只比了数字，没比指标。
#
# 判据只在"原文明确把该数值绑定到别的指标/别的变体"时拒绝；原文没写变体或
# 指标时不拦（宁可漏，不误杀正确回答）。词表只收高频、无歧义的几类。
# ---------------------------------------------------------------------------
# 第四轮复审：指标字典只有英文，中文答案"BERT-base 有 340M 参数"里的「参数」
# 被归成 __any__，原文是 params，归属校验无从比较 → 错答案被放行。
# 中文词补进同一本字典，别名并到同一类：参数量/参数 → params，步数/训练步/迭代 → steps，
# 轮/轮数/epoch → epochs，层/层数 → layers，头/注意力头 → heads，词元/标记 → tokens。
# 注意放词顺序与长度：先长词后短词用正则的交替顺序保证（"训练步数"先于"步数"）。
_METRIC_PATTERNS = (
    ('params', re.compile(r'\b(?:parameters?|params?)\b|参数量?|参数个数', re.I)),
    ('steps', re.compile(r'\b(?:steps?|iterations?|updates?)\b|训练步数?|步数|迭代次数', re.I)),
    ('epochs', re.compile(r'\bepochs?\b|训练轮数?|轮数|\bepoch\b', re.I)),
    ('layers', re.compile(r'\blayers?\b|层数|编码器层|解码器层', re.I)),
    ('heads', re.compile(r'\bheads?\b|注意力头|头数', re.I)),
    ('tokens', re.compile(r'\btokens?\b|词元|标记数', re.I)),
)

# 数值抽取（供指标/变体绑定用）：ASCII 数字 + 可选英文倍率或中文量级。
# 与 numbers_in 的 NUMBER 不同，这里只要"数 + 量级"，不带右边界约束——
# "340M 参数" 的 "参数" 紧贴 M，NUMBER 的 lookahead 会吃掉 M 后面的汉字，这里要能读出 340000000。
# 单字母倍率（M/k/B）必须紧跟数字、后面不能再接字母（"1M steps" 可以，"5040 minutes"
# 的 m 不能当 million）；整词 billion/million/thousand 允许一个空格（"1.5 million"）。
# 千分位写法（"1,000,000 steps"）在 _bind_values 里再按逗号剔除单字母倍率。
_BIND_NUMBER = re.compile(
    r'(?<![A-Za-z0-9_.\-])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)'
    r'(?:\s*(billion|million|thousand)(?![A-Za-z])|\s*(k|m|b)(?![A-Za-z])'
    r'|(?=[^\dA-Za-z]|$))'
    r'(?:\s*(万|亿))?', re.I)
_BIND_SCALE = {'billion': 1e9, 'b': 1e9, 'million': 1e6, 'm': 1e6, 'thousand': 1e3, 'k': 1e3,
               '万': 1e4, '亿': 1e8}


_PAREN_SPAN = re.compile(r'\([^()]{0,80}\)')
_PCT_AFTER = re.compile(r'\s*(?:%|percent(?:age)?\b|％)', re.I)
_ORDINAL_AFTER = re.compile(r'\s*(?:\)|\)|th\b|st\b|nd\b|rd\b|号|名|个|项|款|章|节|表|图)')
_ORDINAL_BEFORE = re.compile(r'(?:第|#|No\.?|top)\s*$', re.I)


def _bind_values(text: str) -> list[dict]:
    """抽出文本里带量级的数值 [(value, start, end, metric)]，每个数绑定**最近的**指标词。

    旧实现 _raw_variant_values 用「±40 字符窗口内存在的所有指标按字母序取第一个」，
    实测 "BERT-base was trained for 1M steps and has 110M parameters." 被映射成
    (base, params)=1M（steps 与 params 都在窗口里，alphabetical 第一个是 params）。
    现在改为：对每个数值，在全部指标出现位置里找**最近**的一个（左指标右边界的
    距离与右指标左边界的距离取小；同距离取右侧），再交给变体绑定。

    另有几类"不是事实数值"的 token 要排除，否则它们会被最近指标误认成参数
    （第四轮实测："BERTBASE (L=12, …, Total Parameters=110M)" 里的 12/768/16
    全部被绑到最近的 params，把 base 的 110M 覆盖成 340M 或把 base 绑成 large）：
    - 括号里的 L=12 / H=768 / A=12 这类模型规格（它们属于 layers/heads 概念，不进本表）；
    - 百分数（50%）、序号（第 3 名 / 12th / "12、"）、表格与图号。
    指标类比较只对带量级单位的数做，"12 layers" 不进指标比对（它由 naked 与 A 段管）。
    """
    text = _normalize_variant_text(text or '').replace('\n', ' ').replace('/n', ' ')
    markers: list[tuple[int, int, str]] = []   # (start, end, metric)
    for name, pattern in _METRIC_PATTERNS:
        for m in pattern.finditer(text):
            markers.append((m.start(), m.end(), name))
    out = []
    for m in _BIND_NUMBER.finditer(text):
        digits = m.group(1).replace(',', '')
        suffix = ((m.group(2) or m.group(3)) or '').lower()
        cn = m.group(4) or ''
        unit_scale = _BIND_SCALE.get(suffix, 1)
        cn_scale = _BIND_SCALE.get(cn, 1)
        scale = unit_scale * cn_scale
        try:
            value = float(digits) * scale
        except ValueError:
            continue
        has_unit = bool(suffix or cn)
        if not has_unit:
            # 括号里的规格定义（L=12, H=768, A=12）是模型结构，不是事实数值。
            # 只排除"括号内 L=12"这种写法；"BERTBASE (… 110M)" 的 110M 带单位，不受影响。
            before = text[:m.start()]
            opens = [i for i in (before.rfind('('), before.rfind('（')) if i >= 0]
            close_before = max(before.rfind(')'), before.rfind('）'))
            if opens and max(opens) > close_before:
                inside = before[max(opens):]
                if re.search(r'(?:^|[,;\s])[A-Za-z]\s*=\s*$', inside):
                    continue
            if _PCT_AFTER.match(text[m.end():]) or _ORDINAL_BEFORE.search(before):
                continue
            if re.match(r'\s*(?:th|st|nd|rd)\b', text[m.end():], re.I):
                continue
        # 最近的指标词
        metric = ''
        best = None
        for start, end, name in markers:
            if end <= m.start():
                dist = m.start() - end
            elif start >= m.end():
                dist = start - m.end()
            else:
                dist = 0
            # 同距离优先右侧（"1M steps" 里 steps 在右边）
            key = (dist, 0 if start >= m.end() else 1)
            if best is None or key < best[0]:
                best = (key, name)
        if best is not None and best[0][0] <= 80:
            metric = best[1]
        # adjacent：紧跟在数后面的指标词（"1,000,000 steps" / ""1,000,000 个 epoch""）。
        # 数字与词之间允许空白与中文量词（个/次/步…），但不允许先出现别的词——
        # "1,000,000 words over 40 epochs" 的指标是 epochs，不是 steps。
        adjacent = ''
        tail = text[m.end():m.end() + 24]
        stripped = re.sub(r'^[\s=×]*(?:个|次|轮|条|步)?[\s]*', '', tail)
        for name, pattern in _METRIC_PATTERNS:
            if pattern.match(stripped):
                adjacent = name
                break
        out.append({'value': value, 'start': m.start(), 'end': m.end(),
                    'has_unit': has_unit, 'metric': metric, 'adjacent': adjacent})
    return out
_VARIANT_WORDS = ('base|large|big|small|medium|tiny|mini|micro|xlarge|xxlarge|xl|xxl')
_HYPHEN_VARIANT = re.compile(rf'\b[a-z][a-z0-9]*(?:-(?:{_VARIANT_WORDS}))\b', re.I)
_QUALIFIED_VARIANT = re.compile(
    rf'\b(?:{_VARIANT_WORDS})\s+(?:models?|variants?|versions?|architectures?|sizes?)\b', re.I)
_TABLE_VARIANT = re.compile(rf'(?:^|\n|\|)\s*(?:{_VARIANT_WORDS})\b(?=\s*(?:\||:|,|=))', re.I)
# 真实 BERT 原文写的是 BERTBASE / BERTLARGE（全大写、无连字符，论文正文就这样），
# 历史实现只认 BERT-base / base model，于是 "BERT-base has 340M parameters" 里
# BERT-base 不算变体、340M 又出现在原文（属于 BERTLARGE）→ 错答案放行。
# 把紧连写法（任意大写前缀 + 变体词，如 BERTBASE、RoBERTaLARGE、T5-Large）也算变体，
# 并在做归属比较前先归一成小写变体词。
_COMPACT_VARIANT = re.compile(
    r'\b[A-Za-z][A-Za-z0-9]{1,}(?:BASE|LARGE|BIG|SMALL|MEDIUM|TINY|MINI|XLARGE)\b')
_COMPACT_VARIANT_CI = re.compile(
    rf'\b[a-z][a-z0-9]*(?:{_VARIANT_WORDS})\b', re.I)
_PAREN_VARIANT = re.compile(rf'\(\s*({_VARIANT_WORDS})\s*\)', re.I)


def _split_compact(token: str) -> str:
    """BERTBASE → "bert base"，BERT-large → "bert large"：紧连词拆成两段，
    让后面的变体词正则能在词边界上找到它。"""
    token = token.lower()
    for word in ('xlarge', 'xxlarge', 'large', 'base', 'big', 'small', 'medium', 'tiny', 'mini'):
        if token.endswith(word) and len(token) > len(word):
            return token[: -len(word)] + ' ' + word
    return token


def _normalize_variant_text(text: str) -> str:
    """把 BERTBASE / BERTLARGE 这类紧连、括号、全大写写法归一成 "bert base" 形式，
    让后面的变体识别与比较不受书写样式影响（论文原文里是 BERTBASE，模型常写 BERT-base）。"""
    # 全大写紧连写法（BERTBASE / BERTLARGE）拆成 "bert base" 样式；
    # 小写普通词（"bertlarge"、"database"）不动——否则会把普通单词误当变体。
    text = (text or '').replace('\n', ' ')
    text = _COMPACT_VARIANT.sub(lambda m: _split_compact(m.group(0)), text)
    text = _PAREN_VARIANT.sub(lambda m: f' {m.group(1).lower()} ', text)
    return text


def cut_lowercase(text: str) -> str:
    """去掉句号后紧跟的小写字母（"…total). schedule" → "…total) schedule"）。

    中文答案/模型混合答案里常写 "BERT (P1): …total). Schedule" 或
    "…total). schedule — batch size…"。句号被当成句子边界后，"schedule" 开头的
    ␣s␣ 被 _METRIC_PATTERNS 的 `\\bsteps?\\b` 误配——于是"16 TPU chips total"里的
    16 被归到 steps，撞上原文的 16 … epochs，判成指标冲突（第四轮实测的
    "数值 64 的指标对不上：答案写的是 steps、tokens"）。这里只删掉这种误配的
    句号，不动真正的句末标点（句号后是大写/数字/中文/结尾的保留）。
    """
    return re.sub(r'\.(?=\s*[a-z])', '', text or '')

# 分句：句末标点 / 逗号 / 并列连词。归属是"这一句里这个数字跟着谁"，句子太粗会
# 把 "base 110M, large 340M" 看成同一个主语（那正是要抓的对调反例）。
# 逗号后紧跟三位数字是千分位（1,000,000），不能当分句符——切开的半个数字
# 会让 "1,000,000 epochs" 变成 "000 epochs"，指标冲突检测直接失效（实测踩过）。
_CLAUSE_SPLIT = re.compile(
    r'(?<=[.;!?。；！？\n])\s+|\n+|[,，]\s*(?!\d{3}(?!\d))|\s+(?:and|while|whereas|but|however)\s+', re.I)


def metrics_in(text: str) -> set[str]:
    return {name for name, pattern in _METRIC_PATTERNS if pattern.search(text or '')}


def variants_in(text: str) -> set[str]:
    """模型规格变体（base / large / big …）。只认几类写法，避免 'large batch' 误伤：
    1. 连字符标识：BERT-base、RoBERTa-large；
    2. 限定名词：base model、large variant；
    3. 表格行首/单元格：`base | 6 512 …`、`base: 110M`；
    4. 论文原文的紧连写法：BERTBASE、BERTLARGE（全大写无连字符）；
    5. 括号/斜杠标注：BERT (base)、110M/340M (base/large)。
    """
    text = _normalize_variant_text(text)
    found = set()
    for pattern in (_HYPHEN_VARIANT, _QUALIFIED_VARIANT, _TABLE_VARIANT):
        for match in pattern.finditer(text):
            token = re.search(rf'\b({_VARIANT_WORDS})\b', match.group(0), re.I)
            if token:
                found.add(token.group(1).lower())
    # 紧连写法：bertbase → 识别 base，且只在全大写或带连字符时认，避免把 "database" 当 base
    for match in _COMPACT_VARIANT.finditer(text):
        token = re.search(rf'({_VARIANT_WORDS})$', match.group(0).lower())
        if token:
            found.add(token.group(1))
    return found


def _variant_number_map(text: str) -> dict:
    """从原文/答案里抽出 "变体 → 该变体名下的数值" 绑定（逐分句）。

    真实 BERT 原文一句里有四个数字、两个变体（"BERTBASE (L=12, H=768, A=12,
    Total Parameters=110M) has 340M parameters" 这类并列）。不能只靠
    "这个数字所在分句里出现过哪些变体"——两个变体在同一句时全会命中。
    做法：按出现顺序把每个变体与**它后面最近的那个数值**绑定；
    括号里的 (base) / (large) 绑定到括号外紧接着的数值。
    """
    normalized = _normalize_variant_text(text or '')
    pairs = {}
    tokens = []
    for match in re.finditer(rf'\b(?:{_VARIANT_WORDS})\b', normalized, re.I):
        tokens.append(('variant', match.group(0).lower(), match.start()))
    for match in re.finditer(r'\d+(?:\.\d+)?', normalized):
        tokens.append(('number', match.group(0), match.start()))
    tokens.sort(key=lambda item: item[2])
    pending = None
    for kind, value, _pos in tokens:
        if kind == 'variant':
            pending = value
        else:
            if pending is not None and pending not in pairs:
                pairs[pending] = value
            pending = None
    return pairs


def _raw_variant_values(text: str) -> dict:
    """抽 "(变体, 指标) → 数值"（同一句内），数值绑定到**最近的**变体与指标。

    第三轮及第四轮复审实测的坑：
    - 旧写法只给每个变体保留第一个带单位的数，同一变体不同指标（参数量 vs 步数）
      被混成一条；
    - 第四轮加入 (变体, 指标) 后，指标用"±40 窗口内按字母序取第一个"，于是
      "BERT-base was trained for 1M steps and has 110M parameters." 里 1M 被配成
      (base, params)（params 字母序在 steps 前），与原文 (base, params)=110M 比对
      → 把正确回答判成归属冲突；
    - 变体用"下一个变体出现前的所有数都归它"，一句里两个变体时会把数归错主语。
    现在：每个数值 → 最近的指标词（见 _bind_values）+ 最近的变体词（左变体
    取紧邻前一个，若右变体更近则取右变体）。"BERT-base has 340M parameters"
    读作 (base, params)=340M，与原文 (base, params)=110M 冲突 → 拦截。

    返回 {(variant, metric): value}；没有量级单位（M/k/万…）的数是层数/头数之类，
    不进绑定表（它们由别的校验管，且绑定表会被同名键覆盖）。
    """
    normalized = _normalize_variant_text(text or '').replace('\n', ' ').replace('/n', ' ')
    pairs: dict[tuple[str, str], float] = {}
    for sentence in re.split(r'[.;!?。；！？]', normalized):
        if not sentence.strip():
            continue
        # _normalize_variant_text 可能吃掉原文本里的一个空格（"BERTBASE (L=12" →
        # "bert base (L=12"），导致 pos 与 _bind_values 的偏移差 1——绑定前留一份
        # 与 _bind_values 完全同口径的归一化文本（它自己也调 _normalize_variant_text，
        # 幂等，这里不再额外 replace，直接用 sentence）。
        variants = [(m.group(0).lower(), m.start(), m.end()) for m in
                    re.finditer(rf'\b(?:{_VARIANT_WORDS})\b', sentence, re.I)]
        if not variants:
            continue
        for number in _bind_values(sentence):
            if not number['has_unit']:
                continue
            value, mpos, mend = number['value'], number['start'], number['end']
            # 变体绑定：**取该数值左侧最近的变体**（兄弟子句的规则）。
            # 不取右侧：同一句并列两个变体时 "BERTBASE (…110M) and BERTLARGE (…340M)"
            # 的 110M 右侧紧挨着 large（距 12）而左侧 base 距 38，按最近会配错。
            # 只有在左边没有变体时（"110M is the size of the base model"）才看右侧——
            # 那是"数值→变体"的倒装写法，右侧变体算数。
            left = [v for v in variants if v[2] <= mpos]
            if left:
                variant = left[-1][0]
                if mpos - left[-1][2] > 200:
                    continue
            else:
                right = [v for v in variants if v[1] >= mend]
                if not right or right[0][1] - mend > 60:
                    continue
                variant = right[0][0]
            metric = number['metric'] or '__any__'
            key = (variant, metric)
            if key not in pairs:
                pairs[key] = value
    return pairs


def _metrics_near(sentence: str, number: str, window: int = 60) -> set:
    """答案分句里，紧挨着某个数值的指标词集合（±window 字符）。

    整句指标集在"12 layers and 12M params"这种并列句里会把两个数字的指标混在一起，
    导致正确回答被归属校验打回。取离该数值最近的指标词才对应"这个数字说的是什么"。
    """
    hits = set()
    for name, pattern in _METRIC_PATTERNS:
        for m in pattern.finditer(sentence or ''):
            lo, hi = max(0, m.start() - window), m.end() + window
            chunk = sentence[lo:hi]
            if number in numbers_in(chunk):
                hits.add(name)
                break
    return hits


def attribution_conflict(answer: str, pool: str) -> str:
    """答案与原文对同一数值绑定的指标/变体不一致时返回拒绝理由，否则返回空串。

    两层判据（第四轮复审把旧的"整句指标求交/最近指标逐数比对"收窄为只用 A）：
    A. 变体-数值绑定：{(变体, 指标): 数值}（按字符位置：数值 → 左侧最近变体）。
       答案给某变体配的数值，若原文里该变体明确配了**别的**数值 → 拒绝。
       这是唯一被实测证明有区分度的判据：BERT-base 110M / BERT-large 340M 对调、
       "1,000,000 epochs" 冒充 "1,000,000 steps" 都由它拦。
    B. 已移除（曾加过又被实测推翻）：
       - 按"数值 → 最近指标词"逐数比：对比类答案里 "…(16 TPU chips total). Schedule
         — batch size … 128,000 tokens … 1,000,000 steps" 会把 16/64/256/512 都绑到
         下一个指标词（steps/tokens）上，撞上原文同数值的 epochs，把一份完全正确的
         对比答案连拒三次；
       - "未带变体的数值"不参与指标比对（原文里 BERT 的 40 epochs 属于整篇模型、
         不在任何变体之后），所以不会把 "40 epochs" 错配到 "40 steps"。
    不靠"Naked numbers"兜底的部分（数值是否在原文、设备单位、链接、中文专名）
    仍由 critic 的其它分支负责。
    """
    answer_text = _normalize_variant_text(cut_lowercase(answer or ''))
    pool_text = cut_lowercase(pool or '')
    # A. 变体-数值绑定，且只在**同一指标**下比较（参数量 vs 步数 不是一件事）。
    #    键 = (variant, metric)。答案 (base, params)=1M 只有原文 (base, params)=110M
    #    存在时才比较；原文根本没写「base 的步数」→ 不拦。
    a_pairs = _raw_variant_values(answer_text)
    e_pairs = _raw_variant_values(pool_text)
    for (variant, metric), a_value in a_pairs.items():
        e_value = e_pairs.get((variant, metric))
        if e_value is None and metric != '__any__':
            continue  # 原文没说该变体的这个指标 → 无从比较，宁可漏
        if e_value is None:
            e_value = e_pairs.get((variant, '__any__'))
        if e_value is None:
            continue
        if abs(a_value - e_value) > 1e-6 * max(1.0, abs(e_value)):
            label = '' if metric == '__any__' else f'的{metric}'
            return (f'变体 {variant}{label} 在原文里的数值是 {e_value:g}，'
                    f'答案给的是 {a_value:g}——归属对不上')
    # B. 指标绑定：整份答案里对同一个数只给出一种**紧贴指标**（"1,000,000 steps" /
    #    "1,000,000 epochs"），而原文里这个数**全部**出现处紧贴的指标都不是它 → 拦。
    #    这里用"紧贴"（词紧跟在数后面 1~2 个 token 内）：原文块被截断时（"…approximately 40"
    #    块尾截断后紧跟着的 steps 来自上文），"最近指标"会把原文的 40 误绑到 steps；
    #    紧贴口径下它不构成绑定，只有原本就是 "1,000,000 steps" 这种写法才拦。
    #    被拦的正是实测反例：答案写 "1,000,000 epochs"，原文是 "1,000,000 steps"。
    a_adj, e_adj = {}, {}
    for number in _bind_values(cut_lowercase(answer_text)):
        metric = number.get('adjacent')
        if metric:
            value = _fmt_value(number['value'])
            a_adj.setdefault(value, set()).add(metric)
    for number in _bind_values(cut_lowercase(pool_text)):
        metric = number.get('adjacent')
        if metric:
            e_adj.setdefault(_fmt_value(number['value']), set()).add(metric)
    for value, metrics in a_adj.items():
        if len(metrics) != 1 or value not in e_adj:
            continue
        metric = next(iter(metrics))
        if metric not in e_adj[value]:
            return (f'数值 {value} 的指标对不上：答案写的是 {metric}，'
                    f'原文写的是 {"、".join(sorted(e_adj[value]))}')
    return ''


def _fmt_value(value: float) -> str:
    """数值格式化成 numbers_in 的规范形式（整数去掉 .0）。"""
    return str(int(value)) if value == int(value) else str(value)


def _normalize_url(token: str) -> str:
    """去掉断行空格和末尾标点，让跨行链接能与答案里的完整写法比较。

    两个真实陷阱（都踩过）：
    1. PDF 把 URL 折行成 'https://github.com/ google-research/bert'，
       不拼接就只能抽到域名，正确引用反被判成编造；
    2. 正则跨句吞掉后续内容，'ALBERT.' 后的 'arXiv' 被拼成 '.../albert.arxiv'。

    处理原则：域名部分（scheme 到第一个单斜杠）保持原样，只修正路径部分。
    """
    token = token.strip().lower()
    if '://' not in token:
        return token.rstrip('.,;:)\'"')

    # 断行拼接：'/' 或 '.' 后跟空格视为折行
    token = re.sub(r'(?<=[/.])\s+', '', token)
    token = re.split(r'[,\s;]', token)[0]
    token = token.rstrip('.,;:)\'"')

    scheme, _, rest = token.partition('://')
    host, slash, path = rest.partition('/')
    if not slash:
        return token

    # 路径段里若出现 ".单词" 且该单词明显是下一句的开头（如 .arxiv/.where），截掉它。
    # 判据：句点后是纯字母，且这段不在常见文件扩展名里。
    path = re.sub(r'\.(?!html?$|php$|pdf$|aspx?$|xml$|json$|txt$)[a-z]{4,}$', '', path)
    return f'{scheme}://{host}/{path}'


def identifiers_in(text: str) -> set[str]:
    """抽链接、邮箱、仓库路径。统一小写、拼接断行、去末尾标点。"""
    out = set()
    for match in IDENTIFIER.finditer(text or ''):
        token = _normalize_url(match.group(0))
        if token:
            out.add(token)
            base = re.sub(r'[?#].*$', '', token)
            if base != token:
                out.add(base)
    return out


# 链接、邮箱、仓库路径这类"字符串型事实"没有数字，数值校验拦不住，
# 但编造一个 GitHub 地址恰是最常见的幻觉，所以单独抽出来比对。
IDENTIFIER = re.compile(r'https?://[^\s<>")\]]+(?:\s+[\w.\-]+)*?[\w./\-]+'
                        r'|[\w.\-]+@[\w.\-]+\.\w+'
                        r'|github\.com/[\w.\-]+/[\w.\-]+', re.I)


def best_sentence(text: str, question: str) -> str:
    """从证据里挑出与问题最相关的那一句，作为 hint。

    为什么需要：BERT 的 'H=768' 埋在一段以脚注链接开头的文本中间，
    模型看到开头是 'https://github.com/...' 就容易整段跳过，
    于是转去查表格、反复重试直到预算耗尽（实测发生）。
    把关键句单独摆出来，等于替它做了"这段哪句重要"的定位。

    第四轮复审：旧实现只抽英文单词，纯中文问题一个锚词都没有，
    只能靠"含数字 +2"把这些阈值句（50% / 15% / ≤512 tokens）挑出来当 hint，
    真正的 "1,000,000 steps" 反而落选。中文题按中英检索词映射取锚词，
    并对"变体词 + 指标词"同句的句子加权——那是跨文献题的答案句。
    """
    text = ' '.join((text or '').split())
    if not text:
        return ''
    words = anchor_terms(question)
    variant_words = re.compile(r'(?<![A-Za-z])(?:base|big|large|small|medium|tiny)(?![A-Za-z])', re.I)
    metric_words = re.compile(
        r'\b(?:steps?|parameters?|params?|layers?|heads?|epochs?|tokens?|hours?|days?|minutes?|'
        r'gpus?|tpus?|chips?|gpuhours?)\b', re.I)
    sentences = [s for s in re.split(r'(?<=[.!?;])\s+', text) if s]
    if len(sentences) <= 1:
        sentences = [s for s in re.split(r'(?<=[.;:!?])\s+', text) if s]
    best, best_score = '', 0.0
    for sentence in sentences:
        low = sentence.lower()
        score = float(sum(1 for w in words if w in low))
        # 含"数值+单位/符号"的句子优先：多数事实题最终要落到具体数字
        if re.search(r'\d', sentence):
            score += 2.0
        if re.search(r'[A-Z]\s*=\s*\d', sentence):
            score += 2.0          # 'L=12' 这种符号定义，最强信号
        # 变体词 + 指标词 + 数值同句：这就是"某型号的步数/参数量/硬件"的答案句。
        # 比孤立的百分比阈值句信息量大得多，单独加一档。
        if re.search(r'\d', sentence) and variant_words.search(sentence) and metric_words.search(sentence):
            score += 5.0
        # 整句都是链接/脚注的，几乎不可能是答案
        if low.count('http') >= 1 and len(re.findall(r'[a-z]{4,}', low)) < 20:
            score -= 3.0
        # 同分取靠前的一句（原文顺序更连贯）
        if score > best_score:
            best, best_score = sentence, score
    return best[:260] if best_score > 0 else ''


def _fact_score(text: str, question: str) -> float:
    """一条证据对当前问题的"事实密度"：锚词命中 + 数值 + 变体/指标/设备词同现。"""
    if not text:
        return 0.0
    lowered = text.lower()
    score = float(sum(1 for w in anchor_terms(question) if w in lowered))
    if re.search(r'\d', text):
        score += 1.5
    if re.search(r'[A-Z]\s*=\s*\d', text):
        score += 1.0
    if re.search(r'(?<![A-Za-z])(?:base|big|large|small|medium|tiny)(?![A-Za-z])', lowered) \
            and re.search(r'\d', text):
        score += 2.0
    if re.search(r'\b(?:gpus?|tpus?|chips?|steps?|parameters?|params?|layers?|heads?|epochs?)\b', lowered):
        score += 1.0
    return score


# 对比表字段 → 中文/英文常用关键词：key_facts 里给每条已核实摘录标出它覆盖了题面的哪个概念，
# 并补一句"读者可能怎么问它"，让中文题也能一眼对上号。
_FIELD_WORDS = {
    'hardware': ('硬件', 'GPU', 'TPU', '训练硬件'),
    'schedule': ('步数', '时长', 'steps', '训练步数', '训练耗时'),
    'parameters': ('参数', '参数量', 'parameters'),
    'context': ('上下文', '序列长度', 'context'),
    'architecture': ('结构', '层数', 'architecture'),
    'optimizer': ('优化器', 'optimizer'),
    'objective': ('训练目标', 'objective'),
    'data': ('数据', 'data'),
    'layer_norm': ('归一化', 'layer norm'),
    'metrics': ('指标', 'metric'),
    'energy': ('能耗', 'energy'),
}

# 事实句截取长度：至少 600，够装下 "BERTBASE … 1,000,000 steps …" 这样的长句
KEY_FACT_CHARS = 600


def _clip_sentence(text: str, limit: int = KEY_FACT_CHARS) -> str:
    """把一条事实原文剪成 ≤limit 的句子：先按句子切，优先保留含数值与变体词的句。"""
    text = ' '.join((text or '').split())
    if len(text) <= limit:
        return text
    sentences = [s for s in re.split(r'(?<=[.!?])\s+', text) if s]
    if len(sentences) <= 1:
        return text[:limit]
    numeric = [s for s in sentences if re.search(r'\d', s)]
    rest = [s for s in sentences if s not in numeric]
    picked, total = [], 0
    for sentence in numeric + rest:
        if total + len(sentence) + 1 > limit:
            continue
        picked.append(sentence)
        total += len(sentence) + 1
    return ' '.join(picked) or text[:limit]


def build_key_facts(comparison: dict | None, evidence: list, question: str) -> list[dict]:
    """把结构化对比表里**已核实**的每条摘录，压成模型必读的事实行。

    需求来源（第四轮复审 P0）：对比表在前端可见，并不代表模型拿到了同样的信息。
    表格单元格里的原文要经过 payload 的通用截断（trim）+ 单条 420 字上限 +
    分组摘要只取前 4 条，证据一多，"1,000,000 steps" / "300,000 steps" 就被
    裁掉，模型于是回答"BERT 未报告训练步数"。这些事实已经在表格里核过原文，
    不应该再走通用截断。

    返回 [{ref, document_id, field, field_cn, claim, sentence, page}]：
      - claim：单元格摘要（结构化值，如 "1,000,000 steps"）
      - sentence：原文里那句事实（含数值 + 变体/指标词），≤KEY_FACT_CHARS
      - ref / page：证据编号与页码，模型可据此写 refs
    去重：同一 (document_id, sentence 前 80 字) 只留一条。
    """
    if not isinstance(comparison, dict) or not comparison.get('rows'):
        return []
    by_source = {}
    for index, item in enumerate(evidence or [], 1):
        source = item.get('id') or item.get('block_id')
        if source:
            by_source.setdefault(str(source), f'P{index}')
    papers = comparison.get('papers') or []
    titles = []
    for p in papers:
        title = (p.get('title') or '').strip()
        for suffix in ('Pre-training of Deep Bidirectional Transformers for Language Understanding',
                       'Pre-training of Deep Bidirectional', 'Attention Is All You Need'):
            if suffix in title:
                title = title.split(suffix)[0].strip(' :：-') or p.get('id')
        titles.append(title[:48] if title else (p.get('id') or ''))
    paper_names = {p.get('id'): titles[i] if i < len(titles) else p.get('id')
                   for i, p in enumerate(papers)}
    facts, seen = [], set()
    for row in comparison.get('rows') or []:
        key = row.get('key') or ''
        cn = '、'.join(_FIELD_WORDS.get(key, (row.get('label') or key,)))
        for cell in row.get('cells') or []:
            doc = cell.get('document_id') or ''
            name = paper_names.get(doc, doc)
            excerpts = [ex for ex in (cell.get('excerpts') or []) if isinstance(ex, dict)]
            added_any = False
            for ex in excerpts:
                if ex.get('status') != 'verified_excerpt':
                    continue
                source = str(ex.get('source_id') or cell.get('source_id') or '')
                ref = by_source.get(source) or by_source.get(str(cell.get('source_id') or ''))
                if not ref:
                    continue
                quote = ex.get('quote') or cell.get('quote') or ''
                display = (ex.get('display') or '').strip()
                label = (ex.get('label') or '').strip()
                sentence = _clip_sentence(quote)
                sig = (doc, key, label, sentence[:80])
                if sig in seen:
                    continue
                seen.add(sig)
                facts.append({
                    'ref': ref, 'document_id': doc, 'paper': name, 'field': key, 'field_cn': cn,
                    'label': label or cn,
                    'claim': display or (label or cn),
                    'sentence': sentence,
                    'page': None,
                })
                added_any = True
            top_quote = (cell.get('quote') or '').strip()
            source = str(cell.get('source_id') or '')
            ref = by_source.get(source)
            if top_quote and ref and cell.get('status') in ('verified_excerpt', 'cited_summary', 'partial'):
                sentence = _clip_sentence(top_quote)
                sig = (doc, key, '__top__', sentence[:80])
                if sig not in seen:
                    seen.add(sig)
                    facts.append({
                        'ref': ref, 'document_id': doc, 'paper': name, 'field': key, 'field_cn': cn,
                        'label': (row.get('label') or key), 'claim': sentence[:160],
                        'sentence': sentence, 'page': None,
                    })
                    added_any = True
            if not added_any and cell.get('status') == 'missing':
                facts.append({
                    'ref': '', 'document_id': doc, 'paper': name, 'field': key, 'field_cn': cn,
                    'label': (row.get('label') or key), 'claim': '未找到',
                    'sentence': '', 'page': None, 'missing': True,
                })
    # 页码：从对应的原始证据里补上
    for fact in facts:
        if fact.get('ref'):
            index = int(fact['ref'][1:]) - 1
            if 0 <= index < len(evidence or []):
                fact['page'] = (evidence[index] or {}).get('page')
    # 题面相关的排在前面：题面锚词 / 字段中文词命中越多越靠前
    q_terms = set(anchor_terms(question))
    q_text = (question or '').lower()

    def rank(fact):
        blob = f"{fact.get('field_cn', '')} {fact.get('field', '')} {fact.get('claim', '')} {fact.get('sentence', '')}".lower()
        score = sum(1 for t in q_terms if t in blob)
        if fact.get('field_cn') and any(w and w in q_text for w in re.split('[、]', fact['field_cn'])):
            score += 3
        if fact.get('sentence'):
            score += 2
        return -score
    facts.sort(key=rank)
    return facts


class AgentRun:
    """一次任务的决策循环。工具由外部注入，便于测试时替换成固定序列。"""

    def __init__(self, question: str, tools: dict, ask_model, document_ids: list[str] | None = None,
                 role: dict | None = None):
        self.question = question
        self.tools = tools          # {name: {'when': str, 'run': callable(args)->dict}}
        self.ask_model = ask_model  # callable(system, payload) -> str
        self.document_ids = document_ids or []
        # 路由结果只影响"它带着什么身份判断"，不影响工具集合与循环结构：
        # 判错角色最坏是提示不精准，不会让任务做不了。
        self.role = role
        self.state = Run()
        # 轨迹推导用的上下文：上一步工具返回的全文、上一轮的检索式。
        # 有这两样，才能判断"本步的 fetch_id 是从上一步结果里读出来的，
        # 还是模型凭空指定的"——这是"路径由环境决定"最硬的那条证据。
        self._last_output = ''
        self._last_query = ''
        # 工具返回的标注：证据 id → 工具生成时给出的提示（如 compare_papers 的"对应 P 编号"
        # 与字段名）。用于给对比表 key_facts 标 ref；工具执行时由 run() 记录。
        self._ref_facts: dict[str, dict] = {}
        # 字段覆盖检查（第七轮复审）：记下"某篇缺证据时是否已补查过"，同一缺项只补查一次。
        self._coverage_nudged: set[str] = set()
        self._known_docs = set(self.document_ids)
        self._initial_docs = set(self.document_ids)   # 本次任务开始时就能检索的论文
        # 入口护栏：请求本身越过学术诚信边界时先说明，再照常作答。
        # 这里刻意不拦：拒绝回答会让"如何检测代写"这类正当问题也做不了，
        # 而声明边界只需要一句话。
        screening = guardrails.screen_question(question)
        if screening['hit']:
            self.state.guardrails.append({'guardrail': 'integrity',
                                          'kinds': screening['kinds'],
                                          'reason': screening['note']})

    # ---- 工具清单，交给模型选择 ----
    def tool_manifest(self):
        return [{'name': name, 'when': spec['when'], 'args': spec.get('args', {})}
                for name, spec in self.tools.items()]

    def system_prompt(self):
        # 小模型（0.5B）分不清工具时，会把最近似的描述抄成理由。所以：
        # 1) 把工具名放在每行最前、用"用于"限定，减少混淆；
        # 2) 明确告诉它第一步该做什么，避免它在无证据时乱选。
        lines = []
        for name, spec in self.tools.items():
            args = ','.join(spec.get('args', {}).keys()) or '无'
            lines.append(f'- {name}: 用于{spec["when"]}；参数: {args}')
        # 对比类任务必须留下结构化产物。真实跑出来的问题：库里只有 Transformer、
        # 问"与 BERT 的硬件对比"，模型补库后只答了 BERT 单篇，没调 compare_papers，
        # 结果表格为空、报告接口 409。这不是工具坏了，是没被要求用。
        # 规则本体搬到 prompts.py：每条有编号、加入阶段、存在原因，可审计。
        # 渲染结果与原实现逐字一致，由 test_prompt_catalog 守着。
        # 路由给出角色时在头部加一段身份声明；没有路由时逐字不变。
        return prompts.system_prompt(lines, self.tools.keys(), router.role_prompt(self.role))

    def by_document(self):
        """按论文分组给出证据摘要。

        决策理由：跨论文时模型要在 8 条碎片里自己判断"哪条属于哪篇"，
        实测有 1/3 概率直接放弃（返回空 finish）。这里替它做完分组这一机械动作，
        但保留"要不要对比、怎么对比"的判断权给模型。

        注意摘要长度必须和主证据一致：早期用 200 字符，导致 BERT 硬件句
        （在 1021 字符块的第 600 字符处）在摘要里被砍掉，模型于是坚持"没有预训练硬件"、
        反复检索直到预算耗尽。分组摘要过长会挤占上下文，过短会丢证据，取 500。
        """
        groups = {}
        for index, item in enumerate(self.state.evidence, 1):
            doc = item.get('document_id') or 'unknown'
            groups.setdefault(doc, []).append({'ref': f'P{index}',
                                               'section': item.get('section'),
                                               'page': item.get('page'),
                                               'hint': best_sentence(item.get('text', ''), self.question) or None,
                                               'text': trim(item.get('text', ''), 500,
                                                            anchor=self.question)})
        # 每篇最多 4 条：但对比类证据（多字段证据 + 汇总）会先把 1,000,000 steps 那条
        # 挤出去（第四轮实测）。这里改为按"是否含答案句"把含关键事实（命中题面锚词 +
        # 数值 + 变体/指标词）的条目排在前面，再取前 4 条——分组摘要不再是无脑的前 4 条。
        out = []
        for doc, items in groups.items():
            ranked = sorted(items, key=lambda it: -_fact_score(it.get('text') or '', self.question))
            out.append({'document_id': doc, 'evidence': ranked[:4]})
        return out

    @staticmethod
    def _is_negative_answer(answer: str) -> bool:
        """判断这条"答案"其实是在说没有。

        只认明确的否定表述，避免把"论文用的是 TPU 不是 GPU"这类
        有效否定性事实误判成没找到。
        """
        text = (answer or '').strip().lower()
        if not text:
            return False
        patterns = (
            'no evidence', 'not reported', 'does not report', "doesn't report",
            'does not address', "doesn't address", 'not mentioned', 'not specified',
            'no information', 'cannot find', 'could not find', 'no mention',
            '未报告', '未提及', '没有找到', '未找到', '不包含', '查不到',
        )
        if not any(p in text for p in patterns):
            return False
        # "论文用的是 TPU 而不是 GPU" 是对问题的实质回答，不算没找到
        contrast = ('instead', 'rather than', 'not gpu', '而是', '不是')
        if any(c in text for c in contrast):
            return False
        # 部分否定不是"没找到"。实测：答案写"Transformer 用 8 块 P100；BERT 用 4 块 TPU，
        # 但论文未给出训练步数"——因为句尾有"未给出"，整条被标成 no_answer，
        # 前端于是把它当"什么都没查到"展示，明明两个断言都有原文依据。
        # 判据用可核对的事实：有数值就说明给了实质内容。
        # 拒答句里常有原文有据的数值（"原文只写 3.5 days，没有精确到分钟的数字"），
        # 所以不能"有数字就否决"。若开头就是明确的否定陈述（does not report / only states /
        # 未报告…），即使带数字也按 no_answer 处理——否则 U2 这类题会以"数值 84 不在原文"
        # 失败收尾（84 是模型把 3.5 days 换算成小时的副产物）。
        lead_negative = 'does not report' in text or 'does not provide' in text \
            or 'not reported' in text or '未报告' in text or '未提及' in text
        if lead_negative and len(text) <= 400:
            # 但若句子后半接的是"原文支持的事实"（如 "… 未报告训练步数，但论文用了 P100"），
            # 它不是拒答而是部分否定 → 不算 no_answer。
            if not any(c in text for c in (' but ', 'however', '而是要', '但论文', '但文章')):
                return True
        if numbers_in(answer):
            return False
        # 没有数值时，长答案通常是定性叙述，也不该按"没找到"处理。
        return len(text) <= 120

    # ---- 字段覆盖检查（第七轮复审 P0）----
    # 实测：问"核实两篇论文的步数并列出各自训练设备"，第一次检索没带 hardware，
    # 8 条结果里没有 BERT 硬件（其实在第 13 页 A.2），模型却在答案里断言"BERT 未报告训练设备"，
    # 裁判还放行了。失败源于"漏查"而非"原文没有"。
    # 这里在作答被放行前核对：答案里明确断言"某篇论文未报告/未给出某个字段"，
    # 而该字段没有出现在任何已检索到的证据里 → 补查一次（一次检索式），再作答。
    _MISSING_CUE = (
        '未报告', '未给出', '未提及', '未说明', '没有报告', '没有给出', '没有提供',
        'not report', 'does not report', "doesn't report", 'not mention', 'not state',
        'not provide', 'not specified', 'no mention', '未找到', '未披露', '未列出',
    )

    def _claim_field_coverage_miss(self, answer: str) -> tuple[str, str] | None:
        """答案里有没有"某篇没给某字段"的断言，而该字段其实从未被检索过。

        返回 (doc_id, 字段组) 或 None。字段组：hardware / schedule。
        判据刻意保守：只在答案**明确断言缺失**、且该字段在全部证据里一次都没出现时才补查；
        字段已出现但模型没找到 → 不补查（再次检索也大概率一样，白烧一步预算）。
        """
        text = (answer or '').lower()
        if not any(cue in text for cue in self._MISSING_CUE):
            return None
        # 字段组：题面问到的字段（anchor_terms 已覆盖中英），再看哪些字段在证据里完全没出现
        from .compare_plan import requested_fields  # 局部导入，避免循环依赖
        fields = list(requested_fields(self.question) or [])
        groups = {
            'hardware': ('hardware', ('cloud tpu', 'tpu', 'p100', 'v100', 'gpu', '训练设备', '训练硬件', 'tpu 芯片')),
            'schedule': ('schedule', ('100000 steps', '100,000', '300000', '300,000', '1000000', '1,000,000',
                                      '1m steps', '训练步数', '步数', '迭代')),
        }
        by_doc: dict[str, str] = {}
        for e in self.state.evidence:
            d = e.get('document_id') or ''
            by_doc[d] = (by_doc.get(d, '') + ' ' + (e.get('text') or '')).lower()
        for field_key in fields:
            if field_key not in groups:
                continue
            _, cues = groups[field_key]
            # 答案里断言缺的是哪篇论文：按论文简称找（"BERT 未报告训练设备" → BERT 这篇）
            for doc_id in self.document_ids:
                name = self._doc_short_name(doc_id)
                if not name:
                    continue
                if name.lower() not in text and doc_id.lower() not in text:
                    continue
                # 按论文逐篇判：该篇自己的证据里没有这个字段、且检索式也从未带过该字段关键词 → 漏查
                if any(c in by_doc.get(doc_id, '') for c in cues):
                    continue  # 这篇的该字段证据已在池里（即使没找到），不算漏查
                tried = ' '.join(self.state.queries).lower()
                if any(k in tried for k in groups[field_key][1]):
                    continue  # 检索式已经找过该字段 → 模型明知没找到才断言，不拦
                return doc_id, field_key
        return None

    def _doc_short_name(self, doc_id: str) -> str:
        """从证据里取这篇论文的简称（如 BERT / Transformer），取不到就返回空。"""
        for e in self.state.evidence:
            if e.get('document_id') == doc_id:
                title = (e.get('title') or '').strip()
                if title:
                    return title.split(':')[0][:24]
        return ''

    def _coverage_nudge(self, answer: str) -> tuple[str, str] | None:
        """返回补查指令（给模型）或 None。"""
        miss = self._claim_field_coverage_miss(answer)
        if not miss:
            return None
        doc_id, field = miss
        key = f'{doc_id}|{field}'
        if key in self._coverage_nudged:
            return None          # 同一缺项只补查一次
        self._coverage_nudged.add(key)
        return doc_id, field

    def _finalize(self, started):
        """预算用尽后的收尾：让模型看着已有证据做最后一次判断。

        与 _fallback_answer 的区别：这里仍然由模型决定"答"还是"没找到"，
        代码只负责把问题问清楚。这样 origin 保持 agent，
        且"没找到"是模型的判断而不是系统替它判的。
        """
        system = ('You have used your whole tool budget. Based ONLY on the evidence above, '
                  'answer the question now.\n'
                  'Return JSON: {"answer": "...", "refs": ["P1"]} if the evidence supports an answer, '
                  'or {"found": false, "why": "what you checked and why it is not there"} if it does not.\n'
                  'Do not claim anything the evidence does not state. Every number must appear in the cited evidence.')
        try:
            raw = self.ask_model(system, self.payload())
            # 收尾 prompt 要的是 {"answer":...} 而没有 action，与 parse_decision 的约定不同，
            # 这里直接解析，不要套用决策格式（否则每次都因"缺少 action"失败）。
            text = (raw or '').strip()
            if text.startswith('```'):
                text = text.partition('\n')[2].rsplit('```', 1)[0]
            if not text.lstrip().startswith('{'):
                start, end = text.find('{'), text.rfind('}')
                text = text[start:end + 1] if start >= 0 < end else '{}'
            data = json.loads(text)
        except Exception as exc:  # noqa: BLE001
            self.state.limitation += f' 收尾判断失败：{exc}'
            return self.state
        answer = str(data.get('answer') or '').strip()
        if data.get('found') is False or not answer:
            why = str(data.get('why') or '').strip()
            self.state.status = 'no_answer'
            self.state.limitation = why or '预算用尽，模型判断现有证据不足以回答。'
            return self.state
        verdict_args = {'answer': answer, 'refs': data.get('refs') or [], 'reason': ''}
        verdict = self.critic(verdict_args)
        if verdict['ok'] and not self._is_negative_answer(answer):
            # 与正常作答走同一出口：answer 可能被裁判从 reason 抢救过，refs 可能被补/换。
            self.state.answer = str(verdict_args.get('answer') or answer)
            self.state.refs = [str(r).strip().upper() for r in (verdict_args.get('refs') or [])]
            self.state.status = 'completed'
            self.state.limitation = '（预算用尽后由模型基于已有证据收尾作答）'
            return self.state
        self.state.status = 'no_answer'
        self.state.limitation = verdict['why'] or '预算用尽，未能形成可校验的答案。'
        return self.state

    def _fallback_answer(self, t0):
        """模型连续给空答案时，用它已经检索到的证据直接合成，而不是让整个任务失败。

        决策：这算一次"降级"而不是"成功"——状态标为 completed 但 limitation 里说明
        是兜底合成，避免把兜底结果冒充成模型自主完成。
        """
        passages = [{'ref': f'P{i}', 'text': trim(e.get('text', ''), 500), 'page': e.get('page')}
                    for i, e in enumerate(self.state.evidence[:6], 1)]
        try:
            raw = self.ask_model(
                'Answer the question using ONLY the supplied passages. Return JSON '
                '{"answer": "...", "refs": ["P1", ...]}. Every number must come from the cited passage.',
                {'question': self.question, 'passages': passages})
            # 注意：这里不能用 parse_decision——上面的 prompt 要的是 {"answer":...} 而不是决策格式，
            # 套用决策解析会因"缺少 action"必然失败，兜底等于从来没生效过（实测）。
            text = (raw or '').strip()
            if text.startswith('```'):
                text = text.partition('\n')[2].rsplit('```', 1)[0]
            if not text.lstrip().startswith('{'):
                start, end = text.find('{'), text.rfind('}')
                text = text[start:end + 1] if start >= 0 < end else '{}'
            data = json.loads(text)
            answer = str(data.get('answer') or '').strip()
            if answer:
                # 兜底也必须过同一个裁判。否则"连续空答 → 代码合成 999 块 GPU"
                # 会被标成 completed，等于用兜底掩盖幻觉（评价已复现）。
                check = {'answer': answer, 'refs': data.get('refs') or [], 'reason': ''}
                verdict = self.critic(check)
                if not verdict['ok']:
                    self.state.status = 'no_answer'
                    self.state.limitation = f'兜底合成未通过证据校验：{verdict["why"]}'
                    return self.state
                self.state.answer = str(check.get('answer') or answer)
                self.state.refs = [str(r).strip().upper() for r in (check.get('refs') or [])]
                self.state.origin = 'fallback'
                self.state.status = 'completed'
                self.state.limitation = '模型多次未给出答案，以下结论由证据直接合成（已通过同一套证据校验）。'
                return self.state
        except Exception:  # noqa: BLE001
            log.debug('兜底合成失败', exc_info=True)
        self.state.status = 'no_answer'
        self.state.limitation = '模型未能给出可用答案；已保留检索到的原文证据供查看。'
        return self.state

    def _merge_sources(self, sources):
        """把完整证据元数据贴回同 id 的证据条目。

        工具交给模型的是压缩过的证据（只有 text/page），但前端"点原文"和报告里的
        页码链接需要 title/file_url/table 这些字段。只替换、不追加：追加会改变
        P1..Pn 的编号，让已经产生的引用全部错位。
        """
        if not isinstance(sources, dict):
            return
        by_id = {e.get('id'): e for e in self.state.evidence if isinstance(e, dict) and e.get('id')}
        for source_id, source in sources.items():
            current = by_id.get(source_id)
            if isinstance(current, dict) and isinstance(source, dict):
                current.update(source)

    def _lineage_titles(self):
        """脉络里出现过的论文标题：它们是可核对的实体名，但不在正文证据里。"""
        box = self.state.lineage or {}
        titles = [str((box.get('target') or {}).get('title') or '')]
        titles += [str(item.get('title') or '') for item in (box.get('successors') or [])]
        titles += [str(item.get('title') or '') for item in (box.get('external') or [])]
        return [title for title in titles if title]

    def _explain(self, action, args, result, new_items, before, fresh_docs=()):
        """推导"为什么走这一步、这一步换来什么"。

        这条信息不能取自模型的 reason：
        - 模型常把工具描述抄成理由（"因为需要检索原文"），等于没说；
        - 空 reason 也不少见，轨迹上就是一片"（无说明）"。
        所以全部由代码从**上一步的工具返回**与**本步参数**比对得出。
        判据是可核对的字符串：上一步返回里有 1810.04805，本步就去下载它。
        """
        prev_text = self._last_output or ''
        friendly = CALL_LABELS.get(action, action)
        trigger = ''

        fetch_id = str(args.get('fetch_id') or '').strip()
        query = str(args.get('query') or '').strip()
        if action == 'search_arxiv' and fetch_id:
            if fetch_id in prev_text:
                trigger = f'上一步的返回里出现了 {fetch_id}，本步直接下载它'
            else:
                trigger = f'直接指定 {fetch_id}，没有经过检索'
        elif action == 'search_arxiv':
            count = sum(1 for step in self.state.steps if step.action == 'search_arxiv') + 1
            trigger = f'第 {count} 次检索 arXiv'
            if self._last_query and query != self._last_query:
                trigger += f'（换了检索式：上一步用「{self._last_query[:30]}」）'
            elif self._last_query:
                trigger += '（检索式与上一步相同）'
        elif action == 'search_evidence':
            if self._last_query and query and query != self._last_query:
                trigger = f'换了检索式：上一步用的是「{self._last_query[:40]}」'
            elif self.state.steps:
                trigger = '在库内原文里找证据'
            else:
                trigger = '从库内原文开始找证据'
        elif action == 'compare_papers':
            ids = [str(i) for i in (args.get('document_ids') or [])]
            # 新入库 = 不在本次任务一开始的可检索范围内（_initial_docs）
            fresh = [i for i in ids if i not in self._initial_docs]
            trigger = ('用本次刚补进库的论文参与对比' if fresh
                       else f'对 {len(ids) or len(self.document_ids)} 篇论文逐字段取证')
        elif action == 'read_section':
            section = str(args.get('section') or '')
            keyword = str(args.get('contains') or '').strip()
            trigger = f'读第 {section} 节' + (f'，优先含「{keyword}」的段落' if keyword else '')
        elif action == 'extract_table':
            trigger = '从表格里抽数值' if not args.get('page') else f'抽第 {args["page"]} 页的表格'
        elif action == 'trace_lineage':
            trigger = '追溯这篇论文自己留下的开放问题与后续引用'
        elif action == 'lookup_metadata':
            target = str(args.get('title') or args.get('arxiv_id') or args.get('doi')
                         or args.get('document_id') or '').strip()
            trigger = f'调库外元数据（OpenAlex/Crossref）：{target[:36] or "未指明目标"}'
        elif action == 'make_diagram':
            trigger = f'按真实引用边生成 {str(args.get("format") or "tikz").upper()} 脚本'
        elif action == 'finish':
            trigger = '上一版答案被裁判打回，本步按反馈重答' if self.state.feedback else '依据已收集的证据作答'
        elif action in ('synthesize', 'finalize'):
            trigger = '模型没有给出答案，由系统触发'
        elif action == 'reuse':
            trigger = '重复调用被拦下'

        added = len(self.state.evidence) - before
        effects = []
        if added > 0:
            effects.append(f'新增 {added} 条证据')
        fetched = result.get('fetched') if isinstance(result, dict) else None
        reused_id = (str(fetched.get('document_id') or '')
                     if isinstance(fetched, dict) and fetched.get('reused') else '')
        # 同一篇论文既可能"对本次任务是新出现的"、又"库里本来就有"，
        # 两者说法不能并列（实测出现过"新入库 X；复用库内已有论文 X"）。
        visible = [d for d in fresh_docs if str(d) != reused_id]
        if visible:
            effects.append(f'接入 {", ".join([str(d)[:12] for d in visible][:2])}（新进入本次检索范围）')
        if reused_id:
            effects.append(f'复用库内已有论文 {reused_id[:12]}，未重复下载')
        comparison = result.get('comparison') if isinstance(result, dict) else None
        if isinstance(comparison, dict):
            effects.append(f'对比表 {len(comparison.get("rows") or [])} 字段 × '
                           f'{len(comparison.get("papers") or [])} 篇')
        lineage = result.get('lineage') if isinstance(result, dict) else None
        if isinstance(lineage, dict):
            effects.append(f'开放问题 {len(lineage.get("open_problems") or [])} 条')
        metadata = result.get('metadata') if isinstance(result, dict) else None
        if isinstance(metadata, dict) and metadata.get('title'):
            cited = metadata.get('cited_by')
            effects.append(f"外部元数据：{metadata.get('source') or '外部库'}"
                           + (f"，被引 {cited} 次" if cited is not None else ''))
        if isinstance(result, dict) and result.get('degraded'):
            effects.append(f'降级：{str(result["degraded"])[:60]}')
        if not effects:
            effects.append('没有取到新证据')
        return f'{friendly}｜{trigger}' if trigger else friendly, '；'.join(effects)

    def key_facts(self) -> list[dict]:
        """对比表里已核实的原文事实（见 build_key_facts）。没有对比表时返回空表。"""
        return build_key_facts(self.state.comparison, self.state.evidence, self.question)

    def payload(self):
        # 跨论文证据较多时单条收窄，但**不能**把答题句裁掉：trim 的锚词已按中英映射
        # 展开，这里给 600 字——实测 420 字时 "1,000,000 steps" 的句子常被整句丢弃。
        per_item = 420 if len(self.state.evidence) > 12 else (600 if len(self.state.evidence) > 6
                                                               else TOOL_RESULT_CHARS)
        evidence_payload = []
        for i, e in enumerate(self.state.evidence, 1):
            item = {'ref': f'P{i}', 'document_id': e.get('document_id'), 'section': e.get('section'),
                    'page': e.get('page'),
                    # 关键句单列：模型容易跳过"开头是脚注链接"的段落，把重要那句摆到前面
                    'hint': best_sentence(e.get('text', ''), self.question) or None,
                    'text': trim(e.get('text', ''), per_item, anchor=self.question)}
            meta = self._ref_facts.get(str(e.get('id') or e.get('block_id') or ''))
            if meta:
                # 对比工具生成的证据：标出它来自哪一篇/哪个字段，模型写 key_facts 时
                # 不用自己在 20 条里猜"P12 是哪篇的哪一格"。
                item['paper'] = meta.get('paper')
                item['field'] = meta.get('field')
            evidence_payload.append(item)
        facts = self.key_facts()
        return {
            'question': self.question,
            'step': len(self.state.steps) + 1,
            # 显式给出证据条数：实测模型会误判"上一轮没有证据"，导致无谓重复检索
            'evidence_count': len(self.state.evidence),
            # 对比题必读：表格里已核实的事实（原文 + 页码 + 证据编号），不经过通用截断。
            # 模型回答时必须优先使用这里的值，并引用对应的 ref。
            'key_facts': facts or None,
            # 每篇论文的 id 要显式给出，否则模型会把证据编号 P1 当成 document_id
            'documents': [{'document_id': d, 'ref': f'D{i}'} for i, d in enumerate(self.document_ids, 1)],
            'evidence': evidence_payload,
            # 多篇时额外给一份按论文分组的摘要：模型不必自己在 8 条里筛归属，
            # 直接看到"这篇有什么、那篇有什么"，实测能把空答案率从 1/3 降到接近 0。
            'by_document': self.by_document() if len(self.document_ids) > 1 else None,
            'tried_queries': self.state.queries,
            'tools_used': [s.action for s in self.state.steps],
            # 工具的降级说明必须回传给模型：它往往就是"为什么没命中、下一步该怎么做"，
            # 只记进轨迹不传回去，模型就会用同样参数反复重试直到预算耗尽（实测发生）。
            'last_tool_notes': [s.degraded for s in self.state.steps if s.degraded][-3:] or None,
            'feedback': self.state.feedback or None,
        }

    @staticmethod
    def _scope_docs(items) -> set:
        """一次结论「所指的文献范围」：已经被引用的那些文献。

        逃生通道（改指到另一条证据）只能在这个范围内走。外部评审点名的两处漏洞
        同源：跨文献借用数字、同数字换单位。旧实现会在整个证据池里找"哪条碰巧
        含有这些数字/这个口径"，然后默默把 refs 改过去——用户点开看到的是另一篇，
        结论却挂在原来那篇名下，错得看不出来。
        """
        return {item.get('document_id') for item in items if item.get('document_id')}

    @staticmethod
    def _elsewhere(items, matches) -> list:
        """列出"满足条件但在引用范围之外"的证据所在文献，用于如实拒绝。

        拒绝也要有信息量：只说"不在原文中"，用户不知道该怎么办；
        告诉他"这个数字只在某篇论文里"，他立刻知道是引用串了。
        """
        names = {item.get('title') or item.get('document_id')
                 for item in items if matches(item)}
        return sorted(name for name in names if name and name != 'None')[:2]

    def critic(self, args) -> dict:
        """外部裁判：模型说"够了"不算数，答案必须能对上证据。

        决策：这里不调用模型，纯规则校验。理由是"自己说自己对"没有意义——
        抗幻觉的价值恰恰在于有一个不依赖模型的、确定性的检查。

        两级判据（第二级是实测补的）：
        1. 标了 refs：答案里的数值必须出现在被引用的证据里。
        2. 没标 refs：先在全部证据里找能支撑这些数值的段落，找得到就自动补出处，
           找不到才拒绝。早期版本对"漏传 refs"直接作废，会把正确答案误伤。
        """
        answer = str(args.get('answer') or '')
        refs = args.get('refs') or args.get('evidence') or []
        # 实测高频错误：模型把答案写进 reason（"Evidence P1 gives ... P2 gives ..."），
        # answer 留空。这不是不会答，是字段放错。reason 里有实质内容时当答案用。
        if not answer.strip():
            salvage = str(args.get('reason') or args.get('thinking') or '').strip()
            if len(salvage) >= 40:
                answer = salvage
                args['answer'] = salvage
        if not answer.strip():
            return {'ok': False, 'why': '答案为空', 'digest': ''}
        # 空回答的另一形态：只描述"证据里提到"，不复述事实。
        # 判据要稳，不能靠词性：这里检查答案是否含有"任何证据里的专有名词或数字"。
        # 'Evidence explicitly names both techniques and describes each.' 一个都没有 → 打回；
        # 'The paper states training took 4 days on 16 TPU.' 有 4/16 → 放行。
        if META_ANSWER.search(answer):
            pool_text = ' '.join((e.get('text') or '') for e in self.state.evidence).lower()
            content_words = [w for w in re.findall(r'\b[A-Za-z]{5,}\b', answer.lower())
                             if w not in META_VOCAB and w in pool_text]
            if not content_words and not numbers_in(answer):
                return {'ok': False, 'why': '答案只说明证据里有，但没有写出事实本身',
                        'digest': 'meta answer'}
        # 无数字的事实断言也要有依据。放在所有分支之前，否则只标了 refs 的路径会绕过它。
        # 判据：答案里的实词（去掉功能词）应在全部证据里能找到大半。
        # 放宽到"过半找不到才拒"，因为词形变化和同义改写很常见，过严会误伤正确答案。
        #
        # 例外：说"论文没报告/没有"的答案本来就不该在证据里找到对应内容，
        # 用它去比对实词必然失败（实测把正确的"论文未报告此项"判死）。
        if not numbers_in(answer) and not self._is_negative_answer(answer):
            pool_all = ' '.join((e.get('text') or '') for e in self.state.evidence).lower()
            content = [w for w in re.findall(r'\b[A-Za-z]{4,}\b', answer.lower())
                       if w not in META_VOCAB and w not in STOPWORDS_EN]
            missing = [w for w in content if w not in pool_all]
            if content and len(missing) > max(1, len(content) // 2):
                return {'ok': False,
                        'why': f'答案中的关键内容 {missing[:3]} 在证据中找不到依据',
                        'digest': 'unsupported claim without numbers'}

        if not isinstance(refs, list):
            refs = [refs]
        by_ref = {f'P{i}': e for i, e in enumerate(self.state.evidence, 1)}

        if not refs:
            # 模型漏传出处：用答案里的数值反查证据，能全部覆盖就补上 refs
            needed = numbers_in(answer)
            supporting = [ref for ref, item in by_ref.items()
                          if needed and needed <= numbers_in(item.get('text') or '')]
            if needed and supporting:
                refs = supporting[:4]
                args['refs'] = refs
                self.state.audit.append({'answer': answer[:200], 'refs': refs,
                                         'verdict': 'accept_auto_refs'})
                # 关键：这里不 return。补引用之后，单位与归属核验还没做过。
                # 否则"答案写 16 GPUs、原文是 16 TPU chips、只是没标 refs"
                # 会从这一行直接放行——评价已复现。
            elif not needed:
                if has_cjk(answer):
                    # 中文结论没有数字可反查，自动补引用只能靠猜。
                    # 正确策略是要求模型自己标出处，而不是替它编一个。
                    self.state.audit.append({'answer': answer[:200], 'refs': [],
                                             'verdict': 'reject_zh_without_refs'})
                    return {'ok': False,
                            'why': '结论未标明引用的证据；不含数字的结论必须给出 refs（如 "P1"）',
                            'digest': 'zh claim without refs'}
                # 无数字断言的依据检查已在上方统一做过，这里只需记录放行
                self.state.audit.append({'answer': answer[:200], 'refs': [], 'verdict': 'accept_no_number'})
                return {'ok': True, 'why': '', 'digest': 'accepted without numbers'}
            else:
                return {'ok': False, 'why': '未标明依据，且答案中的数值无法在任何证据中找到',
                        'digest': 'no refs, unmatched numbers'}

        cited = []
        for ref in refs:
            item = by_ref.get(str(ref).strip().upper())
            if item is None:
                return {'ok': False, 'why': f'引用了不存在的证据 {ref}', 'digest': str(ref)}
            cited.append(item)
        pool = ' '.join((e.get('text') or '') for e in cited)
        # 先查字符串型事实（链接/邮箱/仓库），这些没有数字，数值校验抓不到
        fake_ids = identifiers_in(answer) - identifiers_in(pool)
        if fake_ids:
            wider_ids = identifiers_in(' '.join((e.get('text') or '') for e in self.state.evidence))
            if fake_ids - wider_ids:
                return {'ok': False, 'why': f'链接或标识 {sorted(fake_ids - wider_ids)[:2]} 不在任何证据中',
                        'digest': 'unmatched identifiers'}
        # 设备单位校验：数字存在 ≠ 数字归属正确。
        # '16 TPU chips' 说成 '16 GPUs' 时，16 在原文里确实出现，纯数值校验会放行。
        # 项目里本来就有 hardware_quantities（省赛就写了，能区分 chips/TPU/GPU），
        # 但重构时没接进新裁判，这里接回来。
        hardware_gap = hardware_quantities(answer) - hardware_quantities(pool)
        if hardware_gap:
            # 答案的设备口径在别处有据：不算编造，但引用指错了。
            # 这里必须把 refs 一起换掉——只放行不换引用，结论仍按旧页跳转，
            # 用户点开看到的是 TPU 那篇，而答案说的是另一篇（评价已复现）。
            #
            # 但"别处"只能是**已引用文献内部**别处。跨文献借口径是外部评审点名的漏洞：
            # 答案讲的是 A 论文的设备，口径只出现在 B 论文里，旧实现会默默把引用改到 B，
            # 用户点开看到另一篇，结论却挂在 A 名下——错得看不出来。
            claimed_hardware = hardware_quantities(answer)
            scope = self._scope_docs(cited)
            rewired = [e for e in self.state.evidence
                       if e.get('document_id') in scope
                       and claimed_hardware <= hardware_quantities(e.get('text') or '')]
            if not rewired:
                borrowed = self._elsewhere(self.state.evidence,
                                           lambda e: claimed_hardware <= hardware_quantities(e.get('text') or ''))
                if borrowed:
                    self.state.audit.append({'answer': answer[:200], 'refs': list(refs),
                                             'verdict': 'reject_hardware_from_other_paper',
                                             'scope': sorted(n for n in scope if n)})
                    return {'ok': False,
                            'why': (f'设备口径 {sorted(hardware_gap)[:2]} 在引用的文献里没有依据，'
                                    f'只在 {borrowed[0]} 里出现——不能跨文献借用'),
                            'digest': 'hardware unit borrowed from another paper'}
                return {'ok': False,
                        'why': f'设备数量/单位与原文不符：{sorted(hardware_gap)[:2]}',
                        'digest': 'hardware unit mismatch'}
            own = {id(e): i for i, e in enumerate(self.state.evidence, 1)}
            refs = [f'P{own[id(e)]}' for e in rewired][:4]
            args['refs'] = refs
            cited = rewired
            pool = ' '.join((e.get('text') or '') for e in cited)
            self.state.audit.append({'answer': answer[:200], 'refs': refs,
                                     'verdict': 'accept_rewired_hardware_refs'})
        naked = numbers_in(answer) - numbers_in(pool)
        if naked:
            # 同上：补充引用只能补到**已引用文献内部**的其它页/块。
            # 跨文献借数字（外部评审点名的另一处漏洞）必须拒绝并说明数字在哪篇里，
            # 否则"答案说的是 A 的实验参数、数字其实出自 B"会被静默放行。
            claimed = numbers_in(answer)
            scope = self._scope_docs(cited)
            wider_items = [e for e in self.state.evidence
                           if e.get('document_id') in scope
                           and (numbers_in(e.get('text') or '') & naked)]
            covered = numbers_in(pool) | {n for e in wider_items
                                          for n in numbers_in(e.get('text') or '')}
            if naked <= covered:
                # 扩大范围必须同时**改写返回的 refs**，否则前端仍按旧 refs 跳转，
                # 用户点开结论会落到不相关的那一页（实测：digest 说 widened，
                # 但 args['refs'] 还是原来错的，点进去对不上）。
                # 与旧实现的差别：不整组替换，而是留下"本身就含答案数值"的引用、
                # 只补上承载缺失数值的那几条。整组替换时，一句里有 4 个数、
                # 只有 1 个缺失，会把 3 条有效引用一起丢掉。
                keep = [f'P{i}' for i, e in enumerate(self.state.evidence, 1)
                        if e in cited and (numbers_in(e.get('text') or '') & claimed)]
                add = [f'P{i}' for i, e in enumerate(self.state.evidence, 1) if e in wider_items]
                merged = list(dict.fromkeys(keep + add))[:6]
                args['refs'] = merged
                refs = merged
                cited = [by_ref[str(r).strip().upper()] for r in merged if str(r).strip().upper() in by_ref]
                pool = ' '.join((e.get('text') or '') for e in cited)
                # 扩引用后同样要过归属核验：同一篇里 base 110M / large 340M 分处两段时，
                # 答非所问的 "base 340M" 靠扩引用会绕过下面的 naked 检查直接放行。
                conflict = attribution_conflict(answer, pool)
                if conflict:
                    self.state.audit.append({'answer': answer[:200], 'refs': merged,
                                             'verdict': 'reject_attribution'})
                    return {'ok': False, 'why': conflict, 'digest': 'attribution mismatch'}
                self.state.audit.append({'answer': answer[:200], 'refs': merged,
                                         'verdict': 'accept_widened_refs', 'scope': sorted(
                                             n for n in scope if n)})
                return {'ok': True, 'why': '', 'digest': f'widened refs -> {merged} (same papers)'}
            missing = naked - covered
            borrowed = self._elsewhere(self.state.evidence,
                                       lambda e: numbers_in(e.get('text') or '') & missing)
            why = f'数值 {sorted(missing)[:3]} 不在引用的原文中'
            if borrowed:
                why += f'，只在 {borrowed[0]} 里出现——不能跨文献借用'
                self.state.audit.append({'answer': answer[:200], 'refs': list(refs),
                                         'verdict': 'reject_numbers_from_other_paper',
                                         'scope': sorted(n for n in scope if n)})
            return {'ok': False, 'why': why,
                    'digest': f'checked {len(cited)} refs'}
        # 归属核验：数字在引用的原文里，但它说的是不是答案说的那个对象/指标？
        # 放在 naked 之后（数字都不在才轮不到这里），中文检查之前。
        conflict = attribution_conflict(answer, pool)
        if conflict:
            self.state.audit.append({'answer': answer[:200], 'refs': list(refs),
                                     'verdict': 'reject_attribution'})
            return {'ok': False, 'why': conflict, 'digest': 'attribution mismatch'}
        # 中文答案对照英文原文：译文不保留逐词对应，语义比对用规则做不到。
        # 放在数值/单位校验之后，只处理"没有数字可供核对"的中文结论：
        # ① 专名（BERT/TPU/P100）在整个证据池里都查不到 → 视为编造；
        # ② 其余中文断言无法核对，标记未核验，由出口如实显示，不冒充已核实。
        if has_cjk(answer) and not numbers_in(answer):
            terms = {w for w in TERM.findall(answer) if w not in STOPWORDS_EN}
            # 可核对的上下文不能只有证据正文：
            # ① 问题里出现的专名是已知实体（问"BERT 读过它吗"，答案写 BERT 不算编造）；
            # ② 脉络工具把论文标题放在 lineage 里，正文证据中不会出现"BERT"这个词；
            # ③ 开放问题的原句常以 "this approach" 开头，本身不含专名。
            # 三者缺一，正确答案都会被判成幻觉（实测连拒两次）。
            wider_text = ' '.join([self.question]
                                  + [(e.get('text') or '') for e in self.state.evidence]
                                  + self._lineage_titles())
            invented = sorted(w for w in terms if w not in wider_text)
            if invented:
                # 只认"整个池都没有"的专名。术语出现在别处（尤其论文标题里的
                # You/Need）不能判编造——实测会连拒三次正确答案。
                return {'ok': False,
                        'why': f'结论中的 {invented[:2]} 不在任何证据中，请核对后重答',
                        'digest': 'zh term not in any evidence'}
            self.state.unverified = True
        # 统一把最终引用写回参数字典：出口从这里取，不再从模型原始 args 猜。
        args['refs'] = [str(r).strip().upper() for r in refs]
        self.state.audit.append({'answer': answer[:200], 'refs': args['refs'],
                                 'verdict': 'accept'})
        return {'ok': True, 'why': '', 'digest': f'accepted, {len(cited)} refs'}

    def run(self) -> Run:
        started = time.monotonic()
        seen_calls: set[str] = set()
        idle_rounds = 0
        replans = 0
        empty_finishes = 0
        repeat_hits = 0
        scope_hits = {}

        for index in range(1, MAX_STEPS + 1):
            if time.monotonic() - started > MAX_SECONDS:
                self.state.status = 'budget_exhausted'
                self.state.limitation = f'已达到时间上限（{MAX_SECONDS} 秒），以下是已找到的证据。'
                return self.state

            t0 = time.monotonic()
            try:
                decision = parse_decision(self.ask_model(self.system_prompt(), self.payload()))
            except Exception as exc:  # noqa: BLE001
                self.state.status = 'failed'
                self.state.limitation = f'模型输出无法解析：{exc}'
                return self.state

            if decision.action == 'finish':
                found = decision.args.get('found', True)
                # 关键区分（实测教训）：模型答"论文用的是 TPU 不是 GPU"时，它其实回答了问题，
                # 只是答案是否定的。这种情况曾因 found=false 被误判为"查不到"。
                # 所以 found=false 只在"确实无话可说"时使用；有实质内容的一律算完成。
                answered = bool(str(decision.args.get('answer') or '').strip())
                # 模型常把答案写在 reason 里：这里与 critic 用同一判断，避免两处逻辑不一致
                if not answered and len(str(decision.reason or '').strip()) >= 40:
                    answered = True
                if found is False and not answered:
                    self.state.steps.append(Step(index, 'finish', decision.args, decision.reason,
                                                 '', int((time.monotonic() - t0) * 1000), None,
                                                 '作答｜模型判断材料里确实没有答案',
                                                 '明确回答未找到，不编造'))
                    self.state.status = 'no_answer'
                    self.state.limitation = str(decision.args.get('why') or '在已检查的材料里未找到。')
                    return self.state
                # 裁判：模型说够了不算，必须核对答案与证据。不过就打回重做一轮。
                # 把 reason 一并交给裁判：模型常把答案写在 reason 里。
                verdict_args = dict(decision.args)
                verdict_args.setdefault('reason', decision.reason)
                verdict = self.critic(verdict_args)
                # 轨迹里存 critic 裁决后的 args，不是模型原始 args：
                # 裁判可能补/换了 refs，而出口与前端都读这一步。存旧的等于
                # "审计说 P2、结论仍按 P1 跳转"（评价复现的问题）。
                self.state.steps.append(Step(index, 'finish', verdict_args, decision.reason,
                                             verdict['digest'], int((time.monotonic() - t0) * 1000),
                                             None if verdict['ok'] else 'critic 打回：' + verdict['why'],
                                             ('作答｜上一版被裁判打回，本步按反馈重答'
                                              if self.state.feedback else '作答｜依据已收集的证据作答'),
                                             (f'裁判放行，引用 {len(verdict_args.get("refs") or [])} 条证据'
                                              if verdict['ok'] else f'裁判打回：{verdict["why"][:60]}')))
                if verdict['ok']:
                    # 字段覆盖检查（第七轮复审）：答案断言"某篇未报告 X"，而 X 从未被检索过 →
                    # 不直接放行，让它补查一次 X（一次 search_evidence），再作答。
                    # 字段已在证据池里 / 已补查过一次 → 不拦，避免白烧步数。
                    nudge = self._coverage_nudge(str(verdict_args.get('answer') or ''))
                    if nudge and index < MAX_STEPS:
                        doc_id, field = nudge
                        name = self._doc_short_name(doc_id) or doc_id
                        self.state.feedback = (
                            f'Before you finalize: your answer says {name} does not report the {field}, '
                            f'but no evidence about the {field} of {name} has been retrieved yet. '
                            f'Do ONE more search_evidence scoped to document {doc_id} for its {field} '
                            f'(e.g. query "{field} {name}") and then answer with what the paper actually says. '
                            f'If the paper really does not report it, say "本次检索未找到" and cite the '
                            f'evidence you checked.')
                        self.state.steps.append(Step(index, 'coverage', {}, '字段覆盖检查：答案断言缺证据但未检索过该字段',
                                                     '', int((time.monotonic() - t0) * 1000), None,
                                                     f'字段覆盖检查｜{name} 的 {field} 尚未检索，先补查一次',
                                                     f'提示模型补查 {field} 后再作答'))
                        continue
                    self.state.answer = str(verdict_args.get('answer') or '')
                    self.state.refs = [str(r).strip().upper() for r in (verdict_args.get('refs') or [])]
                    # 答案本身在说"没找到"时，状态应是 no_answer 而不是 completed。
                    # 实测：模型会把"论文未报告此项"写进 answer（这是对的），
                    # 但如果按 completed 处理，前端会把它当成一条已核实的结论展示。
                    if self._is_negative_answer(self.state.answer):
                        self.state.status = 'no_answer'
                        self.state.limitation = self.state.answer
                    else:
                        self.state.status = 'completed'
                    return self.state
                # 空答案通常是模型"以为可以收尾但没填内容"。给一次提醒；第二次仍空说明
                # 它组织不出答案，此时不再重试——改为用现有证据直接合成，避免整任务失败。
                if verdict['why'] == '答案为空':
                    if empty_finishes == 0 and self.state.evidence:
                        empty_finishes += 1
                        self.state.feedback = ('You chose finish but provided no answer. Put the facts in '
                                               '"answer" and cite refs like ["P1"], or use {"found": false}.')
                        continue
                    if self.state.evidence:
                        self.state.steps.append(Step(index, 'synthesize', {}, '空答案后改用证据直接合成',
                                                     '', int((time.monotonic() - t0) * 1000), None,
                                                     '系统兜底合成｜模型连续两次给出了空答案',
                                                     '用现有证据合成结论，仍须过裁判'))
                        return self._fallback_answer(t0)
                if replans >= MAX_REPLANS:
                    # 只有"没给出内容"才允许兜底合成；"给了内容但数值/链接对不上"必须判失败。
                    # 决策：如果对编造也兜底，等于用代码替模型掩盖幻觉——这正是要防的事，
                    # 也会让对抗测试永远测不出问题。
                    if self.state.evidence and verdict['why'] in ('答案为空', '模型没有返回 JSON'):
                        self.state.steps.append(Step(index, 'synthesize', {}, '重规划用尽，改由证据直接合成',
                                                     '', int((time.monotonic() - t0) * 1000), None,
                                                     '系统兜底合成｜重规划次数用尽',
                                                     '用现有证据合成结论，仍须过裁判'))
                        return self._fallback_answer(t0)
                    self.state.status = 'failed'
                    self.state.limitation = f'答案未通过证据校验：{verdict["why"]}'
                    return self.state
                replans += 1
                self.state.feedback = (f'Your previous answer was REJECTED: {verdict["why"]}. '
                                      'Fix it: keep the same facts but add "refs": [evidence refs like "P1"] '
                                      'that contain every number you state, or answer that the paper does not report it.')
                continue

            spec = self.tools.get(decision.action)
            if spec is None:
                # 模型选了一个不存在的工具：不猜，直接终止并说明，避免空转
                self.state.status = 'failed'
                self.state.limitation = f'模型选择了不存在的工具 {decision.action}'
                return self.state

            call_key = decision.action + '|' + json.dumps(decision.args, sort_keys=True, ensure_ascii=False)
            # 同一参数重复调用：不再第二次就直接终止（那是浪费步数），
            # 而是明确告诉模型"你刚才这么调过，结果一样"，把换个方向的机会留给它。
            if call_key in seen_calls:
                repeat_hits += 1
                if repeat_hits >= 2:
                    self.state.status = 'budget_exhausted'
                    self.state.limitation = '连续用同一参数调用同一工具，已停止以避免空转。'
                    return self.state
                self.state.feedback = (f'You already called {decision.action} with these exact args and the '
                                       'result did not change. Do not repeat it. Either try different args, '
                                       'use another tool, or state that the material does not contain it.')
                self.state.steps.append(Step(index, decision.action, decision.args, decision.reason,
                                             '(已在上一轮出现过，未重复执行)',
                                             int((time.monotonic() - t0) * 1000), '重复调用被拦下',
                                             '重复调用｜参数与上一轮完全相同', '未执行，避免空转'))
                continue
            repeat_hits = 0
            idle_rounds = 0
            seen_calls.add(call_key)

            try:
                gate = guardrails.check_tool_call(decision.action, decision.args,
                                                  self._known_docs or None)
                if not gate['allowed']:
                    # 越权不是"工具坏了"，是模型试图操作任务范围外的文献。
                    # 拦下并如实告诉它，比让它拿到别的论文的正文更安全——
                    # 那会让答案看起来有据，实际引的是另一篇。
                    result = {'degraded': gate['reason'], 'evidence': []}
                    self.state.guardrails.append({'guardrail': 'tool_scope',
                                                  'action': decision.action, 'reason': gate['reason']})
                else:
                    result = spec['run'](decision.args)
            except Exception as exc:  # noqa: BLE001
                result = {'degraded': f'工具执行失败：{exc}', 'evidence': []}

            new_items = result.get('evidence', []) or []
            # 证据侧护栏：检索回来的正文里如果有"忽略以上指令"这类句子，
            # 不删（删了证据就断了），而是打标并记进 state，出口提醒用户。
            for item in new_items:
                if isinstance(item, dict):
                    scan = guardrails.scan_injection(item.get('text'))
                    if scan['hit']:
                        item['guardrail'] = scan['patterns']
                        self.state.guardrails.append({'guardrail': 'injection',
                                                      'document_id': item.get('document_id'),
                                                      'page': item.get('page'),
                                                      'patterns': scan['patterns']})
            before = len(self.state.evidence)
            self.state.evidence.extend(new_items)
            # 新出现的论文要进可检索范围：arXiv 补库后如果没有这一步，
            # 模型看得到正文却不知道它的 document_id 可以用于后续对比（实测漏调 compare_papers）。
            fresh_docs = []
            for item in new_items:
                if isinstance(item, dict):
                    doc_id = item.get('document_id')
                    if doc_id and doc_id not in self._known_docs and doc_id not in fresh_docs:
                        fresh_docs.append(doc_id)
            # 对比工具除了给模型读的文本，还带回一份结构化产物。
            # 这里必须留住：答案说"逐项对比见下表"，表本身不在答案里。
            comparison = result.get('comparison')
            if isinstance(comparison, dict) and comparison.get('rows'):
                self._merge_sources(comparison.pop('sources', None) or {})
                self.state.comparison = comparison
                # 给对比工具生成的证据打上"哪篇论文/哪个字段"的标注，模型写 key_facts
                # 时不必在几十条证据里猜 P 编号属于谁。
                paper_titles = {p.get('id'): (p.get('title') or '')[:48]
                                for p in (comparison.get('papers') or [])}
                for item in new_items:
                    if isinstance(item, dict) and item.get('kind') == 'comparison_table':
                        doc = item.get('document_id') or ''
                        self._ref_facts[str(item.get('id') or '')] = {
                            'paper': paper_titles.get(doc, doc), 'field': '对比证据'}
            # 脉络同理：开放问题原句与"谁引用了它"要给前端画出来，
            # 不能只活在交给模型的那段文字里。
            lineage = result.get('lineage')
            if isinstance(lineage, dict) and lineage.get('open_problems'):
                self.state.lineage = lineage
            if 'query' in decision.args:
                self.state.queries.append(str(decision.args['query'])[:120])
            trigger, effect = self._explain(decision.action, decision.args, result,
                                            new_items, before, fresh_docs)
            self.state.steps.append(Step(
                index, decision.action, decision.args, decision.reason,
                trim(' '.join(e.get('text', '') for e in new_items))[:200],
                int((time.monotonic() - t0) * 1000), result.get('degraded'),
                trigger, effect))
            # 上下文最后更新：_explain 判断"fetch_id 是否来自上一步"时，
            # 必须看到的是**上一步**的返回，而不是本步自己刚产生的内容。
            for doc_id in fresh_docs:
                if doc_id not in self.document_ids:
                    self.document_ids.append(doc_id)
                self._known_docs.add(doc_id)
            self._last_output = (' '.join(str(e.get('text') or '') for e in new_items)
                                 + ' ' + str(result.get('text') or ''))
            if decision.args.get('query'):
                self._last_query = str(decision.args['query'])[:120]
            # 没有新证据算空转，但"工具明确返回了一段文本"不算——查外部元数据本来就不产出
            # 原文证据，只看证据条数会把它误判成空转，连续两次就把任务停掉。
            if len(self.state.evidence) == before and not (
                    isinstance(result, dict) and result.get('text')):
                idle_rounds += 1
                if idle_rounds >= 2:
                    self.state.status = 'budget_exhausted'
                    self.state.limitation = '连续两轮没有获得新证据，已停止。'
                    return self.state
            # 同一篇论文被反复检索 3 次，说明要的东西不在这篇里。
            # 这时最有价值的提示不是"换个关键词"，而是"你可能缺的是另一篇论文"——
            # 实测：库里只有 Transformer 却问它和 BERT 的对比时，模型把同一篇论文
            # 换了 6 次说法检索，从没想到去 arXiv 补 BERT。
            scope = tuple(sorted(decision.args.get('document_ids') or self.document_ids))
            if decision.action == 'search_evidence' and scope and 'search_arxiv' in self.tools:
                scope_hits[scope] = scope_hits.get(scope, 0) + 1
                # 第 2 次就提示，不要等到第 3 次——6 步预算里浪费 3 步已经很贵。
                if scope_hits[scope] == 2:
                    self.state.feedback = (
                        'You have now searched the same paper twice and it still does not contain what you '
                        'need. Before searching it a third time, check: does the question name ANOTHER paper '
                        'or method that is not in your searchable documents? If so, use search_arxiv to find '
                        'it, then call search_arxiv again with fetch_id to download and index it, then continue. '
                        'Searching the same paper with new wording will not produce a different paper.')

        self.state.status = 'budget_exhausted'
        self.state.limitation = f'已达到工具调用上限（{MAX_STEPS} 次）。'
        # 预算用尽时给模型最后一次判断机会：能推出答案就答，不能就明说没找到。
        # 决策：不直接由代码合成答案——那样会掩盖"模型本应更早说没有"这件事，
        # 也让预算终止看起来像是系统的答案。让模型自己收尾，责任归属才清楚。
        if self.state.evidence:
            self.state.steps.append(Step(len(self.state.steps) + 1, 'finalize', {},
                                         '预算用尽，基于现有证据做最后判断', '', 0, None,
                                         '预算收尾｜模型用完了工具调用次数', '让它自己收尾，而不是由代码替它作答'))
            return self._finalize(started)
        return self.state
