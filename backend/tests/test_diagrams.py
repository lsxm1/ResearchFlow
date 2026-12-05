"""TikZ / Graphviz / Mermaid 生成的测试。

重点不在"能输出字符串"，而在**输出能被工具吃下去**：
LaTeX 转义错一个字符，整份 tikzpicture 就编译不过；节点名带了连字符，
TikZ 直接报错。这几条都是"看起来生成了、实际用不了"的失败方式。
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import diagrams  # noqa: E402

NODES = [
    {'id': 'a', 'label': 'Attention Is All You Need', 'weight': 0.52},
    {'id': 'b', 'label': 'BERT & GPT_2: beta_1 % of $100', 'weight': 0.21},
    {'id': 'c', 'label': 'Longformer', 'weight': 0.11},
]
EDGES = [
    {'source': 'a', 'target': 'b'},
    {'source': 'b', 'target': 'a'},   # 反向重复边
    {'source': 'a', 'target': 'c'},
    {'source': 'a', 'target': '不存在'},  # 悬空边应被丢弃
]


class TikzEscapeTest(unittest.TestCase):
    def test_special_characters_are_escaped(self):
        text = diagrams.render(NODES, EDGES, 'tikz')['text']
        self.assertIn(r'BERT \& GPT\_2: beta\_1 \% of \$100', text)
        # 未转义的裸字符一旦出现，编译就会失败
        body = text.split(r'\begin{tikzpicture}')[1]
        self.assertNotIn(' & ', body.replace(r'\&', ''))
        self.assertNotIn('_2', body.replace(r'\_', ''))

    def test_node_identifiers_are_latex_safe(self):
        text = diagrams.render(NODES, EDGES, 'tikz')['text']
        # 节点名只能是 n1..nN：arXiv 编号带点和连字符，直接当节点名 TikZ 会报错
        names = set(re.findall(r'\((n\d+)\)', text))
        self.assertEqual(names, {'n1', 'n2', 'n3'})

    def test_core_node_is_centred_by_weight(self):
        text = diagrams.render(NODES, EDGES, 'tikz')['text']
        self.assertIn(r'\node[core] (n1) at (0,0)', text)

    def test_chinese_labels_ask_for_ctex(self):
        nodes = [{'id': 'x', 'label': '注意力机制', 'weight': 1}]
        text = diagrams.render(nodes, [], 'tikz')['text']
        self.assertIn('ctex', text, '中文标签必须提示用 xelatex + ctex，否则编译失败')

    def test_output_does_not_need_external_tikz_libraries(self):
        text = diagrams.render(NODES, EDGES, 'tikz')['text']
        # 只用 TikZ 自带的库，评委机器上装不上第三方包也画得出来
        self.assertNotIn('tikz-network', text)
        self.assertNotIn('dot2texi', text)


class GraphAndMermaidTest(unittest.TestCase):
    def test_duplicate_and_dangling_edges_are_dropped(self):
        result = diagrams.render(NODES, EDGES, 'mermaid')
        self.assertEqual(result['edges'], 2, '反向重复边与悬空边都不该画出来')

    def test_dot_quotes_labels(self):
        nodes = [{'id': 'a', 'label': 'A "quoted" title', 'weight': 1}]
        text = diagrams.render(nodes, [], 'dot')['text']
        self.assertIn(r'A \"quoted\" title', text)

    def test_mermaid_strips_brackets_that_break_labels(self):
        nodes = [{'id': 'a', 'label': 'Notice [11] and [12]', 'weight': 1}]
        text = diagrams.render(nodes, [], 'mermaid')['text']
        self.assertNotIn('[11]', text, '裸方括号会截断 Mermaid 节点文字')

    def test_unknown_format_is_rejected(self):
        with self.assertRaises(ValueError):
            diagrams.render(NODES, EDGES, 'svg')

    def test_empty_graph_is_rejected(self):
        with self.assertRaises(ValueError):
            diagrams.render([], [], 'tikz')


class LimitsTest(unittest.TestCase):
    def test_large_graph_is_truncated_with_a_notice(self):
        nodes = [{'id': str(i), 'label': f'Paper {i}', 'weight': 1 / (i + 1)} for i in range(90)]
        edges = [{'source': str(i), 'target': str(i + 1)} for i in range(89)]
        text = diagrams.render(nodes, edges, 'tikz')['text']
        self.assertIn(f'截断为前 {diagrams.MAX_NODES} 个', text)
        self.assertEqual(len(set(re.findall(r'\((n\d+)\)', text))), diagrams.MAX_NODES)


class CitationGraphTest(unittest.TestCase):
    def test_builds_from_real_graph_shape(self):
        graph = {
            'nodes': [
                {'id': 'd1', 'title': 'Transformer', 'pagerank': 0.5, 'role': 'foundation'},
                {'id': 'd2', 'title': 'BERT', 'pagerank': 0.2, 'role': 'member'},
            ],
            'edges': [{'source': 'd1', 'target': 'd2'}],
        }
        result = diagrams.from_citation_graph(graph, 'dot')
        self.assertEqual(result['nodes'], 2)
        self.assertEqual(result['edges'], 1)
        self.assertIn('Transformer', result['text'])


if __name__ == '__main__':
    unittest.main()
