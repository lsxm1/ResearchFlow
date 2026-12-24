"""让模型逐条判断：词面判据判 solved 的这三条，后继论文是否真的做掉了它。"""
import json
import sys

sys.path.insert(0, 'backend')
from app.agent import call_model

with open('/tmp/fw_solved_word.json', encoding='utf-8') as fh:
    cases = json.load(fh)
for c in cases:
    prompt = {
        'idea': c['idea'],
        'evidence': c['evidence'],
        'evidence_title': c['evidence_title'],
    }
    ans = call_model(
        'You judge whether a later paper actually did the specific work that an earlier paper listed as future work. '
        'Read the idea sentence and the candidate evidence sentence from the later paper. '
        'Return ONLY JSON: {"match": true|false, "confidence": "high"|"medium"|"low", "why": "<20 words>"}. '
        'true only if the evidence sentence reports the later paper ITSELF doing the SAME specific thing the idea asks for.',
        prompt)
    print('==', c['idea_title'][:32], '->', c['evidence_title'][:32])
    print('   idea:', c['idea'][:150])
    print('   evid:', c['evidence'][:150])
    print('   MODEL:', json.dumps(ans, ensure_ascii=False)[:200])
