#!/usr/bin/env python3
"""详情页 Votes 门控验证：Votes 仅在 ensemble_voting 模式渲染。

容器内运行：
    BASE=http://118.31.69.203:8888 python /app/nmr_core_system/fault_injection_votes_gate.py

作者：ZCode（Claude），2026-12-08
"""
import os
import re
import sys
import uuid

import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'nmr_core_system.settings')
django.setup()

import requests  # noqa: E402

from core_detection.models import NMRTask  # noqa: E402
from django.contrib.auth.models import User  # noqa: E402

BASE = os.environ.get('BASE', 'http://118.31.69.203:8888').rstrip('/')
UA = {'User-Agent': 'votes-gate-test'}

CASES = [
    # (task_name, integrated_decision, 期望详情页含 "Votes:")
    ('sprompt_votes_gate', {'is_core_molecule': False, 'final_prediction': 'non_core_molecule',
                            'confidence': 0.4, 'method': 'cmgnet_sprompt'}, False),
    ('ensemble_votes_gate', {'is_core_molecule': True, 'final_prediction': 'core_molecule',
                             'confidence': 0.66, 'method': 'ensemble_voting',
                             'total_votes': 3, 'positive_votes': 2}, True),
]

user = User.objects.get(username='deploy_smoke@test.local')
s = requests.Session()
r = s.get(BASE + '/login/', headers=UA, timeout=15)
tok = re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)", r.text).group(1)
s.post(BASE + '/login/',
       data={'csrfmiddlewaretoken': tok, 'username': 'deploy_smoke@test.local',
             'password': 'Smoke_2026_Test!'},
       headers={'Referer': BASE + '/login/'}, timeout=15)

made = []
failed = False
for name, decision, expect_votes in CASES:
    t = NMRTask.objects.create(
        task_id=f'VOTESGATE_{uuid.uuid4().hex[:8]}',
        task_name=name, task_type='single_molecule', status='completed',
        total_count=1, positive_count=1, progress_percentage=100,
        parameters={'model_selection': decision['method']},
        result_data={'batch_mode': True, 'total_samples': 1,
                     'sample_results': [{'integrated_decision': decision,
                                         'xgboost': {'probability': 0.4},
                                         'cmgnet_sprompt': {'predictions': []}}]},
        submitted_by=user,
    )
    made.append(t.task_id)
    html = s.get(f'{BASE}/task/{t.task_id}/', headers=UA, timeout=20).text
    has_votes = 'Votes:' in html
    ok = (has_votes == expect_votes)
    print(f'[{"OK " if ok else "BAD"}] {name} (method={decision["method"]}): '
          f'页面含 Votes={has_votes}，期望={expect_votes}')
    if not ok:
        failed = True

NMRTask.objects.filter(task_id__in=made).delete()
print('synthetic tasks deleted')
sys.exit(1 if failed else 0)
