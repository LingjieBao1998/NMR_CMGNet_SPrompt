#!/usr/bin/env python3
"""验证 SPrompt 结果表已去掉 XGBoost Probability 列（用户 2026-12-08 要求）。

容器内运行：
    BASE=http://118.31.69.203:8888 python /app/nmr_core_system/fault_injection_sprompt_column.py

预期：候选表只剩 Rank / SMILES Structure / Has Core 三列（页面中
xgboost_probability 的 data-i18n 只剩汇总区 1 处），徽章文案为 Scaffold Found。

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
UA = {'User-Agent': 'col-remove-test'}

preds = [
    {'rank': 1, 'smiles': 'CC(=O)OC1=CC=CC=C1C(=O)O', 'is_valid': True,
     'has_core_structure': True, 'xgboost_probability': 0.7, 'core_atom_indices': [1, 2]},
    {'rank': 2, 'smiles': 'CN1C=NC2=C1C(=O)N(C)C(=O)N2C', 'is_valid': True,
     'has_core_structure': False, 'xgboost_probability': 0.3, 'core_atom_indices': []},
]
user = User.objects.get(username='deploy_smoke@test.local')
t = NMRTask.objects.create(
    task_id=f'COLRM_{uuid.uuid4().hex[:8]}',
    task_name='column_removal_test', task_type='single_molecule', status='completed',
    total_count=1, positive_count=1, progress_percentage=100,
    parameters={'model_selection': 'cmgnet_sprompt'},
    result_data={'batch_mode': True, 'total_samples': 1,
                 'sample_results': [{'integrated_decision': {
                     'is_core_molecule': True, 'final_prediction': 'core_molecule',
                     'confidence': 0.7, 'method': 'cmgnet_sprompt'},
                     'xgboost': {'probability': 0.7, 'is_core_molecule': True,
                                 'prediction': 'core_molecule'},
                     'cmgnet_sprompt': {'predictions': preds}}],
                 'overall_positive_rate': 1.0},
    submitted_by=user,
)

s = requests.Session()
r = s.get(BASE + '/login/', headers=UA, timeout=15)
tok = re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)", r.text).group(1)
s.post(BASE + '/login/',
       data={'csrfmiddlewaretoken': tok, 'username': 'deploy_smoke@test.local',
             'password': 'Smoke_2026_Test!'},
       headers={'Referer': BASE + '/login/'}, timeout=15)
html = s.get(f'{BASE}/task/{t.task_id}/result/', headers=UA, timeout=20).text

checks = [
    ('候选表表头无 XGBoost Probability 列',
     '<th data-i18n="xgboost_probability">XGBoost Probability</th>' not in html),
    ('汇总区 XGBoost Probability 保留（全页 data-i18n 恰 1 处）',
     html.count('data-i18n="xgboost_probability"') == 1),
    ('空态 colspan=3', 'colspan="3"' in html and 'colspan="4"' not in html),
    ('DataTables 列定义 3 列', "{ width: '20%' }    // Has Core" in html),
    ('徽章显示 Scaffold Found/No Scaffold',
     'Yes (Scaffold Found)' in html and 'No Scaffold' in html),
]
NMRTask.objects.filter(task_id=t.task_id).delete()

failed = False
for name, ok in checks:
    print(f'[{"OK " if ok else "BAD"}] {name}')
    if not ok:
        failed = True
sys.exit(1 if failed else 0)
