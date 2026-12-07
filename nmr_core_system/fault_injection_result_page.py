#!/usr/bin/env python3
"""结果页容错修复的故障注入验证。

构造与 2026-12-07 事故存量数据相同形状的"坏结果"任务（predictor 全部为
{'error': ...}），登录后访问两种模式的结果页，预期 200（修复前 500），
结束清理合成任务。

容器内运行：
    BASE=http://localhost:8888 python /app/nmr_core_system/fault_injection_result_page.py

作者：ZCode（Claude），2026-12-07
"""
import os
import re
import sys
import uuid

import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'nmr_core_system.settings')
django.setup()

from core_detection.models import NMRTask
from django.contrib.auth.models import User

BASE = os.environ.get('BASE', 'http://localhost:8888').rstrip('/')
UA = {'User-Agent': 'fault-injection'}

# 与事故存量数据同形：每个 predictor 槽位都是 error dict（修复前的实况）
BROKEN_SAMPLE = {
    'nmr_shifts': [176.49, 166.02, 153.61],
    'xgboost': {'error': 'XGBoost predictor unavailable'},
    'cmgnet_frag': {'error': 'CMGNet-Frag unavailable'},
    'cmgnet_smiles': {'error': 'CMGNet-SMILES unavailable'},
    'cmgnet_sprompt': {'error': 'SPrompt generation failed'},
    'integrated_decision': {'is_core_molecule': False, 'final_prediction': 'non_core_molecule',
                            'confidence': 0.0, 'method': 'cmgnet_sprompt'},
    'cmgnet_sprompt_predictions': [],
}

user = User.objects.get(username='deploy_smoke@test.local')
made = []
for mode in ('cmgnet_sprompt', 'ensemble'):
    t = NMRTask.objects.create(
        task_id=f'FAULTINJ_{uuid.uuid4().hex[:8]}',
        task_name=f'fault_injection_{mode}',
        task_type='single_molecule',
        status='completed',
        total_count=1, positive_count=0, progress_percentage=100,
        parameters={'model_selection': mode},
        result_data={'batch_mode': True, 'total_samples': 1,
                     'sample_results': [dict(BROKEN_SAMPLE)],
                     'overall_positive_rate': 0.0},
        submitted_by=user,
    )
    made.append(t)
    print(f'created {t.task_id} mode={mode}')

import requests  # noqa: E402

s = requests.Session()
r = s.get(BASE + '/login/', headers=UA, timeout=15)
tok = re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)", r.text).group(1)
s.post(BASE + '/login/',
       data={'csrfmiddlewaretoken': tok, 'username': 'deploy_smoke@test.local',
             'password': 'Smoke_2026_Test!'},
       headers={'Referer': BASE + '/login/'}, timeout=15)

failed = False
for t in made:
    r = s.get(f'{BASE}/task/{t.task_id}/result/', headers=UA, timeout=20)
    ok = r.status_code == 200
    print(f'[{ "OK " if ok else "BAD"}] result page {t.task_id} mode={t.parameters.get("model_selection")}: {r.status_code}')
    if not ok:
        failed = True

# 清理合成任务
NMRTask.objects.filter(task_id__in=[t.task_id for t in made]).delete()
print('synthetic tasks deleted')
sys.exit(1 if failed else 0)
