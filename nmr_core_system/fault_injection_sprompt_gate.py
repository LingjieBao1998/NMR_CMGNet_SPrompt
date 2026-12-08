#!/usr/bin/env python3
"""验证 cmgnet_sprompt 模式的 XGBoost 门控（用户 2026-12-08 要求）。

同一份 2 分子 CSV 提交两次：
  A. threshold=0.999 → XGBoost 必判负 → 不跑 CMGNet 生成（predictions 空、
     带 generation_skipped='xgboost_negative'），耗时应显著短于 B；
  B. threshold=0.1 → XGBoost 必判正 → 正常生成候选 SMILES。

容器内运行：
    BASE=http://118.31.69.203:8888 python /app/nmr_core_system/fault_injection_sprompt_gate.py

作者：ZCode（Claude），2026-12-08
"""
import os
import re
import sys
import time

import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'nmr_core_system.settings')
django.setup()

import requests  # noqa: E402

from core_detection.models import NMRTask  # noqa: E402

BASE = os.environ.get('BASE', 'http://118.31.69.203:8888').rstrip('/')
UA = {'User-Agent': 'gate-test'}
CSV = ('id,NMR\n'
       '1,"175.4, 164.8, 152.66, 152.1, 141.7, 134.8, 133.5, 132.5, 132.4, 128.8, '
       '122.9, 120.9, 120.9, 118.8, 114.4, 114.3, 108.9, 39.7, 10.1"\n'
       '2,"176.8, 165.9, 155.8, 148.0, 140.1, 130.16, 127.7, 127.5, 122.1, 122.1, '
       '121.1, 118.2, 115.81, 112.7, 106.9, 99.23, 39.7, 9.7"\n')

s = requests.Session()
r = s.get(BASE + '/login/', headers=UA, timeout=15)
tok = re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)", r.text).group(1)
s.post(BASE + '/login/',
       data={'csrfmiddlewaretoken': tok, 'username': 'deploy_smoke@test.local',
             'password': 'Smoke_2026_Test!'},
       headers={'Referer': BASE + '/login/'}, timeout=15)


def submit(threshold, name):
    tok = re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)",
                    s.get(BASE + '/submission/', headers=UA, timeout=15).text).group(1)
    r = s.post(BASE + '/submission/',
               data={'task_name': name, 'task_type': 'single_molecule',
                     'input_nmr': '', 'email': '', 'user_name': '',
                     'model_selection': 'cmgnet_sprompt',
                     'xgboost_threshold': str(threshold), 'topk': '10',
                     'csrfmiddlewaretoken': tok},
               files={'input_file': ('gate.csv', CSV, 'text/csv')},
               headers={**UA, 'Referer': BASE + '/submission/'}, timeout=30)
    return r.json()['task_id']


def wait_completed(task_id, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = s.get(f'{BASE}/api/task-status/{task_id}/', headers=UA, timeout=20).json()
        if st['status'] in ('completed', 'failed'):
            return st
        time.sleep(5)
    raise TimeoutError(task_id)


failed = []
task_ids = []
for label, threshold in (('A 负样本门控', 0.999), ('B 正样本生成', 0.1)):
    tid = submit(threshold, f'gate_test_{label[0]}')
    task_ids.append(tid)
    st = wait_completed(tid)
    rd = (st.get('result_data') or {}).get('sample_results', [])
    print(f'--- {label} (threshold={threshold}) status={st["status"]} '
          f'duration={st.get("processing_duration")}s ---')
    for i, sample in enumerate(rd, 1):
        xg = sample.get('xgboost', {})
        sp = sample.get('cmgnet_sprompt', {})
        prob = xg.get('probability')
        if threshold == 0.999:
            ok = (prob is not None and prob < 0.999
                  and sp.get('generation_skipped') == 'xgboost_negative'
                  and sp.get('predictions') == [])
        else:
            ok = (prob is not None and prob >= 0.1
                  and len(sp.get('predictions', [])) > 0
                  and 'generation_skipped' not in sp)
        print(f'  [ {"OK " if ok else "BAD"} ] 分子{i}: p={prob} '
              f'skipped={sp.get("generation_skipped")} '
              f'candidates={len(sp.get("predictions", []))}')
        if not ok:
            failed.append(f'{label}-molecule{i}')

NMRTask.objects.filter(task_id__in=task_ids).delete()
print('测试任务已清理')
sys.exit(1 if failed else 0)
