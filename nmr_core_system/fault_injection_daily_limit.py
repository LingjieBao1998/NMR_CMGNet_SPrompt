#!/usr/bin/env python3
"""每日分子配额（10000/用户/天）的故障注入验证。

流程：
  1. 给 deploy_smoke 造一个 total_count=9999 的今日合成任务；
  2. 经公网地址提交 2 分子 CSV → 预期 400 + 配额提示（9999+2 > 10000）；
  3. 删除合成任务后重复提交 → 预期受理成功；
  4. 清理本次测试任务。

容器内运行：
    BASE=http://118.31.69.203:8888 python /app/nmr_core_system/fault_injection_daily_limit.py

作者：ZCode（Claude），2026-12-07
"""
import os
import re
import sys
import uuid

import requests

import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'nmr_core_system.settings')
django.setup()

from core_detection.models import NMRTask  # noqa: E402
from django.contrib.auth.models import User  # noqa: E402

BASE = os.environ.get('BASE', 'http://118.31.69.203:8888').rstrip('/')
UA = {'User-Agent': 'daily-limit-test'}
CSV = ('id,NMR\n'
       '1,"175.4, 164.8, 152.66, 152.1, 141.7, 134.8, 133.5, 132.5, 132.4, 128.8, '
       '122.9, 120.9, 120.9, 118.8, 114.4, 114.3, 108.9, 39.7, 10.1"\n'
       '2,"176.8, 165.9, 155.8, 148.0, 140.1, 130.16, 127.7, 127.5, 122.1, 122.1, '
       '121.1, 118.2, 115.81, 112.7, 106.9, 99.23, 39.7, 9.7"\n')

user = User.objects.get(username='deploy_smoke@test.local')
sentinel = NMRTask.objects.create(
    task_id=f'LIMITINJ_{uuid.uuid4().hex[:8]}',
    task_name='daily_limit_sentinel',
    task_type='single_molecule',
    status='completed',
    total_count=9999, positive_count=0, progress_percentage=100,
    parameters={'model_selection': 'cmgnet_sprompt'},
    submitted_by=user,
)
print('sentinel created: total_count=9999 (today)')

s = requests.Session()
r = s.get(BASE + '/login/', headers=UA, timeout=15)
tok = re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)", r.text).group(1)
s.post(BASE + '/login/',
       data={'csrfmiddlewaretoken': tok, 'username': 'deploy_smoke@test.local',
             'password': 'Smoke_2026_Test!'},
       headers={'Referer': BASE + '/login/'}, timeout=15)


def submit():
    tok = re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)",
                    s.get(BASE + '/submission/', headers=UA, timeout=15).text).group(1)
    return s.post(BASE + '/submission/',
                  data={'task_name': 'daily_limit_test', 'task_type': 'single_molecule',
                        'input_nmr': '', 'email': '', 'user_name': '',
                        'model_selection': 'cmgnet_sprompt',
                        'xgboost_threshold': '0.5', 'topk': '10',
                        'csrfmiddlewaretoken': tok},
                  files={'input_file': ('limit_test.csv', CSV, 'text/csv')},
                  headers={**UA, 'Referer': BASE + '/submission/'}, timeout=30)


# 1) 超限路径：9999 + 2 > 10000 → 400
r = submit()
ok_reject = (r.status_code == 400 and 'Daily molecule limit' in r.text)
print(f'[{"OK " if ok_reject else "BAD"}] 超限提交被拒: HTTP {r.status_code} | {r.json().get("error", r.text[:120])}')

# 2) 清掉哨兵后同请求应成功
sentinel.delete()
r = submit()
js = r.json() if r.headers.get('Content-Type', '').startswith('application/json') else {}
ok_pass = js.get('success') is True
print(f'[{"OK " if ok_pass else "BAD"}] 配额内提交受理: HTTP {r.status_code} task_id={js.get("task_id")}')
if ok_pass:
    NMRTask.objects.filter(task_id=js['task_id']).delete()
    print('测试任务已清理')

sys.exit(0 if (ok_reject and ok_pass) else 1)
