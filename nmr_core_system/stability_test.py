#!/usr/bin/env python3
"""gpu05 服务稳定性测试（全部走公网链路 http://118.31.69.203:8888，含隧道）。

阶段：
  1. 并发页面扫描：10 线程 × 100 请求（登录态各主要页面/API/静态资源）
  2. 队列压力：一次性提交 8 个预测任务（每任务 2 分子），排队串行处理
     （celery --concurrency=1），验证全部完成且正样本各产出 10 候选
  3. 一致性：同一分子提交两次，XGBoost 概率应完全一致（固定随机种子）
  4. 混合负载：阶段 2 进行期间，后台线程持续轮询 /api/queue-stats
输出：各阶段统计 + 失败明细；退出码 0=全部通过。

本机运行（依赖 requests）：
    python3 nmr_core_system/stability_test.py

作者：ZCode（Claude），2026-12-08
"""
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

BASE = 'http://118.31.69.203:8888'
UA = {'User-Agent': 'stability-test'}
PASSWORD = 'Smoke_2026_Test!'
CSV2 = ('id,NMR\n'
        '1,"175.4, 164.8, 152.66, 152.1, 141.7, 134.8, 133.5, 132.5, 132.4, 128.8, '
        '122.9, 120.9, 120.9, 118.8, 114.4, 114.3, 108.9, 39.7, 10.1"\n'
        '2,"176.8, 165.9, 155.8, 148.0, 140.1, 130.16, 127.7, 127.5, 122.1, 122.1, '
        '121.1, 118.2, 115.81, 112.7, 106.9, 99.23, 39.7, 9.7"\n')
CSV1 = ('id,NMR\n'
        '1,"175.4, 164.8, 152.66, 152.1, 141.7, 134.8, 133.5, 132.5, 132.4, 128.8, '
        '122.9, 120.9, 120.9, 118.8, 114.4, 114.3, 108.9, 39.7, 10.1"\n')

failures = []


def fail(name, detail=''):
    failures.append(f'{name}: {detail}')
    print(f'  [FAIL] {name} {detail}')


def csrf(sess, path):
    r = sess.get(BASE + path, headers=UA, timeout=30)
    return re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)", r.text).group(1)


import re  # noqa: E402

# ST_THRESHOLD=0.999 可把全部分子判负，测"跳过生成"路径的稳定性（用户 2026-12-08）
THRESHOLD = float(os.environ.get('ST_THRESHOLD', '0.5'))
PREFIX = os.environ.get('ST_PREFIX', 'stability')

print('登录...', flush=True)
s = requests.Session()
tok = csrf(s, '/login/')
r = s.post(BASE + '/login/', data={'csrfmiddlewaretoken': tok, 'username': 'deploy_smoke@test.local',
                                   'password': PASSWORD},
           headers={**UA, 'Referer': BASE + '/login/'}, timeout=30)
if '/login/' in r.url:
    print('登录失败')
    sys.exit(1)
print('OK\n')

# ---------- 阶段 1: 并发页面扫描 ----------
print('阶段1: 并发页面扫描 (10线程 × ~100请求)', flush=True)
pages = ['/', '/login/', '/submission/', '/queue/', '/contact/',
         '/api/queue-stats/', '/api/recent-tasks/', '/static/favicon.svg']
expected_ok = {'/login/', '/submission/', '/queue/', '/contact/', '/api/queue-stats/',
               '/api/recent-tasks/', '/static/favicon.svg', '/'}
lat, errs = [], []


def hit(page):
    t0 = time.time()
    try:
        r = s.get(BASE + page, headers=UA, timeout=30)
        dt = time.time() - t0
        return page, r.status_code, dt
    except Exception as e:
        return page, str(e), time.time() - t0


reqs = [pages[i % len(pages)] for i in range(96)]
t0 = time.time()
with ThreadPoolExecutor(max_workers=10) as ex:
    for page, code, dt in ex.map(hit, reqs):
        lat.append(dt)
        if isinstance(code, int):
            if not (code == 200 or (code == 302 and page == '/')):
                errs.append((page, code))
        else:
            errs.append((page, code))
p1_time = time.time() - t0
lat.sort()
p50 = statistics.median(lat) * 1000
p95 = lat[int(len(lat) * 0.95)] * 1000
print(f'  请求数={len(reqs)} 失败/异常={len(errs)} 耗时={p1_time:.1f}s '
      f'延迟 p50={p50:.0f}ms p95={p95:.0f}ms')
if errs:
    fail('阶段1 页面错误', f'{len(errs)} 个: {errs[:6]}')
if p95 > 5000:
    fail('阶段1 延迟过高', f'p95={p95:.0f}ms')

# ---------- 阶段 2+4: 8 个任务排队 + 后台混合轮询 ----------
print('\n阶段2+4: 提交 8 个预测任务（排队串行），期间后台持续轮询页面', flush=True)
mixer_stop = threading.Event()
mix_errs = []


def mixer():
    while not mixer_stop.is_set():
        try:
            r = s.get(BASE + '/api/queue-stats/', headers=UA, timeout=20)
            r2 = s.get(BASE + '/queue/', headers=UA, timeout=20)
            if r.status_code != 200 or r2.status_code != 200:
                mix_errs.append((r.status_code, r2.status_code))
        except Exception as e:
            mix_errs.append(str(e))
        time.sleep(0.7)


mixer_t = threading.Thread(target=mixer, daemon=True)
mixer_t.start()

task_ids = []
t_submit = time.time()
for i in range(8):
    tok = csrf(s, '/submission/')
    r = s.post(BASE + '/submission/',
               data={'task_name': f'{PREFIX}_{i+1:02d}', 'task_type': 'single_molecule',
                     'input_nmr': '', 'email': '', 'user_name': '',
                     'model_selection': 'cmgnet_sprompt', 'xgboost_threshold': str(THRESHOLD),
                     'topk': '10', 'csrfmiddlewaretoken': tok},
               files={'input_file': (f'stability_{i}.csv', CSV2, 'text/csv')},
               headers={**UA, 'Referer': BASE + '/submission/'}, timeout=30)
    js = r.json()
    if js.get('success'):
        task_ids.append(js['task_id'])
    else:
        fail(f'任务{i+1} 提交', r.text[:100])
print(f'  8 个任务提交完成（{time.time()-t_submit:.1f}s），排队等待处理...')

durs = []
t_wait = time.time()
pending = set(task_ids)
while pending and time.time() - t_wait < 600:
    for tid in list(pending):
        st = s.get(f'{BASE}/api/task-status/{tid}/', headers=UA, timeout=20).json()
        if st['status'] == 'completed':
            pending.discard(tid)
            durs.append(st.get('processing_duration') or 0)
            rd = (st.get('result_data') or {}).get('sample_results', [])
            for sample in rd:
                cands = sample.get('cmgnet_sprompt', {}).get('predictions', [])
                if sample.get('integrated_decision', {}).get('final_prediction') == 'core_molecule' and len(cands) != 10:
                    fail(f'任务 {tid} 候选数异常', f'{len(cands)}')
                if sample.get('integrated_decision', {}).get('final_prediction') == 'non_core_molecule':
                    if cands:
                        fail(f'任务 {tid} 阴性样本不应有候选', f'{len(cands)}')
                    if sample.get('cmgnet_sprompt', {}).get('generation_skipped') != 'xgboost_negative':
                        fail(f'任务 {tid} 阴性样本缺跳过标记', '')
        elif st['status'] == 'failed':
            pending.discard(tid)
            fail(f'任务 {tid} 失败', str(st.get('error_message'))[:120])
    if pending:
        time.sleep(5)
mixer_stop.set()
mixer_t.join(timeout=5)
p2_time = time.time() - t_wait
print(f'  完成 8/8，总耗时 {p2_time:.1f}s，单任务处理时长 '
      f'min={min(durs):.1f}s max={max(durs):.1f}s')
if len(durs) != 8:
    fail('阶段2 任务未全部完成', f'{len(durs)}/8')
if mix_errs:
    fail('阶段4 混合轮询错误', f'{len(mix_errs)} 个: {mix_errs[:4]}')

# ---------- 阶段 3: 一致性 ----------
print('\n阶段3: 同一分子重复提交一致性', flush=True)
probs = []
for i in range(2):
    tok = csrf(s, '/submission/')
    r = s.post(BASE + '/submission/',
               data={'task_name': f'consistency_{i+1}', 'task_type': 'single_molecule',
                     'input_nmr': '', 'email': '', 'user_name': '',
                     'model_selection': 'cmgnet_sprompt', 'xgboost_threshold': str(THRESHOLD),
                     'topk': '10', 'csrfmiddlewaretoken': tok},
               files={'input_file': (f'c{i}.csv', CSV1, 'text/csv')},
               headers={**UA, 'Referer': BASE + '/submission/'}, timeout=30)
    tid = r.json()['task_id']
    while True:
        st = s.get(f'{BASE}/api/task-status/{tid}/', headers=UA, timeout=20).json()
        if st['status'] in ('completed', 'failed'):
            break
        time.sleep(5)
    sr = (st.get('result_data') or {}).get('sample_results', [])
    probs.append(sr[0].get('xgboost', {}).get('probability'))
consistency = probs[0] == probs[1] and probs[0] is not None
print(f'  两次概率: {probs} -> {"一致" if consistency else "不一致"}')
if not consistency:
    fail('阶段3 一致性', f'{probs}')

# ---------- 汇总 ----------
print('\n========== 稳定性测试汇总 ==========')
print(f'阶段1 并发扫描: {len(reqs)} 请求, 失败 {len(errs)}, p95 {p95:.0f}ms')
print(f'阶段2 队列压力: 8 任务全部完成, 时长范围 {min(durs):.1f}-{max(durs):.1f}s')
print(f'阶段3 一致性: {"通过" if consistency else "未通过"}')
print(f'阶段4 混合轮询: 错误 {len(mix_errs)}')
if failures:
    print(f'❌ {len(failures)} 项异常:')
    for f in failures:
        print('  -', f)
    sys.exit(1)
print('✅ 稳定性测试全部通过')
