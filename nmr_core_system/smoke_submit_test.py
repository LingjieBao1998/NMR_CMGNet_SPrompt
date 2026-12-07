#!/usr/bin/env python3
"""gpu05 部署冒烟测试：走完整 web 提交流程（登录→CSRF→上传CSV→Celery预测→轮询结果）。

在 nmr-core-system 容器内运行：
    python /app/nmr_core_system/smoke_submit_test.py
依赖容器内已有的 requests 库；测试用户由 deploy 时用 manage.py shell 预先创建。

作者：ZCode（Claude），2026-12-07
"""
import re
import sys
import time

import requests

BASE = 'http://localhost:8888'
USERNAME = 'deploy_smoke@test.local'
PASSWORD = 'Smoke_2026_Test!'
# 1 个分子的最小 13C NMR 输入（与线上示例 CSV 同格式：id,NMR 两列）
CSV = ('id,NMR\n'
       '1,"175.4, 164.8, 152.66, 152.1, 141.7, 134.8, 133.5, 132.5, 132.4, 128.8, '
       '122.9, 120.9, 120.9, 118.8, 114.4, 114.3, 108.9, 39.7, 10.1"\n')
UA = {'User-Agent': 'deploy-smoke-test'}


def get_token(sess, path):
    """取页面里的 csrfmiddlewaretoken（兼容单/双引号两种渲染）。"""
    r = sess.get(BASE + path, headers=UA)
    m = re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)", r.text)
    if not m:
        print(f'FAIL: {path} 页面没找到 csrf token (HTTP {r.status_code})')
        sys.exit(1)
    return m.group(1)


def main():
    s = requests.Session()

    # 1) 登录
    tok = get_token(s, '/login/')
    r = s.post(BASE + '/login/',
               data={'csrfmiddlewaretoken': tok, 'username': USERNAME,
                     'password': PASSWORD},
               headers={**UA, 'Referer': BASE + '/login/'})
    if '/login/' in r.url:
        print('FAIL: 登录失败', r.url)
        sys.exit(1)
    print(f'登录 OK ({r.url})')

    # 2) 提交任务（cmgnet_sprompt 默认模式）
    tok = get_token(s, '/submission/')
    r = s.post(BASE + '/submission/',
               data={'task_name': 'deploy_smoke_test', 'task_type': 'single_molecule',
                     'input_nmr': '', 'email': '', 'user_name': '',
                     'model_selection': 'cmgnet_sprompt',
                     'xgboost_threshold': '0.5', 'topk': '10',
                     'csrfmiddlewaretoken': tok},
               files={'input_file': ('smoke.csv', CSV, 'text/csv')},
               headers={**UA, 'Referer': BASE + '/submission/'})
    print('提交返回:', r.status_code, r.text[:160])
    js = r.json()
    if not js.get('success'):
        print('FAIL: 提交被拒', js)
        sys.exit(1)
    tid = js['task_id']
    print(f'任务已受理 task_id={tid} total_count={js.get("total_count")}')

    # 3) 轮询状态（最长 5 分钟）
    deadline = time.time() + 300
    while time.time() < deadline:
        st = s.get(f'{BASE}/api/task-status/{tid}/', headers=UA).json()
        print(f"  status={st['status']} progress={st['progress']}% step={st['current_step']}",
              flush=True)
        if st['status'] == 'completed':
            rd = st.get('result_data') or {}
            print('🎉 任务完成')
            print('result_data 顶层键:', list(rd.keys())[:8] if isinstance(rd, dict) else type(rd))
            sys.exit(0)
        if st['status'] == 'failed':
            print('❌ 任务失败:', st.get('error_message'))
            sys.exit(1)
        time.sleep(10)
    print('FAIL: 5 分钟内未完成（仍为运行态，可在网页继续观察）')
    sys.exit(2)


if __name__ == '__main__':
    main()
