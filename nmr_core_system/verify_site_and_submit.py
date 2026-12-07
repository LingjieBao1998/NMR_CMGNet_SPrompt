#!/usr/bin/env python3
"""gpu05 部署验收：全站界面巡检 + 经公网地址走完整提交链路。

在 nmr-core-system 容器内运行（容器内有 requests）：
    BASE=http://118.31.69.203:8888/ python /app/nmr_core_system/verify_site_and_submit.py
BASE 可覆盖，默认公网地址（镜像里的 localhost 不经过 ECS/隧道，验收意义弱）。

检查项：
  1. 未登录态：/ 302、/login/、/register/、/forgot-password/ 200 + 关键表单元素
  2. 静态文件可加载（从登录页 HTML 里取第一个 /static/ 资源）
  3. 登录后：/、/submission/、/queue/、/contact/、历史任务详情页/结果页 200 + 关键元素
  4. JSON API：/api/queue-stats/、/api/recent-tasks/
  5. 重新提交一个 1 分子任务，轮询到 completed，打印结果摘要

作者：ZCode（Claude），2026-12-07
"""
import os
import re
import sys
import time

import requests

BASE = os.environ.get('BASE', 'http://118.31.69.203:8888/').rstrip('/')
USERNAME = 'deploy_smoke@test.local'
PASSWORD = 'Smoke_2026_Test!'
# 历史任务页检查：默认留空跳过（测试任务清理后无固定任务号可用），
# 要查时传 PREV_TASK=<任务号>，须是该账号自己的任务（有用户隔离）
PREV_TASK = os.environ.get('PREV_TASK', '')
UA = {'User-Agent': 'deploy-verify'}

CSV = ('id,NMR\n'
       '1,"175.4, 164.8, 152.66, 152.1, 141.7, 134.8, 133.5, 132.5, 132.4, 128.8, '
       '122.9, 120.9, 120.9, 118.8, 114.4, 114.3, 108.9, 39.7, 10.1"\n')

FAILED = []


def check(name, cond, detail=''):
    """统一打点：通过打 [OK]，失败记入 FAILED 并打 [BAD]。"""
    tag = 'OK ' if cond else 'BAD'
    print(f'[{tag}] {name}' + (f'  ({detail})' if detail and not cond else ''))
    if not cond:
        FAILED.append(name)


def csrf(sess, path):
    r = sess.get(BASE + path, headers=UA, timeout=20)
    m = re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)", r.text)
    return m.group(1) if m else None


def main():
    s = requests.Session()

    # ---------- 1. 未登录态页面 ----------
    r = s.get(BASE + '/', headers=UA, timeout=20, allow_redirects=False)
    check('首页 /（未登录 302 跳登录）', r.status_code == 302 and '/login' in r.headers.get('Location', ''),
          f'{r.status_code} {r.headers.get("Location")}')
    r = s.get(BASE + '/login/', headers=UA, timeout=20)
    check('登录页 200 + 表单', r.status_code == 200 and 'name="username"' in r.text and 'name="password"' in r.text)
    r = s.get(BASE + '/register/', headers=UA, timeout=20)
    check('注册页 200 + 密码字段', r.status_code == 200 and 'password1' in r.text)
    r = s.get(BASE + '/forgot-password/', headers=UA, timeout=20)
    check('忘记密码页 200', r.status_code == 200)

    # ---------- 2. 静态资源 ----------
    m = re.search(r'src="(/static/[^"]+)"|href="(/static/[^"]+)"', s.get(BASE + '/login/', headers=UA, timeout=20).text)
    if m:
        static_path = m.group(1) or m.group(2)
        r = s.get(BASE + static_path, headers=UA, timeout=20)
        check(f'静态资源 {static_path}', r.status_code == 200 and len(r.content) > 0, f'{r.status_code}')
    else:
        check('静态资源', False, '登录页没找到 /static/ 引用')

    # ---------- 3. 登录 ----------
    tok = csrf(s, '/login/')
    r = s.post(BASE + '/login/', data={'csrfmiddlewaretoken': tok, 'username': USERNAME, 'password': PASSWORD},
               headers={**UA, 'Referer': BASE + '/login/'}, timeout=20)
    check('登录成功（离开登录页）', '/login/' not in r.url, r.url)

    # ---------- 4. 登录后页面 ----------
    r = s.get(BASE + '/', headers=UA, timeout=20)
    check('首页（登录后 200）', r.status_code == 200)
    r = s.get(BASE + '/submission/', headers=UA, timeout=20)
    check('提交页 200 + 模型选择', r.status_code == 200 and ('model_selection' in r.text or 'cmgnet' in r.text.lower()))
    r = s.get(BASE + '/queue/', headers=UA, timeout=20)
    check('任务队列页 200', r.status_code == 200)
    r = s.get(BASE + '/contact/', headers=UA, timeout=20)
    check('联系页 200', r.status_code == 200)
    if PREV_TASK:
        r = s.get(BASE + f'/task/{PREV_TASK}/', headers=UA, timeout=20)
        check(f'历史任务详情页 200（{PREV_TASK}）', r.status_code == 200)
        r = s.get(BASE + f'/task/{PREV_TASK}/result/', headers=UA, timeout=20)
        check(f'历史任务结果页 200（SPrompt 页面）', r.status_code == 200)
    else:
        print('[SKIP] 历史任务页检查（未设 PREV_TASK）')

    # ---------- 5. JSON API ----------
    r = s.get(BASE + '/api/queue-stats/', headers=UA, timeout=20)
    check('API queue-stats', r.status_code == 200 and r.headers.get('Content-Type', '').startswith('application/json'))
    r = s.get(BASE + '/api/recent-tasks/', headers=UA, timeout=20)
    check('API recent-tasks', r.status_code == 200)

    # ---------- 6. 公网链路提交新任务 ----------
    tok = csrf(s, '/submission/')
    r = s.post(BASE + '/submission/',
               data={'task_name': 'verify_public_chain', 'task_type': 'single_molecule',
                     'input_nmr': '', 'email': '', 'user_name': '',
                     'model_selection': 'cmgnet_sprompt',
                     'xgboost_threshold': '0.5', 'topk': '10',
                     'csrfmiddlewaretoken': tok},
               files={'input_file': ('verify.csv', CSV, 'text/csv')},
               headers={**UA, 'Referer': BASE + '/submission/'}, timeout=30)
    js = r.json() if r.headers.get('Content-Type', '').startswith('application/json') else {}
    check('公网提交受理', js.get('success') is True, r.text[:120])
    if not js.get('success'):
        sys.exit(1)
    tid = js['task_id']
    print(f'    任务号: {tid}')

    deadline = time.time() + 300
    while time.time() < deadline:
        st = s.get(f'{BASE}/api/task-status/{tid}/', headers=UA, timeout=20).json()
        print(f"    status={st['status']} progress={st['progress']}%")
        if st['status'] == 'completed':
            check('公网链路任务完成（Celery+GPU）', True)
            rd = st.get('result_data') or {}
            samples = rd.get('sample_results') if isinstance(rd, dict) else None
            if samples:
                dec = samples[0].get('integrated_decision', {})
                print(f"    预测: {dec.get('final_prediction')} (method={dec.get('method')})")
            break
        if st['status'] == 'failed':
            check('公网链路任务完成（Celery+GPU）', False, str(st.get('error_message'))[:160])
            break
        time.sleep(10)
    else:
        check('公网链路任务完成（Celery+GPU）', False, '5 分钟超时')

    # ---------- 汇总 ----------
    print('=' * 50)
    if FAILED:
        print(f'❌ {len(FAILED)} 项异常: {FAILED}')
        sys.exit(1)
    print('✅ 全部检查通过')


if __name__ == '__main__':
    main()
