#!/usr/bin/env python3
"""注册功能端到端验证（gpu05 公网入口）。

流程：注册（163 SMTP 发验证信，失败会回滚）→ DB 取 token → GET 验证链接
（激活+自动登录）→ 新会话密码登录 → 清理测试账号。

注意：注册视图会先做邮箱 MX/存在性探测，且验证邮件发送失败会整体回滚，
所以必须用真实域名的邮箱（@163.com 为 catch-all，探测必过）。

容器内运行：
    BASE=http://118.31.69.203:8888 python /app/nmr_core_system/reg_e2e_test.py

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

from core_detection.models import UserProfile  # noqa: E402
from django.contrib.auth.models import User  # noqa: E402

BASE = os.environ.get('BASE', 'http://118.31.69.203:8888').rstrip('/')
UA = {'User-Agent': 'reg-e2e-test'}
PASSWORD = 'Ssmoke_2026_Reg!'
DISPLAY = 'Deploy Reg Smoke'

# 163 对不存在的收件人 RCPT 直接拒信，随机前缀过不了注册探测。
# postmaster/abuse 等 RFC 5321 强制邮箱在邮件域上真实存在，探测器必过。
# 现场探测挑一个可用且未被注册的；验证邮件落进 163 官方邮箱，无副作用。
from core_detection.email_verify import verify_email_exists  # noqa: E402

EMAIL = None
for cand in ['postmaster@163.com', 'abuse@163.com', 'webmaster@163.com', 'service@163.com']:
    ok, reason = verify_email_exists(cand)
    if ok and not User.objects.filter(email__iexact=cand).exists():
        EMAIL = cand
        break
    print(f'  候选跳过: {cand} (exists={ok}, reason={reason}, '
          f'registered={User.objects.filter(email__iexact=cand).exists()})')
if EMAIL is None:
    print('BAD: 没有可用的测试邮箱')
    sys.exit(1)
print(f'使用测试邮箱: {EMAIL}')

failed = []


def check(name, ok, detail=''):
    print(f'[{"OK " if ok else "BAD"}] {name}' + (f'  ({detail})' if detail and not ok else ''))
    if not ok:
        failed.append(name)


s = requests.Session()
r = s.get(BASE + '/register/', headers=UA, timeout=20)
tok = re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)", r.text)
check('注册页 200 + 表单', r.status_code == 200 and tok is not None)

r = s.post(BASE + '/register/',
           data={'csrfmiddlewaretoken': tok.group(1), 'username': DISPLAY,
                 'email': EMAIL, 'institution': 'Test Institute',
                 'password1': PASSWORD, 'password2': PASSWORD},
           headers={**UA, 'Referer': BASE + '/register/'}, timeout=90)
# 发信在事务内同步执行，响应返回时账号必然已落库（或已回滚）——以 DB 为准
profile = UserProfile.objects.select_related('user').filter(user__email=EMAIL).first()
check(f'注册提交成功并发信（{EMAIL}）', profile is not None,
      f'HTTP {r.status_code}, 页面错误: '
      f'{"不存在" in r.text or "发送失败" in r.text or "已注册" in r.text}')
if profile is None:
    # 清理可能产生的半途记录后退出
    User.objects.filter(email=EMAIL).delete()
    sys.exit(1)
check('UserProfile 含验证 token',
      bool(profile.email_verification_token), 'token 为空')
if profile is None:
    sys.exit(1)
check('注册后状态 pending + 未验证',
      profile.approval_status == 'pending' and not profile.email_verified,
      f'{profile.approval_status}/{profile.email_verified}')

r = s.get(f'{BASE}/verify-email/{profile.email_verification_token}/', headers=UA, timeout=20)
profile.refresh_from_db()
check('验证链接激活账号（approved + verified）',
      r.status_code == 200 and profile.approval_status == 'approved'
      and profile.email_verified,
      f'HTTP {r.status_code}, {profile.approval_status}/{profile.email_verified}')

# 新会话独立验证密码登录
s2 = requests.Session()
r = s2.get(BASE + '/login/', headers=UA, timeout=20)
tok = re.search(r"csrfmiddlewaretoken['\"] value=['\"]([^'\"]+)", r.text).group(1)
r = s2.post(BASE + '/login/',
            data={'csrfmiddlewaretoken': tok, 'username': EMAIL, 'password': PASSWORD},
            headers={**UA, 'Referer': BASE + '/login/'}, timeout=20)
check('新账号密码登录成功', '/login/' not in r.url, r.url)

# 清理测试账号
User.objects.filter(email=EMAIL).delete()
print('测试账号已清理:', EMAIL)
sys.exit(1 if failed else 0)
