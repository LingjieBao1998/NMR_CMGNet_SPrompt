#!/bin/bash
# NMR Core Detection - SSH 反向隧道看门狗（非交互，可 cron 调用）
#
# 用途：
#   - 探测远端 http://118.31.69.203:8888/ 是否可达（真实用户访问路径）。
#   - 远端正常时直接退出，不重复建隧道。
#   - 远端异常时，确认本地 Django 正常后，用 autossh 拉起 8888 反向隧道。
#
# 设计说明：
#   - 用户 2026-12-09：远端服务要稳定在线；若失败需检查原因并保证持续在线。
#   - 选 cron+健康检查而非仅启动一次：autossh/ssh 进程意外退出后可自动恢复。
#   - 已有健康隧道时绝不新建，避免与现有 sshd 占用远端 8888 端口冲突。
#   - 用 flock 防止 cron 并发重入。
#
# 用法：
#   bash nmr_core_system/core_detection/ensure_ssh_tunnel.sh
#   # cron（每 2 分钟）
#   */2 * * * * /bin/bash /mnt/data2/NMR_CMGNet_SPrompt/nmr_core_system/core_detection/ensure_ssh_tunnel.sh >> /mnt/data2/NMR_CMGNet_SPrompt/nmr_core_system/logs/tunnel_watchdog.log 2>&1
#
# 作者：ZCode（Claude），2026-12-09

set -euo pipefail

REMOTE_HOST="root@118.31.69.203"
REMOTE_PORT="8888"
LOCAL_PORT="8888"
LOCAL_SERVICE="http://127.0.0.1:8888"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PID_DIR="$PROJECT_DIR/logs"
PID_FILE="$SCRIPT_DIR/ssh_tunnel.pid"
LOG_FILE="$SCRIPT_DIR/ssh_tunnel.log"
LOCK_FILE="$PID_DIR/nmr_tunnel_watchdog.lock"

mkdir -p "$PID_DIR"

log() {
  echo "[$(date '+%F %T')] $*"
}

# 防并发：同一时刻只允许一个看门狗实例运行
exec 9>"$LOCK_FILE"
if flock -n 9; then
  :
else
  exit 0
fi

# 1) 远端健康检查（以远端实际可访问为准）
REMOTE_CODE=$(ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=no "$REMOTE_HOST" \
  "curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:${REMOTE_PORT}/" 2>/dev/null || true)
if echo "$REMOTE_CODE" | grep -qE '^(200|301|302|303|307|308)$'; then
  log "OK: remote tunnel healthy (remote_http=${REMOTE_CODE} http://${REMOTE_HOST}:${REMOTE_PORT}/)"
  exit 0
else
  log "WARN: remote endpoint unhealthy (remote_http=${REMOTE_CODE:-none}); will check local service"
fi

# 2) 本地服务检查：本地都没起来就不建隧道，避免误报
LOCAL_CODE=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$LOCAL_SERVICE" 2>/dev/null || true)
if echo "$LOCAL_CODE" | grep -qE '^(200|301|302|303|307|308)$'; then
  log "INFO: local service healthy (local_http=${LOCAL_CODE})"
else
  log "ERROR: local service not healthy (local_http=${LOCAL_CODE:-none}); skip tunnel restart"
  exit 1
fi

# 3) 若已有同款 autossh 在跑，交给 autossh 自己恢复，不重复拉起
if pgrep -af "autossh.*-R ${REMOTE_PORT}:127.0.0.1:${LOCAL_PORT}.*${REMOTE_HOST}" >/dev/null 2>&1; then
  log "WARN: autossh tunnel process exists but remote check failed; leaving existing autossh to recover"
  exit 0
else
  :
fi

# 4) 清理陈旧 PID 文件
if [ -f "$PID_FILE" ]; then
  OLD_PID=$(cat "$PID_FILE" 2>/dev/null || true)
  if [ -n "${OLD_PID}" ] && ps -p "$OLD_PID" >/dev/null 2>&1; then
    log "INFO: stale pidfile points to live pid=$OLD_PID but no matching autossh cmd; keeping pidfile untouched"
  else
    rm -f "$PID_FILE"
    log "INFO: removed stale pidfile (${OLD_PID:-empty})"
  fi
else
  :
fi

# 5) 启动 autossh 反向隧道
if command -v autossh >/dev/null 2>&1; then
  :
else
  log "ERROR: autossh not installed; cannot start tunnel"
  exit 1
fi

nohup autossh \
  -M 0 \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -o ExitOnForwardFailure=yes \
  -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null \
  -N \
  -R "${REMOTE_PORT}:127.0.0.1:${LOCAL_PORT}" \
  "$REMOTE_HOST" >> "$LOG_FILE" 2>&1 &

NEW_PID=$!
echo "$NEW_PID" > "$PID_FILE"
sleep 3

if ps -p "$NEW_PID" >/dev/null 2>&1; then
  log "OK: started autossh tunnel pid=$NEW_PID"
  exit 0
else
  log "ERROR: autossh exited early; see $LOG_FILE"
  rm -f "$PID_FILE"
  exit 1
fi
