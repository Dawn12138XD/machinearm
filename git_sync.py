"""Git transfer recorder (standard library only).

Pipeline: CLI/menu -> source commit / fast-forward pull -> remote SHA query
          -> worktree check -> append GIT_SYNC_LOG.txt -> terminal summary
Class catalog: none; functions separate Git execution, recording and workflow.
Parameter index:
  GIT_TIMEOUT=180 s (60..600): transfer/authentication wait, run_git.
  QUERY_TIMEOUT=30 s (10..120): remote verification wait, snapshot.
  REMOTE=origin, BRANCH=main: target repository branch, main.
  LOG_PATH=root/GIT_SYNC_LOG.txt: local append-only operation history.
No robotics, training or physical control parameters are changed.
REPORTER=None: optional progress callback for GUI; stderr is displayed, not logged.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import uuid

ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "GIT_SYNC_LOG.txt"
GIT_TIMEOUT = 180
QUERY_TIMEOUT = 30
REMOTE = "origin"
BRANCH = "main"
PORTABLE_GIT = ROOT / ".cache/git-portable/cmd/git.exe"
GIT = str(PORTABLE_GIT) if PORTABLE_GIT.is_file() else "git"
REPORTER = None  # Optional GUI callback(str); never touches Tk from worker threads.


def run_git(*args, timeout=GIT_TIMEOUT):
    """Capture output without writing credentials or transport diagnostics to log."""
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    if REPORTER:
        REPORTER(f"执行 Git {args[0]} …")
    process = subprocess.Popen(
        [GIT, *args], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    output = []
    diagnostics = []

    def read(stream, target, display=False):
        for line in stream:
            target.append(line)
            if display and REPORTER:
                REPORTER(line.rstrip())
        stream.close()

    readers = [threading.Thread(target=read, args=(process.stdout, output), daemon=True),
               threading.Thread(target=read, args=(process.stderr, diagnostics, True), daemon=True)]
    for reader in readers:
        reader.start()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise
    finally:
        for reader in readers:
            reader.join(timeout=2)
    if process.returncode:
        raise RuntimeError(f"Git {args[0]} 失败（退出码 {process.returncode}）；请查看进度区诊断")
    return "".join(output).strip()


def record(**fields):
    entry = {"时间": datetime.now().astimezone().isoformat(timespec="seconds"), **fields}
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def snapshot():
    state = {}
    for key, args in (
        ("本地版本", ("rev-parse", "HEAD")),
        ("当前分支", ("branch", "--show-current")),
        ("未提交文件", ("status", "--porcelain", "--untracked-files=all")),
    ):
        try:
            value = run_git(*args, timeout=QUERY_TIMEOUT)
            state[key] = value.splitlines() if key == "未提交文件" else value
        except (RuntimeError, OSError, subprocess.TimeoutExpired):
            state[key] = None
    try:
        output = run_git(
            "-c", "credential.interactive=never", "ls-remote", "--exit-code",
            REMOTE, f"refs/heads/{BRANCH}", timeout=QUERY_TIMEOUT,
        )
        state["远程版本"] = output.split()[0]
    except (RuntimeError, OSError, subprocess.TimeoutExpired):
        state["远程版本"] = None
    if not state["远程版本"] or not state["本地版本"] or state["未提交文件"] is None:
        state["同步状态"] = "未知：本地或远程查询失败，不能确认已上传"
    elif state["本地版本"] != state["远程版本"]:
        state["同步状态"] = "未同步：本地与远程提交不同"
    elif state["当前分支"] != BRANCH:
        state["同步状态"] = "提交一致，但当前不在目标分支"
    elif state["未提交文件"]:
        state["同步状态"] = "提交已同步，但存在尚未提交上传的本地改动"
    else:
        state["同步状态"] = "已同步：本地提交与远程一致，工作区干净"
    return state


def transfer(action, message):
    if action == "status":
        return
    if run_git("branch", "--show-current") != BRANCH:
        raise RuntimeError(f"请先切换到 {BRANCH} 分支")
    if action == "upload":
        if not message or not message.strip():
            raise RuntimeError("上传必须填写版本说明（--message）")
        # Respect the source-only allowlist; never force-add ignored resources.
        run_git("add", "--all")
        if run_git("diff", "--cached", "--name-only"):
            run_git("commit", "-m", message)
        run_git("push", "--progress", "-u", REMOTE, f"HEAD:refs/heads/{BRANCH}")
    else:
        if run_git("status", "--porcelain", "--untracked-files=all"):
            raise RuntimeError("工作区有未提交修改，下载已停止；请先提交或处理改动")
        # Refuse merge commits and rewriting local history.
        run_git("pull", "--progress", "--ff-only", REMOTE, BRANCH)


def main():
    parser = argparse.ArgumentParser(description="Git 上传、下载与同步记录")
    parser.add_argument("action", nargs="?", choices=("upload", "download", "status"))
    parser.add_argument("-m", "--message", help="本次上传的版本说明")
    args = parser.parse_args()
    if args.action is None:
        print("1 上传源码（提交所有未忽略改动）\n2 下载更新\n3 检查同步状态")
        args.action = {"1": "upload", "2": "download", "3": "status"}.get(input("选择: ").strip())
        if not args.action:
            parser.error("无效选择")
        if args.action == "upload":
            args.message = input("版本说明: ").strip()
    return execute(args.action, args.message)


def execute(action, message=None):
    """Shared CLI/GUI workflow, including one log and interprocess lock."""
    operation_id = uuid.uuid4().hex[:12]
    lock_path = ROOT / ".git_sync.lock"
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        detail = "已有同步操作运行；若上次异常终止，请确认无操作运行后删除 .git_sync.lock"
        record(操作编号=operation_id, 操作=action, 结果="失败", 错误=detail,
               同步状态="未执行：存在同步锁")
        if REPORTER:
            REPORTER(detail)
        print(detail)
        return 1
    try:
        os.close(lock_fd)
        record(操作编号=operation_id, 操作=action, 结果="开始", 版本说明=message)
        error = None
        before = None
        remote_before = None
        files = []
        file_scope = "无传输"
        try:
            before = run_git("rev-parse", "HEAD", timeout=QUERY_TIMEOUT)
            if action == "upload":
                try:
                    remote_before = run_git("ls-remote", REMOTE, f"refs/heads/{BRANCH}",
                                            timeout=QUERY_TIMEOUT).split()[0]
                except (RuntimeError, OSError, subprocess.TimeoutExpired, IndexError):
                    pass
            transfer(action, message)
        except (RuntimeError, OSError, subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            error = "操作被中断" if isinstance(exc, KeyboardInterrupt) else (
                "等待 Git 超时，需检查同步状态" if isinstance(exc, subprocess.TimeoutExpired)
                else str(exc)
            )
        state = snapshot()
        if action != "status" and state["本地版本"]:
            baseline = remote_before if action == "upload" else before
            try:
                if baseline:
                    files = run_git("diff", "--name-status", baseline, state["本地版本"]).splitlines()
                    file_scope = "操作前目标版本到操作后版本的净变更"
                else:
                    files = run_git("show", "--format=", "--name-status", "HEAD").splitlines()
                    file_scope = "仅最近一次本地提交；操作前版本未知，无法确认完整传输范围"
            except (RuntimeError, OSError, subprocess.TimeoutExpired):
                files = ["文件差异不可用，请查看提交历史"]
                file_scope = "未知"
        result = "失败" if error else "完成"
        if not error and (state["远程版本"] is None or
                          state["本地版本"] != state["远程版本"]):
            result = "未确认同步"
        record(操作编号=operation_id, 操作=action, 结果=result,
               版本说明=message, 操作前版本=before, 操作前远程版本=remote_before,
               变更文件=files, 文件清单依据=file_scope, 错误=error, **state)
        print(f"{result}：{state['同步状态']}")
        if error:
            print(error)
        print(f"本地版本: {state['本地版本']}\n远程版本: {state['远程版本']}")
        print(f"记录文件: {LOG_PATH}")
        return 0 if result == "完成" else 1
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
