"""Git transfer recorder (standard library only).

Pipeline: Git status -> changed paths -> recursive directory scope
          CLI/menu -> source commit / fast-forward pull -> remote SHA query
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
from collections import Counter
from datetime import datetime
from glob import escape
import json
import os
from pathlib import Path
import re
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
PROGRESS_DELIMITER = re.compile(rb"[\r\n]+")


def run_git(*args, timeout=GIT_TIMEOUT, strip_output=True):
    """Capture output without writing credentials or transport diagnostics to log."""
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    if REPORTER:
        REPORTER(f"执行 Git {args[0]} …")
    process = subprocess.Popen(
        [GIT, *args], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    output = []

    def read_output():
        with process.stdout as stream:
            output.append(stream.read())

    def report_lines(lines):
        if REPORTER:
            for line in lines:
                if line:
                    REPORTER(line.decode("utf-8", errors="replace").rstrip())

    def read_progress():
        pending = b""
        with process.stderr as stream:
            # Git rewrites progress using CR before the next line or phase exists.
            while chunk := stream.read1(4096):
                *lines, pending = PROGRESS_DELIMITER.split(pending + chunk)
                report_lines(lines)
        report_lines([pending])

    readers = [threading.Thread(target=read_output, daemon=True),
               threading.Thread(target=read_progress, daemon=True)]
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
    stdout = b"".join(output).decode("utf-8", errors="replace")
    return stdout.strip() if strip_output else stdout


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


def pending_files():
    """List Git-visible changes, including both paths of a rename."""
    output = run_git("status", "--porcelain=v1", "-z", "--no-renames",
                     "--untracked-files=all", timeout=QUERY_TIMEOUT, strip_output=False)
    return list(dict.fromkeys(entry[3:] for entry in output.split("\0") if entry))


def folder_counts(files):
    """Count pending files by repository-relative directory; '.' is the root."""
    counts = Counter()
    for file in files:
        folder, _, _ = file.rpartition("/")
        counts[folder or "."] += 1
    return counts


def files_in_folders(files, folders, *, exact=False):
    """Apply the same directory scope as the folder Git pathspecs."""
    if exact:
        return [file for file in files if (file.rpartition("/")[0] or ".") in folders]
    prefixes = tuple(f"{folder}/" for folder in folders)
    return [file for file in files if file.startswith(prefixes)]


def folder_scope(folders, *, allow_deleted=False, exact=False):
    """Return validated repository-relative folders and Git pathspecs."""
    names = []
    for folder in folders:
        path = (ROOT / folder).resolve()
        if not path.is_relative_to(ROOT) or (path == ROOT and not exact):
            raise RuntimeError("请选择工程内的子文件夹")
        relative = path.relative_to(ROOT)
        if any(part.casefold() == ".git" for part in relative.parts):
            raise RuntimeError("不能选择 Git 元数据目录")
        name = relative.as_posix()
        if not allow_deleted and not path.is_dir():
            raise RuntimeError(f"找不到工程子文件夹：{name}")
        if name not in names:
            names.append(name)
    if exact:
        return names, [f":(top,glob){escape(name)}/*" if name != "." else ":(top,glob)*"
                       for name in names]
    return names, [f":(top,literal){name}/" for name in names]


def transfer(action, message, folders=None, remote_before=None, *, exact_folders=False):
    if action == "status":
        return
    if run_git("branch", "--show-current") != BRANCH:
        raise RuntimeError(f"请先切换到 {BRANCH} 分支")
    if action == "upload":
        if not message or not message.strip():
            raise RuntimeError("上传必须填写版本说明（--message）")
        # A Git directory prefix can still appear in deletions or a pending commit.
        names, paths = folder_scope(folders or [], allow_deleted=True, exact=exact_folders)
        if folders is not None and not paths:
            raise RuntimeError("请至少选择一个上传文件夹")
        if paths:
            if not remote_before:
                raise RuntimeError("无法确认远程基线，文件夹上传已停止")
            # Fetch the target objects even when the local tracking ref is stale.
            run_git("fetch", "--no-tags", REMOTE, f"refs/heads/{BRANCH}")
            remote_before = run_git("rev-parse", "FETCH_HEAD")
            if run_git("merge-base", remote_before, "HEAD") != remote_before:
                raise RuntimeError("请先同步远程分支，再按文件夹上传")
            exclusions = [path.replace(":(top,", ":(top,exclude,", 1) for path in paths]
            outside = run_git("log", "--full-history", "-m", "--format=", "--name-only",
                              "--no-renames", f"{remote_before}..HEAD", "--", ".", *exclusions)
            if outside:
                raise RuntimeError("已有待推送提交包含所选文件夹之外的文件，请核对上传范围")
        files = pending_files()
        scoped_files = files if folders is None else files_in_folders(files, names, exact=exact_folders)
        if REPORTER:
            counts = folder_counts(scoped_files)
            labels = [f"{folder}（{count} 个文件）" for folder, count in sorted(counts.items())]
            REPORTER("本次待提交目录：" + ("、".join(labels) if labels else "无工作区改动"))
        changed_paths = [path for name, path in zip(names, paths)
                         if files_in_folders(scoped_files, [name], exact=exact_folders)]
        if not paths or changed_paths:
            scope = ["--", *changed_paths] if changed_paths else []
            run_git("add", "--all", *scope)
            if run_git("diff", "--cached", "--name-only", *scope):
                commit_scope = ["--only", *scope] if changed_paths else []
                run_git("commit", "-m", message, *commit_scope)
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
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--folder", action="append", help="工程内的上传文件夹，可重复")
    scope.add_argument("--all", action="store_true", help="上传整个仓库的改动")
    args = parser.parse_args()
    if args.action is None:
        print("1 上传源码\n2 下载更新\n3 检查同步状态")
        args.action = {"1": "upload", "2": "download", "3": "status"}.get(input("选择: ").strip())
        if not args.action:
            parser.error("无效选择")
        if args.action == "upload":
            args.message = input("版本说明: ").strip()
            selection = input("上传文件夹（分号分隔，输入 * 选择整个仓库）: ").strip()
            args.all = selection == "*"
            if not args.all:
                args.folder = [part.strip() for part in selection.split(";") if part.strip()]
    if args.action == "upload" and not (args.all or args.folder):
        parser.error("上传须使用 --folder 或 --all 指定范围")
    return execute(args.action, args.message, args.folder)


def execute(action, message=None, folders=None, *, exact_folders=False):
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
        record(操作编号=operation_id, 操作=action, 结果="开始", 版本说明=message, 上传文件夹=folders)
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
            transfer(action, message, folders, remote_before, exact_folders=exact_folders)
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
               版本说明=message, 上传文件夹=folders, 操作前版本=before, 操作前远程版本=remote_before,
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
