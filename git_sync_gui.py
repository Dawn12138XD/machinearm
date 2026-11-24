"""Manual Git dashboard (Tkinter, no additional dependencies).

Pipeline: button -> worker -> git_sync.execute -> event queue -> Tk widgets
          log history -> last successful transfer / changed files
Class catalog: SyncWindow owns the manual transfer dashboard and worker lifecycle.
Parameter index:
  POLL_MS=100 (50..500): UI queue refresh interval, SyncWindow.poll.
  Window 960x720: initial display size; resizable, no physics effect.
  Git timeouts/remote/branch: see git_sync.py top-level parameter index.
No background schedule, automatic push, or robotics control is installed.
"""

import json
import queue
import re
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

import git_sync as sync

POLL_MS = 100


def history():
    """Tolerate older records and incomplete final lines after a crash."""
    rows = []
    if sync.LOG_PATH.exists():
        for line in sync.LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except (ValueError, TypeError):
                continue
    return rows


def redact(text):
    text = re.sub(r"https?://[^\s/@]+:[^\s/@]+@", "https://[已隐藏]@", text)
    return re.sub(r"\b(?:gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+)", "[已隐藏令牌]", text)


class SyncWindow:
    """Attribute registry:
    root: Tk, window owner; events: Queue, worker-to-UI messages;
    busy: bool, forbids concurrent actions; message: StringVar, commit description;
    summary/last/status: StringVar, current state / last transfer / progress;
    buttons: list[Button], disabled during operations; bar: Progressbar, stage wait;
    details/output: ScrolledText, file history / live Git output; worker: Thread|None.
    """

    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.busy = False
        self.worker = None
        root.title("机械臂工程 · Git 同步")
        root.geometry("960x720")
        root.minsize(760, 600)
        self.message = tk.StringVar(value="")
        self.summary = tk.StringVar(value="尚未实时检查；显示的是本机历史记录")
        self.last = tk.StringVar()
        self.status = tk.StringVar(value="就绪 · 仅点击按钮才执行操作")
        frame = ttk.Frame(root, padding=18)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Git 同步", font=("Microsoft YaHei UI", 20, "bold")).pack(anchor="w")
        ttk.Label(frame, text="同步到 GitHub（上传）会提交所有未被忽略的新增、修改和删除。依赖与缓存排除。",
                  wraplength=900).pack(anchor="w", pady=(4, 10))
        ttk.Label(frame, textvariable=self.summary, wraplength=900).pack(anchor="w")
        ttk.Label(frame, textvariable=self.last, wraplength=900).pack(anchor="w", pady=6)
        ttk.Label(frame, text="本次版本说明（上传必填）").pack(anchor="w")
        ttk.Entry(frame, textvariable=self.message).pack(fill="x", pady=6)
        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        self.buttons = []
        for label, action in (("同步到 GitHub（上传）", "upload"),
                              ("下载更新", "download"), ("检查同步状态", "status")):
            button = ttk.Button(actions, text=label, command=lambda a=action: self.start(a))
            button.pack(side="left", padx=(0, 10), pady=6)
            self.buttons.append(button)
        self.bar = ttk.Progressbar(frame, mode="indeterminate")
        self.bar.pack(fill="x", pady=6)
        ttk.Label(frame, textvariable=self.status, wraplength=900).pack(anchor="w")
        ttk.Label(frame, text="上次成功传输及变更文件 / 本地待提交文件").pack(anchor="w", pady=(10, 4))
        self.details = scrolledtext.ScrolledText(frame, height=9, wrap="word", state="disabled")
        self.details.pack(fill="both", expand=True)
        ttk.Label(frame, text="实时进度（Git 百分比为当前传输阶段，不是整体完成比例）").pack(anchor="w", pady=(10, 4))
        self.output = scrolledtext.ScrolledText(frame, height=9, wrap="word", state="disabled")
        self.output.pack(fill="both", expand=True)
        ttk.Label(frame, text="记录：GIT_SYNC_LOG.txt  ·  无定时上传；关闭窗口后不自动同步。").pack(anchor="w", pady=(8, 0))
        self.refresh()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(POLL_MS, self.poll)

    @staticmethod
    def write(widget, text, append=False):
        widget.configure(state="normal")
        if not append:
            widget.delete("1.0", "end")
        widget.insert("end", text + "\n")
        widget.see("end")
        widget.configure(state="disabled")

    def refresh(self):
        rows = history()
        finished = [r for r in rows if r.get("结果") != "开始"]
        successful = [r for r in finished if r.get("操作") in ("upload", "download")
                      and r.get("结果") == "完成" and r.get("本地版本")
                      and r.get("本地版本") == r.get("远程版本")]
        text = []
        if successful:
            row = successful[-1]
            name = "上传" if row["操作"] == "upload" else "下载"
            self.last.set(f"上次确认成功{name}：{row['时间']}  ·  版本 {row['本地版本'][:12]}")
            text.extend([self.last.get(), "版本说明：" + str(row.get("版本说明") or "无")])
            text.append("文件范围：" + row.get("文件清单依据", "旧记录未保存范围"))
            text.extend(row.get("变更文件", ["旧记录未保存文件清单"]) or ["没有新增文件差异"])
        else:
            self.last.set("暂无已记录的成功上传/下载；早期手动推送未纳入此日志，不能据此判断从未上传。")
        if finished:
            row = finished[-1]
            text.extend(["", f"最近操作：{row.get('时间')} · {row.get('操作')} · {row.get('结果')}",
                         str(row.get("同步状态", "")), "记录时本地版本：" + str(row.get("本地版本")),
                         "记录时远程版本：" + str(row.get("远程版本")), "记录时待提交："])
            text.extend(row.get("未提交文件") or ["无，或查询不可用；请检查状态"])
            if row.get("错误"):
                text.append("错误：" + row["错误"])
        self.write(self.details, "\n".join(text) or "尚无操作记录，请点击检查同步状态。")

    def start(self, action):
        if self.busy:
            return
        message = self.message.get().strip()
        if action == "upload" and not message:
            messagebox.showinfo("填写版本说明", "请先填写本次更新内容，例如：增加 Git 同步窗口。")
            return
        self.busy = True
        for button in self.buttons:
            button.configure(state="disabled")
        self.bar.start(12)
        self.status.set("操作进行中；登录窗口出现时请在本机完成授权。")
        self.write(self.output, "开始操作 …")

        def work():
            sync.REPORTER = lambda line: self.events.put(("progress", redact(line)))
            try:
                code = sync.execute(action, message or None)
                self.events.put(("done", code))
            except Exception as exc:
                self.events.put(("error", redact(str(exc))))
            finally:
                sync.REPORTER = None

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "progress":
                    self.write(self.output, value, append=True)
                    self.status.set(value[:160])
                else:
                    self.busy = False
                    self.bar.stop()
                    for button in self.buttons:
                        button.configure(state="normal")
                    self.refresh()
                    if kind == "error":
                        self.summary.set("操作异常：" + value)
                    else:
                        rows = history()
                        row = rows[-1] if rows else {}
                        if value and row.get("结果") == "完成":
                            self.summary.set("本次操作未成功；请查看进度区诊断，旧成功记录不代表本次结果。")
                        else:
                            self.summary.set(f"{row.get('结果', '操作结束')}：{row.get('同步状态', '')}")
                    self.status.set("操作结束，请查看结果和文件清单。")
        except queue.Empty:
            pass
        self.root.after(POLL_MS, self.poll)

    def close(self):
        if self.busy:
            messagebox.showinfo("同步进行中", "请等待当前操作完成后关闭，避免中断上传或下载。")
        else:
            self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    SyncWindow(window)
    window.mainloop()
