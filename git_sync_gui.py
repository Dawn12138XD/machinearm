"""Manual Git dashboard (Tkinter, no additional dependencies).

Pipeline: local Git status -> directory candidates -> selection -> commit preview
          buttons -> Git worker -> event queue -> progress and live log
          log history -> last successful transfer / changed files
Class catalog: SyncWindow owns the manual transfer dashboard and worker lifecycle.
Parameter index:
  POLL_MS=100 (50..500): UI queue refresh interval, SyncWindow.poll.
  Window 1060x780: initial display size; resizable, no physics effect.
  Git timeouts/remote/branch: see git_sync.py top-level parameter index.
No background schedule, automatic push, or robotics control is installed.
"""

import json
import queue
import re
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import git_sync as sync

POLL_MS = 100
ROOT_FOLDER = "./（根目录文件）"
GIT_PERCENT = re.compile(r"^(.+?):\s*(\d{1,3})%(?=\s|$)")
GIT_PHASES = {
    "status": "正在读取本地 Git 改动",
    "ls-remote": "正在读取远程分支版本",
    "fetch": "正在获取远程分支，检查待推送提交的范围",
    "log": "正在比对待推送提交与所选目录",
    "add": "正在暂存本次选中的改动",
    "commit": "正在创建本地提交",
    "push": "正在推送到 GitHub，等待 Git 返回传输进度",
    "pull": "正在下载远程更新，等待 Git 返回传输进度",
    "-c": "正在核验远程分支版本",
}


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
    full_scope: BooleanVar, whole-repository opt-in; pending: list[str]|None, local scan;
    seeded_scope: bool, initial local changes have populated the upload list;
    scan_status: StringVar, scan result; candidates/preview/folders: Listbox, available,
    effective, and selected paths; candidate_paths: list[str], backing row paths;
    buttons: list[Button], disabled during operations; bar: Progressbar, stage wait;
    logs: Notebook, history and live output views;
    details/output: ScrolledText, file history / live Git output.
    """

    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.busy = False
        self.pending = None
        self.seeded_scope = False
        self.candidate_paths = []
        root.title("机械臂工程 · Git 同步")
        root.geometry("1060x780")
        root.minsize(820, 650)
        self.message = tk.StringVar(value="")
        self.summary = tk.StringVar(value="尚未实时检查；显示的是本机历史记录")
        self.last = tk.StringVar()
        self.status = tk.StringVar(value="就绪 · 仅点击按钮才执行操作")
        frame = ttk.Frame(root, padding=18)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Git 同步", font=("Microsoft YaHei UI", 20, "bold")).pack(anchor="w")
        ttk.Label(frame, text="首次扫描将有改动的目录加入本次上传。目录按层列出，可单独添加或移除。",
                  wraplength=900).pack(anchor="w", pady=(4, 10))
        ttk.Label(frame, textvariable=self.summary, wraplength=900).pack(anchor="w")
        ttk.Label(frame, textvariable=self.last, wraplength=900).pack(anchor="w", pady=6)
        ttk.Label(frame, text="本次版本说明（上传必填）").pack(anchor="w")
        ttk.Entry(frame, textvariable=self.message).pack(fill="x", pady=6)
        self.buttons = []
        scope = ttk.Frame(frame)
        scope.pack(fill="x", pady=(0, 6))
        lists = ttk.Frame(scope)
        lists.pack(fill="x")
        self.candidates = self.scope_list(lists, "有待提交改动的目录", 0)
        self.folders = self.scope_list(lists, "本次上传目录", 1)
        self.preview = self.scope_list(lists, "本次提交预览（目录与文件数）", 2)
        self.candidates.bind("<Double-Button-1>", lambda event: self.select_candidates())
        controls = ttk.Frame(scope)
        controls.pack(fill="x")
        for label, command in (("加入所选目录", self.select_candidates),
                               ("浏览目录…", self.add_folder), ("移除所选", self.remove_folders),
                               ("刷新目录清单", self.scan_pending)):
            button = ttk.Button(controls, text=label, command=command)
            button.pack(side="left", padx=(0, 10))
            self.buttons.append(button)
        self.full_scope = tk.BooleanVar(value=False)
        checkbox = ttk.Checkbutton(controls, text="上传整个仓库", variable=self.full_scope,
                                   command=self.refresh_preview)
        checkbox.pack(side="left")
        self.buttons.append(checkbox)
        self.scan_status = tk.StringVar(value="正在扫描本地 Git 改动…")
        ttk.Label(scope, textvariable=self.scan_status, wraplength=780).pack(anchor="w", pady=(4, 0))
        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        for label, action in (("同步到 GitHub（上传）", "upload"),
                              ("下载更新", "download"), ("检查同步状态", "status")):
            button = ttk.Button(actions, text=label, command=lambda a=action: self.start(a))
            button.pack(side="left", padx=(0, 10), pady=6)
            self.buttons.append(button)
        ttk.Label(frame, textvariable=self.status, wraplength=780).pack(anchor="w", pady=(3, 0))
        self.bar = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.bar.pack(fill="x", pady=(4, 8))
        self.logs = ttk.Notebook(frame)
        self.logs.pack(fill="both", expand=True)
        self.output = scrolledtext.ScrolledText(self.logs, height=7, wrap="word", state="disabled")
        self.details = scrolledtext.ScrolledText(self.logs, height=7, wrap="word", state="disabled")
        self.logs.add(self.output, text="实时进度")
        self.logs.add(self.details, text="同步历史")
        ttk.Label(frame, text="记录：GIT_SYNC_LOG.txt  ·  无定时上传；关闭窗口后不自动同步。").pack(anchor="w", pady=(8, 0))
        self.refresh()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(POLL_MS, self.poll)
        self.scan_pending()

    @staticmethod
    def scope_list(parent, title, column):
        panel = ttk.Frame(parent, padding=(0, 0, 8, 4))
        panel.grid(row=0, column=column, sticky="nsew")
        parent.columnconfigure(column, weight=1, uniform="scope")
        panel.columnconfigure(0, weight=1)
        ttk.Label(panel, text=title).grid(row=0, column=0, columnspan=2, sticky="w")
        vertical = ttk.Scrollbar(panel)
        horizontal = ttk.Scrollbar(panel, orient="horizontal")
        paths = tk.Listbox(panel, height=5, width=22, selectmode="extended",
                           exportselection=False, yscrollcommand=vertical.set,
                           xscrollcommand=horizontal.set)
        paths.grid(row=1, column=0, sticky="nsew")
        vertical.grid(row=1, column=1, sticky="ns")
        horizontal.grid(row=2, column=0, sticky="ew")
        vertical.configure(command=paths.yview)
        horizontal.configure(command=paths.xview)
        return paths

    def scan_pending(self):
        if self.busy:
            return
        self.set_busy(True)
        self.scan_status.set("正在扫描本地 Git 改动…")

        def work():
            try:
                self.events.put(("folders", sync.pending_files()))
            except Exception as exc:
                self.events.put(("folder_error", redact(str(exc))))

        threading.Thread(target=work, daemon=True).start()

    def show_candidates(self, files, error=None):
        self.pending = files
        self.candidates.delete(0, "end")
        counts = sync.folder_counts(files or [])
        root_count = counts.get(".", 0)
        self.candidate_paths = sorted(counts)
        for folder in self.candidate_paths:
            label = ROOT_FOLDER if folder == "." else folder
            self.candidates.insert("end", f"{label}  ·  {counts[folder]} 个文件")
        if root_count:
            for file in sorted(file for file in files if "/" not in file):
                self.candidates.insert("end", f"  {file}")
        if error:
            self.scan_status.set(f"目录扫描失败：{error}")
        elif not files:
            self.scan_status.set("当前没有待提交文件。")
        elif len(counts) == 1 and root_count:
            self.scan_status.set(f"当前只有根目录的 {root_count} 个文件有改动。")
        else:
            self.scan_status.set(f"扫描到 {len(files)} 个待提交文件，分布在 {len(counts)} 个目录位置。")
        if files is not None and not self.seeded_scope:
            self.seeded_scope = True
            self.add_selection(self.candidate_paths)
        self.refresh_preview()

    def selected_folders(self):
        return tuple("." if row == ROOT_FOLDER else row for row in self.folders.get(0, "end"))

    def refresh_preview(self):
        self.preview.delete(0, "end")
        if self.pending is None:
            self.preview.insert("end", "等待可用的目录扫描结果")
            return
        selected = self.selected_folders()
        files = (self.pending if self.full_scope.get()
                 else sync.files_in_folders(self.pending, selected, exact=True))
        for folder, count in sorted(sync.folder_counts(files).items()):
            label = "根目录" if folder == "." else folder
            self.preview.insert("end", f"{label}  ·  {count} 个文件")
            if folder == ".":
                for file in sorted(file for file in files if "/" not in file):
                    self.preview.insert("end", f"  {file}")
        if not files:
            self.preview.insert("end", "当前范围内没有待提交文件" if selected or self.full_scope.get()
                                else "请选择上传范围")

    def select_candidates(self):
        if self.busy:
            return
        self.add_selection(self.candidate_paths[index] for index in self.candidates.curselection()
                           if index < len(self.candidate_paths))

    def add_selection(self, names):
        names = tuple(names)
        if not names:
            return
        existing = self.selected_folders()
        for name in names:
            if name not in existing:
                self.folders.insert("end", ROOT_FOLDER if name == "." else name)
        self.folders.see("end")
        self.full_scope.set(False)
        self.refresh_preview()

    def add_folder(self):
        folder = filedialog.askdirectory(parent=self.root, initialdir=str(sync.ROOT))
        if not folder:
            return
        try:
            names, _ = sync.folder_scope([folder], exact=True)
        except (RuntimeError, OSError) as exc:
            messagebox.showinfo("上传文件夹", str(exc), parent=self.root)
            return
        name = names[0]
        matches = [candidate for candidate in self.candidate_paths
                   if name == "." or candidate == name or candidate.startswith(f"{name}/")]
        self.add_selection(matches or names)

    def remove_folders(self):
        selection = self.folders.curselection()
        for index in reversed(selection):
            self.folders.delete(index)
        if selection:
            self.full_scope.set(False)
        self.refresh_preview()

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
            if name == "上传" and "上传文件夹" in row:
                text.append("选择范围：" + (", ".join(row["上传文件夹"]) if row["上传文件夹"] else "整个仓库"))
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

    def set_busy(self, busy):
        self.busy = busy
        for button in self.buttons:
            button.configure(state="disabled" if busy else "normal")

    def show_progress(self, line):
        self.write(self.output, line, append=True)
        progress = GIT_PERCENT.match(line)
        if progress:
            phase, percent = progress.groups()
            if str(self.bar.cget("mode")) == "indeterminate":
                self.bar.stop()
            self.bar.configure(mode="determinate", value=min(int(percent), 100))
            self.status.set(f"当前阶段  {phase}  {percent}%")
        elif line.startswith("执行 Git "):
            command = line.removeprefix("执行 Git ").split()[0]
            if str(self.bar.cget("mode")) != "indeterminate":
                self.bar.configure(mode="indeterminate", value=0)
                self.bar.start(12)
            self.status.set(GIT_PHASES.get(command, line))

    def start(self, action):
        if self.busy:
            return
        message = self.message.get().strip()
        if action == "upload" and not message:
            messagebox.showinfo("填写版本说明", "请先填写本次更新内容，例如：增加 Git 同步窗口。")
            return
        folders = None
        if action == "upload":
            folders = None if self.full_scope.get() else self.selected_folders()
            if folders == ():
                messagebox.showinfo("选择上传范围", "请添加文件夹，或勾选上传整个仓库。", parent=self.root)
                return
        self.set_busy(True)
        self.logs.select(self.output)
        self.bar.configure(mode="indeterminate", value=0)
        self.bar.start(12)
        self.status.set("正在启动 Git 操作…")
        self.write(self.output, "开始操作 …")
        if action == "upload":
            self.write(self.output, "上传范围：" + (", ".join(folders) if folders else "整个仓库"),
                       append=True)

        def work():
            sync.REPORTER = lambda line: self.events.put(("progress", redact(line)))
            try:
                result = ("done", sync.execute(action, message or None, folders, exact_folders=True))
            except Exception as exc:
                result = ("error", redact(str(exc)))
            finally:
                sync.REPORTER = None
            self.events.put(result)

        threading.Thread(target=work, daemon=True).start()

    def finish(self, kind, value):
        self.set_busy(False)
        self.bar.stop()
        success = kind == "done" and value == 0
        self.bar.configure(mode="determinate", value=100 if success else 0)
        self.refresh()
        if kind == "error":
            result = "操作异常：" + value
        else:
            rows = history()
            row = rows[-1] if rows else {}
            result = f"{row.get('结果', '操作结束')}：{row.get('同步状态', '')}"
            if value:
                result = row.get("错误") or (
                    result if row.get("结果") != "完成" else "本次操作未成功，请查看实时日志。")
        result = redact(result)
        self.summary.set(result)
        self.status.set("操作完成" if success else "操作结束，请查看实时日志")
        self.write(self.output, result, append=True)
        self.scan_pending()

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "progress":
                    self.show_progress(value)
                elif kind in ("folders", "folder_error"):
                    self.set_busy(False)
                    if kind == "folder_error":
                        self.show_candidates(None, error=value)
                    else:
                        self.show_candidates(value)
                else:
                    self.finish(kind, value)
        except queue.Empty:
            pass
        self.root.after(POLL_MS, self.poll)

    def close(self):
        if self.busy:
            messagebox.showinfo("Git 正在处理", "请等待当前操作完成后关闭。")
        else:
            self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    SyncWindow(window)
    window.mainloop()
