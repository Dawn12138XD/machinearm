"""Versioned YAML manifests and bounded telemetry storage (rad, s, N m, C)."""
import csv
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[1] / "local"
SCHEMA = 1
TELEMETRY_LENGTH = 3000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fh:
        temp = Path(fh.name)
        try:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        except BaseException:
            fh.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,80}", value):
        raise ValueError("档案标识只能使用字母、数字、点、下划线和短横线")
    return value


class Archive:
    """root contains immutable versions and a replace-on-save workspace pointer."""
    KINDS = {"models", "scenes", "devices", "calibrations", "policies", "workspaces"}

    def __init__(self, root=ROOT):
        self.root = Path(root)

    def path(self, kind, identity, version):
        if kind not in self.KINDS:
            raise ValueError("档案类型错误")
        return self.root / kind / identifier(identity) / identifier(version)

    def save(self, kind, identity, fields, assets=None):
        version = uuid4().hex
        target = self.path(kind, identity, version)
        target.parent.mkdir(parents=True, exist_ok=True)
        manifest = {"schema_version": SCHEMA, "kind": kind, "id": identity, "version": version,
                    "utc": datetime.now(timezone.utc).isoformat(), "fields": _plain(fields),
                    "assets": {name: digest(data) for name, data in (assets or {}).items()}}
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            stage = Path(temp) / "version"
            stage.mkdir()
            for name, data in (assets or {}).items():
                file = self.asset(stage, name)
                atomic_write(file, data)
            atomic_write(stage / "manifest.yaml",
                         yaml.safe_dump(manifest, allow_unicode=True).encode("utf-8"))
            stage.rename(target)
        return f"{identity}/{version}"

    @staticmethod
    def asset(directory, name):
        candidate = (directory / name).resolve()
        if not candidate.is_relative_to(directory.resolve()) or candidate == directory.resolve():
            raise ValueError("档案资源路径越界")
        return candidate

    def load(self, kind, ref):
        identity, version = ref.split("/")
        path = self.path(kind, identity, version)
        manifest = yaml.safe_load((path / "manifest.yaml").read_text(encoding="utf-8"))
        if (not isinstance(manifest, dict)
                or (manifest.get("schema_version"), manifest.get("kind"), manifest.get("id"),
                    manifest.get("version")) != (SCHEMA, kind, identity, version)):
            raise ValueError("档案版本或身份无效")
        for name, expected in manifest["assets"].items():
            if digest(self.asset(path, name).read_bytes()) != expected:
                raise ValueError(f"资源哈希不匹配 {name}")
        return manifest["fields"], path

    def list(self, kind):
        if kind not in self.KINDS:
            raise ValueError("档案类型错误")
        return ["/".join(p.parts[-3:-1]) for p in
                sorted((self.root / kind).glob("*/*/manifest.yaml"))]

    def workspace(self, value=None):
        pointer = self.root / "workspace.txt"
        if value is not None:
            ref = self.save("workspaces", "current", value)
            atomic_write(pointer, ref.encode())
        if pointer.is_file():
            fields, _ = self.load("workspaces", pointer.read_text(encoding="utf-8").strip())
            if not isinstance(fields, dict) or not isinstance(fields.get("scene", "dual"), str):
                raise ValueError("工作空间的场景引用无效")
            for key in ("tcp", "devices", "calibrations", "policies"):
                refs = fields.get(key, {})
                if not isinstance(refs, dict) or any(not isinstance(group, str) or
                        ref is not None and not isinstance(ref, str) for group, ref in refs.items()):
                    raise ValueError(f"工作空间的 {key} 引用无效")
            if fields.get("group") is not None and not isinstance(fields["group"], str):
                raise ValueError("工作空间的操作组无效")
            return fields
        return {}

    @staticmethod
    def references(kind, fields):
        refs = set()
        base = fields.get("tcp_base", fields.get("joint_base", ""))
        if kind == "models" and base.startswith(("model:", "scene:")):
            prefix, ref = base.split(":", 1)
            refs.add((prefix+"s", ref))
        if kind == "scenes":
            refs.update(("models", ref[6:]) for ref in fields.get("component_versions", {})
                        if ref.startswith("model:"))
        if kind == "calibrations" and fields.get("device"):
            refs.add(("devices", fields["device"]))
        if kind == "workspaces":
            name = fields.get("scene", "")
            if name.startswith(("model:", "scene:")):
                prefix, ref = name.split(":", 1)
                refs.add((prefix+"s", ref))
            for category in ("devices", "calibrations", "policies"):
                refs.update((category, ref) for ref in fields.get(category, {}).values() if ref)
        return refs

    def bundle(self, kind, ref, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        pending, visited = [(kind, ref)], set()
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            output = Path(temp)/"archive.zip"
            with ZipFile(output, "w", compression=ZIP_DEFLATED) as zipfile:
                while pending:
                    current = pending.pop()
                    if current in visited:
                        continue
                    visited.add(current)
                    category, reference = current
                    fields, directory = self.load(category, reference)
                    manifest = yaml.safe_load((directory/"manifest.yaml").read_text(encoding="utf-8"))
                    for filename in ("manifest.yaml", *manifest["assets"]):
                        path = self.asset(directory, filename)
                        zipfile.write(path, f"{category}/{reference}/{filename}")
                    pending.extend(self.references(category, fields))
                zipfile.writestr("bundle.yaml", yaml.safe_dump({"schema_version": SCHEMA,
                                                                 "root": [kind, ref]}))
            os.replace(output, destination)
        return str(destination)

    def import_bundle(self, source):
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root) as temp, ZipFile(source) as zipfile:
            stage = Archive(temp)
            members = zipfile.infolist()
            if len(members) > 5000 or sum(m.file_size for m in members) > 800_000_000:
                raise ValueError("档案包超过资源限制")
            entries = {item.filename for item in members}
            if len(entries) != len(members) or "bundle.yaml" not in entries:
                raise ValueError("档案包索引无效或有重复文件")
            index = yaml.safe_load(zipfile.read("bundle.yaml"))
            if index["schema_version"] != SCHEMA:
                raise ValueError("档案包版本不支持")
            pending, visited = [tuple(index["root"])], {}
            while pending:
                kind, ref = pending.pop()
                if (kind, ref) in visited:
                    continue
                identity, version = ref.split("/")
                directory = stage.path(kind, identity, version)
                stem = f"{kind}/{ref}/"
                used = set()
                for name in (n for n in entries if n.startswith(stem)):
                    file = stage.asset(directory, name[len(stem):])
                    atomic_write(file, zipfile.read(name))
                    used.add(name[len(stem):])
                metadata, _ = stage.load(kind, ref)
                manifest = yaml.safe_load((directory/"manifest.yaml").read_text(encoding="utf-8"))
                if used != {"manifest.yaml", *manifest["assets"]}:
                    raise ValueError("档案包存在未声明的资源")
                target = self.path(kind, identity, version)
                if target.exists():
                    self.load(kind, ref)
                    if (target/"manifest.yaml").read_bytes() != (directory/"manifest.yaml").read_bytes():
                        raise ValueError(f"同一版本在本地已有不同内容 {kind}/{ref}")
                visited[(kind, ref)] = (directory, target)
                pending.extend(self.references(kind, metadata))
            for directory, target in reversed(list(visited.values())):
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    directory.rename(target)
        return tuple(index["root"])

    def retire(self, kind, ref):
        identity, version = ref.split("/")
        self.load(kind, ref)
        for other_kind in self.KINDS:
            for other_ref in self.list(other_kind):
                if (other_kind, other_ref) == (kind, ref):
                    continue
                fields, _ = self.load(other_kind, other_ref)
                if (kind, ref) in self.references(other_kind, fields):
                    raise ValueError(f"仍被 {other_kind}/{other_ref} 引用")
        self._check_recordings(kind, ref)
        pointer = self.root/"workspace.txt"
        if kind == "workspaces" and pointer.is_file() and pointer.read_text().strip() == ref:
            raise ValueError("当前工作空间仍在使用该版本")
        destination = self.root/"backups"/kind/identity/version
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.path(kind, identity, version).rename(destination)

    def _check_recordings(self, kind, ref):
        field = {"models": "model", "scenes": "model", "devices": "device",
                 "calibrations": "calibration", "policies": "policy"}.get(kind)
        if field is None:
            return
        expected = f"{kind[:-1]}:{ref}" if field == "model" else ref
        for path in (self.root/"recordings").glob("*.json"):
            rows = json.loads(path.read_text(encoding="utf-8"))
            if any(row.get(field) == expected for row in rows):
                raise ValueError(f"仍被会话记录 {path.stem} 引用")


class Telemetry:
    """Bounded live sample history and a per-motion-session export snapshot."""
    def __init__(self):
        self.rows = deque(maxlen=TELEMETRY_LENGTH)

    def add(self, rows):
        self.rows.extend(rows)

    @staticmethod
    def export(path, rows):
        path = Path(path)
        rows = _plain(list(rows))
        if not rows:
            raise ValueError("当前会话尚无记录")
        if path.suffix.lower() == ".json":
            atomic_write(path, json.dumps(rows, ensure_ascii=False, allow_nan=False,
                                          indent=2).encode("utf-8"))
        elif path.suffix.lower() == ".csv":
            import io
            buf = io.StringIO(newline="")
            writer = csv.DictWriter(buf, delimiter=",", fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
            atomic_write(path, buf.getvalue().encode("utf-8-sig"))
        else:
            raise ValueError("请选择 CSV 或 JSON")
