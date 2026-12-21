"""Приём и проверка загруженных файлов (TXT / JSON / ZIP)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from . import metrics
from .config import Settings


class UploadError(Exception):
    """Ошибка загрузки: сообщение для пользователя и список отклонённых файлов."""
    def __init__(self, message: str, rejected: list[dict[str, str]] | None = None):
        super().__init__(message)
        self.message = message
        self.rejected = rejected or []


@dataclass
class Document:
    """Принятый документ (звонок): отображаемое имя, текст и путь хранения."""
    name: str          # отображаемое имя (используется в «источник»)
    text: str
    stored: str = ""   # путь относительно папки задания


@dataclass
class IngestResult:
    """Итог приёма файлов: документы, счётчики, отклонённые файлы."""
    docs: list[Document] = field(default_factory=list)
    files_uploaded: int = 0
    duplicates: int = 0
    rejected: list[dict[str, str]] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _decode_text(data: bytes) -> str | None:
    """Декодирует байты в текст (UTF-8 с BOM или cp1251); бинарные данные возвращают None."""
    if b"\x00" in data[:4096]:
        return None
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return None


def _letters_count(text: str) -> int:
    """Сколько букв в тексте (порог «есть ли вообще текст»)."""
    return sum(1 for ch in text[:200000] if ch.isalpha())


def _normalize_json(text: str) -> str | None:
    """Если текст — JSON, извлекаем содержимое в читаемый текст."""
    stripped = text.strip()
    if not stripped or stripped[0] not in "[{":
        return None
    try:
        data = json.loads(stripped)
    except Exception:
        return None
    # массив реплик вида {"role"/"speaker", "text"/"content", "time"?}
    if isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
        keys = set().union(*[set(x.keys()) for x in data])
        role_k = next((k for k in ("role", "speaker", "author", "from") if k in keys), None)
        text_k = next((k for k in ("text", "content", "message", "utterance") if k in keys), None)
        if text_k:
            lines = []
            for x in data:
                t = str(x.get(text_k) or "").strip()
                if not t:
                    continue
                role = str(x.get(role_k) or "").strip() if role_k else ""
                tm = str(x.get("time") or x.get("timestamp") or "").strip()
                prefix = ", ".join(p for p in (role, tm) if p)
                lines.append(f"{prefix}, {t}" if prefix else t)
            if lines:
                return "\n".join(lines)
    # произвольная структура: собираем строковые значения по порядку
    out: list[str] = []

    def walk(v):
        """Рекурсивно собирает строковые значения из JSON в порядке обхода."""
        if isinstance(v, str):
            s = v.strip()
            if s:
                out.append(s)
        elif isinstance(v, list):
            for i in v:
                walk(i)
        elif isinstance(v, dict):
            for k, val in v.items():
                walk(val)

    walk(data)
    return "\n".join(out) if out else None


def _prepare_text(filename: str, data: bytes) -> tuple[str | None, str | None]:
    """Возвращает (нормализованный текст, причина_отказа)."""
    text = _decode_text(data)
    if text is None:
        return None, "binary_or_encoding"
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".json":
        normalized = _normalize_json(text)
        if normalized is not None:
            text = normalized
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text or _letters_count(text) < 20:
        return None, "no_text"
    return text, None


def _safe_display_name(base: str, used: set[str]) -> str:
    """Делает безопасное уникальное отображаемое имя файла."""
    base = base.replace("\\", "/").split("/")[-1].strip() or "document.txt"
    base = re.sub(r"[\x00-\x1f]", "", base)
    if base in used:
        stem, ext = os.path.splitext(base)
        i = 2
        while f"{stem} ({i}){ext}" in used:
            i += 1
        base = f"{stem} ({i}){ext}"
    used.add(base)
    return base


def ingest_uploads(items: list[dict], job_dir: Path, s: Settings) -> IngestResult:
    """items: [{"filename": str, "data": bytes, "too_large": bool}]."""
    res = IngestResult()
    uploads_dir = job_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    res.files_uploaded = len(items)
    seen_hash: set[str] = set()
    used_names: set[str] = set()
    raw_docs: list[tuple[str, str]] = []
    total_bytes = 0

    def reject(name: str, reason: str):
        """Учитывает отклонённый файл в списке и метриках."""
        res.rejected.append({"file": name, "reason": reason})
        metrics.FILES_REJECTED.labels(reason=reason).inc()
        metrics.FILES_TOTAL.labels(result="rejected").inc()

    if len(items) > s.max_files:
        raise UploadError(f"Слишком много файлов: {len(items)} (максимум {s.max_files}).")

    zip_docs = 0
    zip_uncompressed = 0

    for it in items:
        name = str(it.get("filename") or "file")
        data = it.get("data") or b""
        ext = os.path.splitext(name.lower())[1]
        if it.get("too_large"):
            reject(name, "too_large")
            continue
        if ext not in (".txt", ".json", ".zip"):
            reject(name, "unsupported_format")
            continue
        if ext == ".zip":
            if len(data) > s.max_zip_size:
                reject(name, "too_large")
                continue
            try:
                zf = zipfile.ZipFile(io.BytesIO(data))
            except Exception:
                reject(name, "bad_zip")
                continue
            with zf:
                infos = [i for i in zf.infolist() if not i.is_dir()]
                # проверки до распаковки
                if len(infos) > s.max_zip_files:
                    reject(name, "limit_files")
                    continue
                if sum(i.file_size for i in infos) + zip_uncompressed > s.max_total_size:
                    reject(name, "limit_total_size")
                    continue
                if any((".." in i.filename.replace("\\", "/").split("/")) or i.filename.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", i.filename) for i in infos):
                    reject(name, "bad_zip")
                    continue
                if any(i.filename.lower().endswith(".zip") for i in infos):
                    reject(name, "nested_zip")
                    continue
                for info in infos:
                    fname = info.filename
                    base = fname.replace("\\", "/").split("/")[-1]
                    if not base or base.startswith(".") or "__MACOSX" in fname:
                        continue
                    fext = os.path.splitext(base.lower())[1]
                    if fext not in (".txt", ".json"):
                        reject(f"{name}/{base}", "unsupported_format")
                        continue
                    if info.file_size > s.max_file_size:
                        reject(f"{name}/{base}", "too_large")
                        continue
                    if zip_docs >= s.max_zip_files:
                        reject(f"{name}/{base}", "limit_files")
                        continue
                    try:
                        with zf.open(info) as f:
                            content = f.read(s.max_file_size + 1)
                    except Exception:
                        reject(f"{name}/{base}", "bad_zip")
                        continue
                    if len(content) > s.max_file_size:
                        reject(f"{name}/{base}", "too_large")
                        continue
                    zip_docs += 1
                    zip_uncompressed += len(content)
                    if zip_uncompressed > s.max_total_size:
                        reject(f"{name}/{base}", "limit_total_size")
                        continue
                    text, err = _prepare_text(base, content)
                    if err:
                        reject(f"{name}/{base}", err)
                        continue
                    raw_docs.append((base, text))
            continue

        # одиночный txt/json
        if len(data) > s.max_file_size:
            reject(name, "too_large")
            continue
        total_bytes += len(data)
        if total_bytes > s.max_total_size:
            raise UploadError(f"Суммарный размер файлов превышает {s.max_total_size // (1024 * 1024)} МБ.")
        text, err = _prepare_text(name, data)
        if err:
            reject(name, err)
            continue
        raw_docs.append((name, text))

    # дедупликация по содержимому и сохранение
    docs: list[Document] = []
    for idx, (name, text) in enumerate(raw_docs, start=1):
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h in seen_hash:
            res.duplicates += 1
            continue
        seen_hash.add(h)
        display = _safe_display_name(name, used_names)
        stored = f"uploads/{idx:04d}.txt"
        (job_dir / "uploads" / f"{idx:04d}.txt").write_text(text, encoding="utf-8")
        docs.append(Document(name=display, text=text, stored=stored))
        metrics.FILES_TOTAL.labels(result="accepted").inc()

    res.docs = docs
    res.stats = {
        "files_uploaded": res.files_uploaded,
        "docs": len(docs),
        "duplicates": res.duplicates,
        "rejected": res.rejected,
        "zip_fragments": zip_docs,
    }
    if not docs:
        reason_map = {
            "too_large": "слишком большой файл",
            "unsupported_format": "формат не поддерживается (нужен TXT, JSON или ZIP)",
            "binary_or_encoding": "не удалось прочитать как текст",
            "no_text": "в файле нет текста",
            "bad_zip": "повреждённый архив",
            "limit_files": "слишком много файлов в архиве",
            "limit_total_size": "превышен общий размер",
            "nested_zip": "вложенные архивы не поддерживаются",
        }
        details = "; ".join(f"{r['file']}: {reason_map.get(r['reason'], r['reason'])}" for r in res.rejected[:5])
        raise UploadError(f"Файлы не приняты: {details or 'нет подходящих файлов'}", res.rejected)
    return res
