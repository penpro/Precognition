"""SQLite index + content-addressed artifact folder. Append-only; nothing is overwritten."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .schemas import GenResult, ReqVerdict

SCHEMA = """
CREATE TABLE IF NOT EXISTS generations(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  req_key TEXT NOT NULL, request TEXT NOT NULL, image_sha TEXT NOT NULL,
  seconds REAL, peak_vram_mb REAL, model_hash TEXT, env TEXT,
  capture_sha TEXT, embed_sha TEXT, warnings TEXT,
  task_id TEXT, arm TEXT, created REAL);
CREATE INDEX IF NOT EXISTS gen_key ON generations(req_key);
CREATE INDEX IF NOT EXISTS gen_task ON generations(task_id, arm);
CREATE TABLE IF NOT EXISTS evaluations(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  image_sha TEXT NOT NULL, task_id TEXT NOT NULL, req_id TEXT NOT NULL,
  evaluator TEXT NOT NULL, passed INTEGER NOT NULL, score REAL, evidence TEXT, created REAL);
CREATE INDEX IF NOT EXISTS eval_img ON evaluations(image_sha, task_id, evaluator);
CREATE TABLE IF NOT EXISTS labels(
  image_sha TEXT NOT NULL, task_id TEXT NOT NULL, req_id TEXT NOT NULL,
  passed INTEGER NOT NULL, labeler TEXT NOT NULL, created REAL,
  PRIMARY KEY(image_sha, task_id, req_id, labeler));
"""


class Store:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.art = self.root / "artifacts"
        self.art.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "precog.db")
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ---- artifacts -------------------------------------------------------
    def _path(self, sha: str, ext: str) -> Path:
        d = self.art / sha[:2]
        d.mkdir(exist_ok=True)
        return d / f"{sha}{ext}"

    @staticmethod
    def _write_atomic(p: Path, data: bytes) -> None:
        """Write to a temp file, flush to disk, then rename. A crash leaves either the complete
        file or no file at this path, never a truncated or zero-filled one that later runs would
        silently reuse (the path is the dedup key and is not re-verified on read)."""
        tmp = p.with_name(p.name + f".tmp{os.getpid()}")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)

    def put_image(self, img: Image.Image) -> str:
        """Identity is the sha256 of raw RGB pixels, so it is independent of PNG encoding."""
        img = img.convert("RGB")
        sha = hashlib.sha256(f"{img.size}".encode() + img.tobytes()).hexdigest()
        p = self._path(sha, ".png")
        if not p.exists():
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            self._write_atomic(p, buf.getvalue())
        return sha

    def image_path(self, sha: str) -> Path:
        return self._path(sha, ".png")

    def put_arrays(self, arrays: dict[str, np.ndarray]) -> str:
        h = hashlib.sha256()
        for k in sorted(arrays):
            a = np.ascontiguousarray(arrays[k])
            h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
        sha = h.hexdigest()
        p = self._path(sha, ".npz")
        if not p.exists():
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays)
            self._write_atomic(p, buf.getvalue())
        return sha

    def arrays_path(self, sha: str) -> Path:
        return self._path(sha, ".npz")

    # ---- rows ------------------------------------------------------------
    def add_generation(self, r: GenResult, task_id: str | None = None, arm: str | None = None) -> int:
        cur = self.db.execute(
            "INSERT INTO generations(req_key,request,image_sha,seconds,peak_vram_mb,model_hash,env,"
            "capture_sha,embed_sha,warnings,task_id,arm,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r.request.key(), r.request.model_dump_json(), r.image_sha, r.seconds, r.peak_vram_mb,
             r.model_hash, json.dumps(r.env), r.capture_sha, r.embed_sha, json.dumps(r.warnings),
             task_id, arm, time.time()))
        self.db.commit()
        return cur.lastrowid

    def has_generation(self, req_key: str, task_id: str | None, arm: str | None) -> bool:
        row = self.db.execute(
            "SELECT 1 FROM generations WHERE req_key=? AND task_id IS ? AND arm IS ? LIMIT 1",
            (req_key, task_id, arm)).fetchone()
        return row is not None

    def add_verdicts(self, image_sha: str, task_id: str, evaluator: str, verdicts: list[ReqVerdict]):
        self.db.executemany(
            "INSERT INTO evaluations(image_sha,task_id,req_id,evaluator,passed,score,evidence,created)"
            " VALUES(?,?,?,?,?,?,?,?)",
            [(image_sha, task_id, v.req_id, evaluator, int(v.passed), v.score,
              json.dumps(v.evidence), time.time()) for v in verdicts])
        self.db.commit()

    def q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        return self.db.execute(sql, args).fetchall()
