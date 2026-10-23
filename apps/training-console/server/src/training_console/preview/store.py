"""SQLite transactions atomically publish complete immutable JSON documents."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sqlite3
import threading
import time
from uuid import uuid4

from .assets import ASSET
from .protocol import Problem, decode, validate

CLIP_COLUMNS = 'clip_id, job_id, attempt_id, epoch, sha256, received_at, duration, frame_count'


def now():
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


class ClipStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.directory / 'preview.sqlite3', check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.db.executescript('''
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS sessions (
                job_id TEXT PRIMARY KEY, attempt_id TEXT NOT NULL,
                epoch INTEGER, revision INTEGER NOT NULL, state TEXT NOT NULL,
                created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS clips (
                clip_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, attempt_id TEXT NOT NULL,
                epoch INTEGER NOT NULL, sha256 TEXT NOT NULL, received_at TEXT NOT NULL,
                duration REAL NOT NULL, frame_count INTEGER NOT NULL, body BLOB NOT NULL,
                UNIQUE(job_id, attempt_id, epoch));
            CREATE TABLE IF NOT EXISTS subscriptions (
                id TEXT PRIMARY KEY, job_id TEXT NOT NULL, expires REAL NOT NULL);
        ''')
        with self.transaction():
            if not self.db.execute('SELECT 1 FROM sessions LIMIT 1').fetchone():
                self.db.execute('INSERT INTO sessions VALUES (?, ?, NULL, 1, ?, ?)',
                                (str(uuid4()), str(uuid4()), 'open', now()))

    @contextmanager
    def transaction(self):
        with self.lock:
            with self.db:
                yield

    def close(self):
        with self.lock:
            self.db.close()

    def session(self, job_id=None):
        with self.lock:
            row = (self.db.execute('SELECT * FROM sessions WHERE job_id=?', (job_id,)).fetchone()
                   if job_id else self.db.execute('SELECT * FROM sessions ORDER BY created_at LIMIT 1').fetchone())
            if row is None:
                raise Problem(404, 'JOB_NOT_FOUND', 'Unknown local preview session')
            return dict(row)

    def _descriptor(self, row):
        return {key: row[key] for key in ('clip_id', 'attempt_id', 'epoch', 'sha256', 'received_at', 'frame_count')} | {
            'duration_s': row['duration'],
            'download_url': f'/api/integrations/v1/training-jobs/{row["job_id"]}/attempts/{row["attempt_id"]}/preview/clips/{row["clip_id"]}'}

    def latest(self, job_id):
        with self.lock:
            session = self.session(job_id)
            row = self.db.execute(f'SELECT {CLIP_COLUMNS} FROM clips WHERE job_id=? AND attempt_id=? ORDER BY epoch DESC LIMIT 1',
                                  (job_id, session['attempt_id'])).fetchone()
            return {'job_id': job_id, 'attempt_id': session['attempt_id'],
                    'training_epoch': session['epoch'], 'stream_revision': session['revision'],
                    'stream_status': session['state'], 'status': 'running' if session['state'] == 'open' else 'succeeded',
                    'latest': self._descriptor(row) if row else None}

    def ensure_job(self, job_id, attempt_id):
        with self.transaction():
            self.db.execute('INSERT OR IGNORE INTO sessions VALUES (?, ?, NULL, 1, ?, ?)',
                            (job_id,attempt_id,'open',now()))
            if self.session(job_id)['attempt_id'] != attempt_id:
                raise Problem(409,'ATTEMPT_CHANGED','Preview attempt changed')

    def publish(self, raw, job_id, attempt_id, epoch, *, training=False):
        clip = validate(decode(raw), ASSET, job_id=job_id, attempt_id=attempt_id, epoch=epoch,
                        allowed_sources=('training',) if training else ('simulation', 'recording'))
        digest = hashlib.sha256(raw).hexdigest()
        with self.transaction():
            session = self.session(job_id)
            # Idempotency is checked before stale/closed checks. Successful old retries never republish.
            existing = self.db.execute(f'SELECT {CLIP_COLUMNS} FROM clips WHERE job_id=? AND attempt_id=? AND epoch=?',
                                       (job_id, attempt_id, epoch)).fetchone()
            if existing:
                if existing['sha256'] == digest and existing['clip_id'] == clip['clip_id']:
                    return 200, self._descriptor(existing) | {'duplicate': True}
                raise Problem(409, 'CLIP_CONFLICT', 'This epoch already has different immutable data')
            if self.db.execute('SELECT 1 FROM clips WHERE clip_id=?', (clip['clip_id'],)).fetchone():
                raise Problem(409, 'CLIP_CONFLICT', 'clip_id already belongs to another publication')
            if session['attempt_id'] != attempt_id:
                raise Problem(409, 'ATTEMPT_CHANGED', 'The training attempt has changed')
            if session['state'] != 'open':
                raise Problem(409, 'STREAM_CLOSED', 'This preview stream is closed')
            if session['epoch'] is not None and epoch <= session['epoch']:
                raise Problem(409, 'STALE_EPOCH', 'Epoch must advance the current stream')
            self.db.execute('INSERT INTO clips VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                            (clip['clip_id'], job_id, attempt_id, epoch, digest, now(),
                             clip['duration_s'], len(clip['frames']), raw))
            self.db.execute('UPDATE sessions SET epoch=?, revision=revision+1 WHERE job_id=?', (epoch, job_id))
            if training:
                self.db.execute('DELETE FROM clips WHERE job_id=? AND epoch<?',(job_id,epoch-1))
            row = self.db.execute(f'SELECT {CLIP_COLUMNS} FROM clips WHERE clip_id=?', (clip['clip_id'],)).fetchone()
            return 201, self._descriptor(row) | {'duplicate': False}

    def read(self, job_id, attempt_id, clip_id):
        with self.lock:
            row = self.db.execute('SELECT * FROM clips WHERE job_id=? AND attempt_id=? AND clip_id=?',
                                  (job_id, attempt_id, clip_id)).fetchone()
            if row is None:
                raise Problem(404, 'CLIP_NOT_FOUND', 'Unknown clip')
            return bytes(row['body']), row['sha256']

    def restart(self, job_id, expected):
        with self.transaction():
            if self.session(job_id)['attempt_id'] != expected:
                raise Problem(409, 'ATTEMPT_CHANGED', 'The training attempt has changed')
            self.db.execute('UPDATE sessions SET attempt_id=?, epoch=NULL, revision=revision+1, state=? WHERE job_id=?',
                            (str(uuid4()), 'open', job_id))
            return self.latest(job_id)

    def finish(self, job_id, expected):
        with self.transaction():
            if self.session(job_id)['attempt_id'] != expected:
                raise Problem(409, 'ATTEMPT_CHANGED', 'The training attempt has changed')
            self.db.execute('UPDATE sessions SET state=?, revision=revision+1 WHERE job_id=? AND state!=?',
                            ('closed', job_id, 'closed'))
            return self.latest(job_id)

    def subscribe(self, job_id, subscription_id=None):
        with self.transaction():
            self.db.execute('DELETE FROM subscriptions WHERE expires<=?', (time.time(),))
            if self.session(job_id)['state'] != 'open':
                raise Problem(409, 'STREAM_CLOSED', 'No subscription needed for a closed stream')
            if subscription_id:
                row = self.db.execute('SELECT * FROM subscriptions WHERE id=? AND job_id=? AND expires>?',
                                      (subscription_id, job_id, time.time())).fetchone()
                if row is None:
                    raise Problem(404, 'SUBSCRIPTION_EXPIRED', 'Create a new viewing subscription')
            subscription_id = subscription_id or str(uuid4())
            expires = time.time() + 30
            self.db.execute('INSERT OR REPLACE INTO subscriptions VALUES (?, ?, ?)', (subscription_id, job_id, expires))
            return {'subscription_id': subscription_id,
                    'expires_at': datetime.fromtimestamp(expires, timezone.utc).isoformat().replace('+00:00', 'Z')}

    def subscribers(self, job_id):
        with self.transaction():
            self.db.execute('DELETE FROM subscriptions WHERE expires<=?', (time.time(),))
            return self.db.execute('SELECT COUNT(*) FROM subscriptions WHERE job_id=?', (job_id,)).fetchone()[0]
