#!/usr/bin/env python3
"""Durable callback inbox example. Does not import attachments or acknowledge delivery."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sqlite3
from uuid import UUID

from client import save_json


def make_server(host, port, directory, token):
    if len(token) < 32:
        raise ValueError('Set an independent TRAINING_CALLBACK_TOKEN of at least 32 characters')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(directory / 'inbox.sqlite3', check_same_thread=False)
    database.execute('PRAGMA synchronous=FULL')
    database.execute('CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, body TEXT NOT NULL)')
    database.commit()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def reply(self, status, body):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers(); self.wfile.write(raw)

        def do_POST(self):
            if self.path != '/training/events': return self.reply(404, {'error': 'not found'})
            if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + token):
                return self.reply(401, {'error': 'unauthorized'})
            try:
                size = int(self.headers.get('Content-Length', '-1'))
                if self.headers.get('Transfer-Encoding') or not 0 < size <= 1024 * 1024:
                    return self.reply(413, {'error': 'bounded Content-Length required'})
                if self.headers.get_content_type() != 'application/json':
                    return self.reply(415, {'error': 'application/json required'})
                self.connection.settimeout(10)
                event = json.loads(self.rfile.read(size))
                event_id = event['event_id']
                if str(UUID(event_id)) != event_id: raise ValueError('Invalid event ID')
                if (event['event_type'] != 'training.artifacts_ready' or event['schema_version'] != '1'
                        or self.headers.get('X-Event-Id') != event_id or not isinstance(event['artifacts'], list)):
                    raise ValueError('Invalid event')
                for key in ('delivery_id', 'job_id', 'attempt_id'): UUID(event[key])
                canonical = json.dumps(event, sort_keys=True, ensure_ascii=False, allow_nan=False)
                old = database.execute('SELECT body FROM events WHERE event_id=?', (event_id,)).fetchone()
                if old and old[0] != canonical:
                    return self.reply(409, {'error': 'event_id reused with different payload'})
                # Event JSON is an operator-friendly export; SQLite is the durable inbox.
                save_json(directory / (event_id + '.json'), event)
                with database:
                    database.execute('INSERT OR IGNORE INTO events VALUES (?,?)', (event_id, canonical))
                return self.reply(202, {'event_id': event_id, 'accepted': True})
            except (ValueError, KeyError, TypeError):
                return self.reply(422, {'error': 'invalid event'})
            except (OSError, sqlite3.Error):
                return self.reply(503, {'error': 'inbox unavailable; retry'})

    server = HTTPServer((host, port), Handler)
    server.inbox = database
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1'); parser.add_argument('--port', type=int, default=8380)
    parser.add_argument('--data-dir', type=Path, required=True)
    args = parser.parse_args()
    server = make_server(args.host, args.port, args.data_dir, os.environ.get('TRAINING_CALLBACK_TOKEN', ''))
    print(f'Callback inbox: http://{args.host}:{server.server_port}/training/events', flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close(); server.inbox.close()


if __name__ == '__main__': main()
