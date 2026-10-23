#!/usr/bin/env python3
"""Partner backend example, Python 3.10+, standard library only. Never auto-submits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler, ProxyHandler

PREFIX = '/api/integrations/v1'


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError('Redirect rejected; configure the final gateway origin')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def identifier(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', value):
        raise ValueError('Use a UUID or 1..128 ASCII letters, digits, _ or - for IDs')
    return quote(value, safe='')


class Client:
    def __init__(self, base_url, token):
        parsed = urlsplit(base_url)
        if (parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username
                or parsed.password or parsed.path not in ('', '/') or parsed.query or parsed.fragment):
            raise ValueError('TRAINING_BASE_URL must be a final HTTP(S) origin')
        if not token:
            raise ValueError('Set TRAINING_INTEGRATION_TOKEN in your backend environment')
        self.base = base_url.rstrip('/')
        self.token = token
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, path, body=None, key=None):
        if not path.startswith(PREFIX + '/'):
            raise ValueError('Only integration endpoints are allowed')
        headers = {'Authorization': 'Bearer ' + self.token}
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
            headers['Content-Type'] = 'application/json'
        if key:
            headers['Idempotency-Key'] = key
        with self.opener.open(Request(self.base + path, data=data, headers=headers), timeout=180) as response:
            return json.load(response)

    def download(self, event, directory):
        """Download only from configured gateway, verify before publishing local files."""
        job = identifier(event['job_id'])
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        attachments = []
        seen = set()
        for item in event['artifacts']:
            artifact = identifier(item['artifact_id'])
            if artifact in seen:
                raise ValueError('Duplicate artifact_id')
            seen.add(artifact)
            expected_url = self.base + PREFIX + f'/training-jobs/{job}/artifacts/{artifact}'
            # Never send integration credentials to an event-supplied third-party URL.
            if item['download_url'] != expected_url:
                raise ValueError('Artifact URL differs from configured gateway; check public_url')
            expected_size = item['size_bytes']
            if type(expected_size) is not int or expected_size <= 0:
                raise ValueError('Invalid artifact size')
            if not re.fullmatch('[0-9a-f]{64}', item['sha256']):
                raise ValueError('Invalid artifact digest')
            target = directory / artifact  # External filenames/IDs never become relative paths.
            temporary = directory / (artifact + '.part')
            digest, size = hashlib.sha256(), 0
            try:
                request = Request(expected_url, headers={'Authorization': 'Bearer ' + self.token})
                with self.opener.open(request, timeout=180) as response, temporary.open('wb') as stream:
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > expected_size:
                            raise ValueError('Artifact exceeds declared size')
                        digest.update(chunk)
                        stream.write(chunk)
                    stream.flush()
                    os.fsync(stream.fileno())
                if size != expected_size or digest.hexdigest() != item['sha256']:
                    raise ValueError('Artifact SHA256 or size mismatch')
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            attachments.append({'artifact_id': artifact, 'sha256': item['sha256'],
                                'attachment_id': 'REPLACE_WITH_PERSISTED_ATTACHMENT_ID'})
        save_json(directory / 'event.json', event)
        save_json(directory / 'attachments.template.json', {'artifacts': attachments})
        return {'downloaded': len(attachments), 'directory': str(directory),
                'next': 'Import files into your action attachments, fill real attachment_id, then ack'}

    def acknowledge(self, event, attachments):
        supplied = attachments['artifacts']
        expected = {item['artifact_id']: item['sha256'] for item in event['artifacts']}
        if len(supplied) != len(expected) or len({i['artifact_id'] for i in supplied}) != len(expected):
            raise ValueError('Supply each artifact exactly once')
        for item in supplied:
            attachment = item.get('attachment_id')
            if (expected.get(item['artifact_id']) != item['sha256'] or not isinstance(attachment, str)
                    or not attachment.strip() or attachment.startswith('REPLACE_')):
                raise ValueError('Verified digest and real persisted attachment_id required')
        body = {key: event[key] for key in ('event_id', 'attempt_id', 'delivery_id')}
        body['artifacts'] = supplied
        return self.request(PREFIX + '/training-jobs/' + identifier(event['job_id']) + '/delivery-ack', body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('servers')
    preview = commands.add_parser('preview')
    preview.add_argument('action_id'); preview.add_argument('request_json')
    submit = commands.add_parser('submit', help='Creates a REAL queued training job')
    submit.add_argument('action_id'); submit.add_argument('preview_json'); submit.add_argument('--key', required=True)
    for name in ('status', 'logs', 'event'):
        command = commands.add_parser(name); command.add_argument('job_id')
        if name == 'logs': command.add_argument('--cursor', type=int, default=0)
    download = commands.add_parser('download')
    download.add_argument('event_json'); download.add_argument('--out', required=True)
    ack = commands.add_parser('ack')
    ack.add_argument('event_json'); ack.add_argument('attachments_json')
    args = parser.parse_args()
    client = Client(os.environ.get('TRAINING_BASE_URL', ''), os.environ.get('TRAINING_INTEGRATION_TOKEN', ''))
    if args.command == 'servers': result = client.request(PREFIX + '/servers')
    elif args.command == 'preview':
        result = client.request(PREFIX + '/actions/' + identifier(args.action_id) + '/training-preview', read_json(args.request_json))
    elif args.command == 'submit':
        result = client.request(PREFIX + '/actions/' + identifier(args.action_id) + '/training-jobs',
                                {'preview_id': read_json(args.preview_json)['preview_id']}, args.key)
    elif args.command in ('status', 'logs', 'event'):
        suffix = {'status': '', 'logs': '/logs?cursor=' + str(getattr(args, 'cursor', 0)), 'event': '/delivery-event'}[args.command]
        result = client.request(PREFIX + '/training-jobs/' + identifier(args.job_id) + suffix)
    elif args.command == 'download': result = client.download(read_json(args.event_json), args.out)
    else: result = client.acknowledge(read_json(args.event_json), read_json(args.attachments_json))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    from urllib.error import HTTPError
    try:
        main()
    except HTTPError as error:
        print(f'HTTP {error.code}: {error.read(8192).decode("utf-8", errors="replace")}', file=sys.stderr)
        sys.exit(1)
    except (ValueError, KeyError, OSError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
