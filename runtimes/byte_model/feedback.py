"""Record a human evaluation against a Beholdd inference request."""

import argparse
import json
import os
from pathlib import Path
import re
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request_id', help='Beholdd chat completion ID in requests.jsonl')
    parser.add_argument('case', help='Short case label such as matrix-webview-01')
    parser.add_argument('outcome', choices=['pass', 'partial', 'fail'])
    parser.add_argument('--mcp', choices=['unused', 'observed', 'verified'], default='unused')
    parser.add_argument('--state', type=Path,
                        default=Path.home() / '.local/state/beholdd/demiurge')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', args.case):
        parser.error('case must be a short identifier')
    try:
        with (args.state / 'requests.jsonl').open() as source:
            request = next((row for row in map(json.loads, source)
                            if row['request_id'] == args.request_id), None)
    except FileNotFoundError:
        parser.error('there is no inference journal yet')
    if request is None or request['status'] != 'completed':
        parser.error('request ID must identify a completed inference')
    verdict = dict(request_id=args.request_id, case=args.case, outcome=args.outcome, mcp=args.mcp,
                   model=request['model'], checkpoint_sha256=request['checkpoint_sha256'],
                   created_unix=int(time.time()))
    line = (json.dumps(verdict, sort_keys=True) + '\n').encode()
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT
    fd = os.open(args.state / 'feedback.jsonl', flags, 0o600)
    with os.fdopen(fd, 'wb', buffering=0) as log:
        if log.write(line) != len(line):
            raise OSError('Incomplete feedback write')
    print(f'Recorded {args.outcome} for {args.case} on {request["model"]}')


if __name__ == '__main__':
    main()
