"""Optional file-integrity demonstration using HMAC-SHA256.
A trusted sender and receiver must share a secret independently.
This does not identify a physical IoT device or implement user login.
"""
import argparse
import hashlib
import hmac
import os
from pathlib import Path

def tag(data, secret):
    return hmac.new(secret,data,hashlib.sha256).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['sign','verify'])
    p.add_argument('file',type=Path)
    p.add_argument('--tag')
    args=p.parse_args()
    key=os.environ.get('IOT_HMAC_KEY','').encode()
    if len(key)<32:
        p.error('Set IOT_HMAC_KEY to an independently shared secret of at least 32 bytes.')
    result=tag(args.file.read_bytes(),key)
    if args.mode=='sign':
        print(result)
    else:
        if not args.tag:
            p.error('--tag is required for verification')
        valid=hmac.compare_digest(result,args.tag)
        print('Verified' if valid else 'Verification failed')
        raise SystemExit(0 if valid else 1)
if __name__=='__main__':
    main()
