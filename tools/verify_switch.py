#!/usr/bin/env python3
"""Send synthetic short/long/short requests to one already-running local V7 server."""
import argparse
import json
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def origin(value):
    u=urlsplit(value)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','::1') or u.username or u.password or u.query or u.fragment or u.path not in ('','/'):
        raise argparse.ArgumentTypeError('use a loopback HTTP server, e.g. http://127.0.0.1:8080')
    return value.rstrip('/')

def run(url, threshold, timeout, get):
    available=get(url+'/tokenize',{'content':' alpha beta gamma delta.'*40,'add_special':False})
    ids=available.get('tokens')
    if not isinstance(ids,list) or len(ids)<8 or any(type(i) is not int or i<0 for i in ids):
        raise ValueError('unexpected /tokenize reply')
    short=ids[:64]
    extended=threshold+128
    prompts=(short,(ids*((extended+len(ids)-1)//len(ids)))[:extended],short)
    results=[]
    for label,prompt in zip(('short-before','long','short-after'),prompts):
        out=get(url+'/completion',{'prompt':prompt,'cache_prompt':False,
                    'n_predict':4,'ignore_eos':True,'temperature':0.0,'seed':7341,
                    'stream':False,'return_tokens':True})
        if out.get('error') or out.get('truncated') or out.get('tokens_predicted')!=4:
            raise ValueError(f'{label}: incomplete /completion response')
        n=out.get('tokens_evaluated')
        if type(n) is not int or not len(prompt)-2<=n<=len(prompt)+2:
            raise ValueError(f'{label}: prompt token count not comparable')
        response=out.get('tokens')
        candidate=('ids',tuple(response)) if isinstance(response,list) and len(response)==4 else ('text',out.get('content'))
        if candidate[1] is None: raise ValueError('no completion payload for reset comparison')
        results.append((candidate,n,out.get('timings',{})))
    if results[0][0]!=results[2][0]:
        raise ValueError('short greedy response changed across bank round-trip (inspect before promotion)')
    rows=[{'case':k,'pp_n':res[1],'timings':res[2]} for k,res in
          zip(('short-before','long','short-after'),results)]
    return {'short_output_identical':True,'short_compare_type':results[0][0][0],
            'must_check_server_log':'confirmed active=long then active=short, no declined/fallback',
            'rows':rows}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',type=origin,default='http://127.0.0.1:8080')
    p.add_argument('--threshold',type=int,default=4096)
    p.add_argument('--timeout',type=int,default=180)
    a=p.parse_args()
    if not 256<=a.threshold<=8192 or not 10<=a.timeout<=3600: p.error('unsafe test size or timeout')
    opener=build_opener(ProxyHandler({}), NoRedirect())
    def get(url,payload):
        req=Request(url,json.dumps(payload).encode(),{'Content-Type':'application/json'})
        with opener.open(req,timeout=a.timeout) as r:
            data=r.read(1<<20)
        return json.loads(data)
    print(json.dumps(run(a.url,a.threshold,a.timeout,get),indent=2))
if __name__=='__main__':
    main()
