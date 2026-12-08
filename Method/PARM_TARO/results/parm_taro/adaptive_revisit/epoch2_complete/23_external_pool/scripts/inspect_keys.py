import json,sys
p=sys.argv[1]
with open(p,encoding='utf-8') as f:
    r=json.loads(f.readline())
print({k:(v if not isinstance(v,str) or len(v)<60 else v[:25]+'...[%d chars]'%len(v)) for k,v in r.items() if k not in('response_0','response_1')})
