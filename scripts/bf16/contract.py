"""Reject drift in the final CLI before either rank group can start."""
import json, os, sys
from pathlib import Path

def require(ok, label):
    if not ok: raise SystemExit('BLOCKED: '+label)

def validate(argv):
    args=[]
    for x in argv:
        args.extend(x.split('=',1) if x.startswith('--') else [x])
    def val(k):
        require(args.count(k)==1,k+' missing or repeated')
        i=args.index(k)+1
        require(i<len(args) and not args[i].startswith('--'),k+' missing value')
        return args[i]
    for k,v in {'--max-model-len':'1048576','--max-num-batched-tokens':'16384','--max-num-seqs':'32','--gpu-memory-utilization':'0.93','--tensor-parallel-size':'8','--data-parallel-size':'4','--data-parallel-size-local':'2','--dtype':'bfloat16','--load-format':'safetensors'}.items():
        require(val(k)==v,k)
    for k in ('--enable-expert-parallel','--enable-prefix-caching'):
        require(args.count(k)==1,k)
    for k in ('--enforce-eager','--no-enable-prefix-caching','--api-key','--num-gpu-blocks-override','--quantization','--kv-cache-memory-bytes'):
        require(k not in args,k+' prohibited')
    d=json.loads(val('--speculative-config'))
    require(d.get('method')=='dspark' and d.get('num_speculative_tokens')==5 and not d.get('enforce_eager'), 'DSpark K=5')
    kv=json.loads(val('--kv-transfer-config'))
    require(kv.get('kv_connector')=='AscendStoreConnector' and kv.get('kv_role')=='kv_both' and kv.get('kv_connector_extra_config',{}).get('backend')=='memcache','external KV connector')
    cfg=json.loads(val('--compilation-config' if '--compilation-config' in args else '-cc'))
    require(cfg.get('cudagraph_mode')=='FULL_DECODE_ONLY','graph mode')
    extra=json.loads(val('--additional-config'))
    require(isinstance(extra,dict),'additional config')
    require(extra.get('enable_fused_mc2',0) in (0,1) and not extra.get('enable_flashcomm1',False),
            'only BF16 plain enable_fused_mc2=1 may be tried; CARN MegaMoE 2/3 and FlashComm1 remain forbidden')
    if '--headless' in args: require(val('--data-parallel-start-rank')=='2','peer DP')
    else: require(val('--host')=='127.0.0.1' and val('--port')=='18124','leader bind')
    return 'headless' if '--headless' in args else 'leader'

if __name__=='__main__':
    role=validate(sys.argv[1:])
    root=Path(__file__).resolve().parent
    require(Path(os.environ['PYTHONPATH'].split(':')[0]).resolve()==root/'compat','BF16 loader priority')
    require(os.environ.get('VLLM_DISABLE_COMPILE_CACHE')=='0','compile cache')
    expected_node='0' if role=='leader' else '1'
    require(os.environ.get('VLLM_CACHE_ROOT')==str(root/'cache'/'tp8-dp4-ep32-bf16-k5'/('node'+expected_node)),'isolated compile cache')
    require(os.environ.get('VLLM_ALLOW_LONG_MAX_MODEL_LEN','0')!='1','length override')
    require(os.environ.get('VLLM_ALLOW_INSECURE_SERIALIZATION','0')!='1','unsafe serialization')
    print('PASS CLI only:',role,'DSpark=5 seq=32 batch=16384 context=1048576 memcache=kv_both utilization=0.93')
