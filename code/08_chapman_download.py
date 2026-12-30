import os,re,time,urllib.request,urllib.parse,numpy as np,concurrent.futures as cf,subprocess,shutil
from scipy.signal import resample_poly
C=os.environ['CS_WORKDIR']+'/.cache';D=C+'/chap';os.makedirs(D,exist_ok=True);B='https://physionet-open.s3.amazonaws.com/'
def rd(u):
    for i in range(6):
        try: return urllib.request.urlopen(u,timeout=30).read()
        except Exception as e: err=e;time.sleep(1+i)
    raise err
def lsall(prefix):
    out=[];tok=None
    while True:
        t=rd(B+'?list-type=2&max-keys=1000&prefix='+prefix+('&continuation-token='+urllib.parse.quote(tok,safe='') if tok else '')).decode()
        out+=re.findall(r'<Key>([^<]*\.mat)</Key>',t);m=re.search(r'<NextContinuationToken>(.*?)</Next',t)
        if not m: return out
        tok=m.group(1).replace('&amp;','&')
t0=time.time()
for i in range(1,47):
    out=D+f'/{i:02d}.npz'
    if os.path.exists(out): continue
    K=lsall(f'ecg-arrhythmia/1.0.0/WFDBRecords/{i:02d}/');tmp=D+'/tmp';shutil.rmtree(tmp,ignore_errors=True);os.makedirs(tmp)
    cfg=''.join(f'url="{B}{k[:-3]}{e}"\noutput="{tmp}/{k.split("/")[-1][:-3]}{e}"\n' for k in K for e in ('hea','mat'))
    open(D+'/cfg','w').write(cfg)
    for a in range(3):
        subprocess.run(['curl','-s','-f','-Z','--parallel-max','40','--max-time','900','--connect-timeout','20','--speed-limit','1000','--speed-time','20','--retry','4','-K',D+'/cfg'])
        miss=[k for k in K if not all(os.path.exists(f'{tmp}/{k.split("/")[-1][:-3]}{e}') for e in ('hea','mat'))]
        if not miss: break
        open(D+'/cfg','w').write(''.join(f'url="{B}{k[:-3]}{e}"\noutput="{tmp}/{k.split("/")[-1][:-3]}{e}"\n' for k in miss for e in ('hea','mat')))
    R=[]
    for k in K:
        n=k.split('/')[-1][:-4]
        try:
            h=open(f'{tmp}/{n}.hea').read();b=open(f'{tmp}/{n}.mat','rb').read();x=np.frombuffer(b[24:],'<i2').reshape(5000,12).astype(np.float32)
            g=lambda s:(re.search('#'+s+r': *(.*)',h) or [0,''])[1].strip()
            R.append((n,g('Age'),g('Sex'),g('Dx'),np.clip(resample_poly(x,1,5,axis=0),-32000,32000).astype(np.int16)))
        except Exception as e: print('bad',n,str(e)[:60])
    np.savez(out,id=[r[0] for r in R],age=[r[1] for r in R],sex=[r[2] for r in R],dx=[r[3] for r in R],x=np.stack([r[4] for r in R]))
    print(i,len(K),len(R),round(time.time()-t0),flush=True)
shutil.rmtree(D+'/tmp')
