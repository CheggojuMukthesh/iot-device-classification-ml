"""Synthetic traffic features, NOT captured network traffic."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
def generate(n=600, seed=42):
    r = np.random.default_rng(seed)
    c = r.integers(0, 3, n)
    scale = np.array([1, 3, 7])[c]
    rate = np.clip(r.normal([.25,.5,.75], .18, (n,3))[np.arange(n),c],0,1)
    return pd.DataFrame(dict(duration=r.gamma(2,scale), protocol_type=r.choice(['tcp','udp'],n),
        service=r.choice(['http','dns','mqtt'],n), flag=r.choice(['SF','S0'],n),
        src_bytes=r.gamma(3,scale*100), dst_bytes=r.gamma(3,scale*180),
        count=r.poisson(scale*4), srv_count=r.poisson(scale*3),
        same_srv_rate=rate, diff_srv_rate=1-rate,
        dst_host_count=r.poisson(scale*10), dst_host_srv_count=r.poisson(scale*7),
        dst_host_same_srv_rate=rate, dst_host_diff_srv_rate=1-rate,
        device_category=np.array(['sensor','smart_plug','camera'])[c]))
if __name__ == '__main__':
    (ROOT/'data').mkdir(exist_ok=True)
    generate().to_csv(ROOT/'data/synthetic_iot.csv',index=False)
    generate(12,99).drop(columns='device_category').to_csv(ROOT/'data/synthetic_test.csv',index=False)
