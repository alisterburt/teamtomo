import time, torch
from common import *
d=3
imgs, px = downsampled_images(d); pre = warp_preprocess(imgs); xyz = position_grid(px)
wts, tts = warp_tilt_series(imgs, px), tt_tilt_series(px)
vw = recon_warp(wts, pre, xyz, px)
for v in [dict(), dict(weight_mode='warp'), dict(sinc2=False), dict(weight_mode='warp', sinc2=False), dict(weight_mode='warp', sinc2=False, fftfreq_max=1.0)]:
    t=time.time(); vt = recon_tt(tts, pre, xyz, **(v or dict(weight_mode='teamtomo')))
    f = fsc(vw, vt)
    print(v, f'{time.time()-t:.1f}s corr {pearson(vw, vt).mean():.4f} fsc@[8,16,24,32,40,48] {[round(x,3) for x in f[[8,16,24,32,40,48]].tolist()]}  std ratio {(vt.std()/vw.std()):.3g}')
