"""Rebuild a NIRx-Aurora Homer (.nirs) file from the raw .wl1/.wl2 intensities, the probe of a template .nirs with the
identical montage, the sampling rate and the _lsl.tri triggers. The pipeline reads only d, t and the probe; s is filled
for completeness (Aurora convention: column j = trigger value j for 1..4, triggers 5 and 0 share column 5).
    uv run python analysis/make_nirs.py <wl1> <wl2> <template.nirs> <lsl.tri|none> <fs> <out.nirs>
"""
import sys, numpy as np, scipy.io as sio
wl1, wl2, template, tri, fs, out = sys.argv[1:7]
w1 = np.loadtxt(wl1); w2 = np.loadtxt(wl2); assert w1.shape == w2.shape and w1.shape[1] == 97, w1.shape
d = np.hstack([w1, w2]); n = d.shape[0]
t = (np.arange(n) / float(fs)).reshape(-1, 1)
tmpl = sio.loadmat(template)
s = np.zeros((n, 5))
if tri != 'none':
    for line in open(tri):
        parts = line.strip().split(';')
        if len(parts) < 3: continue
        idx, val = int(parts[1]), int(parts[2]); col = 5 if val in (0, 5) else val
        assert 0 <= idx < n; s[idx, col - 1] = 1
sio.savemat(out, {'t': t, 'd': d, 'SD': tmpl['SD'], 's': s, 'aux': np.zeros((0, 0))}, format='5', do_compression=False)
print(out, 'rows', n, 'duration %.1f s' % t[-1, 0], 's events per column', (s != 0).sum(0).tolist())
