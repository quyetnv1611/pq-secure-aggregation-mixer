import hashlib
import math
import sys
import time

import numpy as np

Dlog = int(sys.argv[1]) if len(sys.argv) > 1 else 20
NCL = int(sys.argv[2]) if len(sys.argv) > 2 else 4
d = int(sys.argv[3]) if len(sys.argv) > 3 else 2560
B = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
w = int(sys.argv[5]) if len(sys.argv) > 5 else 48
b = int(sys.argv[6]) if len(sys.argv) > 6 else 28

D = 1 << Dlog
J = D // B
q = 1 << w
t = 1 << b
Delta = q // t
MQ = np.uint64(q - 1)
MT = np.int64(t - 1)
LOW24 = np.uint64((1 << 24) - 1)
SIGMA = 3.19
rng = np.random.default_rng(20261211)


def gauss(shape):
    return np.rint(rng.normal(0, SIGMA, size=shape)).astype(np.int64)


def ternary(shape):
    return rng.integers(-1, 2, size=shape, dtype=np.int64)


def split_mul(big, small, big_left):
    lo = (big & LOW24).astype(np.float64)
    hi = (big >> np.uint64(24)).astype(np.float64)
    sm = small.astype(np.float64)
    if big_left:
        plo, phi = lo @ sm, hi @ sm
    else:
        plo, phi = sm @ lo, sm @ hi
    plo = np.rint(plo).astype(np.int64).astype(np.uint64)
    phi = np.rint(phi).astype(np.int64).astype(np.uint64)
    return ((phi << np.uint64(24)) + plo) & MQ


def expand_matrix(seed):
    raw = hashlib.shake_128(b'JMST-A|' + seed).digest(d * d * 8)
    return np.frombuffer(raw, dtype='<u8').reshape(d, d) & MQ


def keygen():
    seed = hashlib.sha3_256(b'JMST-seed').digest()
    A = expand_matrix(seed)
    S = gauss((d, B))
    E = gauss((d, B))
    Y = (split_mul(A.T.copy(), S, True) + E.astype(np.uint64)) & MQ
    return A, S, Y


A, S, Y = keygen()
nb = d // 4
V = np.zeros((d, nb), dtype=np.uint64)
for blk in range(nb):
    for dig in range(4):
        V[4 * blk + dig, blk] = np.uint64(Delta) * np.uint64(1 << (7 * dig))
Yt = np.zeros((B, nb), dtype=np.uint64)
phase = (Yt - split_mul(V, S.T, False)) & MQ
m = (((phase + np.uint64(Delta // 2)) // np.uint64(Delta)) & np.uint64(t - 1)).astype(np.int64)
val = (-m) % t
val = np.where(val >= t // 2, val - t, val)
rec = np.zeros((d, B), dtype=np.int64)
for dig in range(4):
    r = ((val + 64) % 128) - 64
    rec[dig::4, :] = r.T
    val = (val - r) // 128
print('crafted blocks:', nb, 'of J =', -(-(D + 1) // B))
print('secret key recovered exactly:', np.array_equal(rec, S))
