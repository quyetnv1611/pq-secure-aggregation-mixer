import hashlib
import math
import sys
import time

import numpy as np
import pqcrypto.kem.ml_kem_768 as mlkem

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


def expand_mask(key, ctx):
    raw = hashlib.shake_256(b'JMST-mask|' + key + b'|' + ctx).digest(D * 4)
    return np.frombuffer(raw, dtype='<u4').astype(np.int64) & MT


def encrypt(A, Y, z):
    Z = z.reshape(J, B).T
    R = ternary((d, J))
    V = (split_mul(A, R, True) + gauss((d, J)).astype(np.uint64)) & MQ
    Yt = (split_mul(Y.T.copy(), R, True) + gauss((B, J)).astype(np.uint64)
          + Z.astype(np.uint64) * np.uint64(Delta)) & MQ
    return V, Yt


def decrypt(S, V, Yt):
    phase = (Yt - split_mul(V, S.T, False)) & MQ
    m = ((phase + np.uint64(Delta // 2)) // np.uint64(Delta)) & np.uint64(t - 1)
    noise = (phase.astype(np.int64) - m.astype(np.int64) * Delta + q // 2) % q - q // 2
    return m.T.reshape(-1).astype(np.int64), noise


t0 = time.perf_counter()
A, S, Y = keygen()
t_keygen = time.perf_counter() - t0
ek, dk = mlkem.keygen()

true_sum = np.zeros(D, dtype=np.int64)
UA = np.zeros(D, dtype=np.int64)
Vs = np.zeros((d, J), dtype=np.uint64)
Ys = np.zeros((B, J), dtype=np.uint64)
t_enc, t_mask, t_agg = [], [], 0.0

for i in range(NCL):
    x = rng.integers(-(1 << 16), 1 << 16, size=D, dtype=np.int64)
    true_sum += x
    ctx = b'round1|client%d' % i
    capsule, k_client = mlkem.encaps(ek)

    t1 = time.perf_counter()
    mask = expand_mask(k_client, ctx)
    t_mask.append(time.perf_counter() - t1)
    z = (x - mask) & MT

    t1 = time.perf_counter()
    V, Yt = encrypt(A, Y, z)
    t_enc.append(time.perf_counter() - t1)

    t1 = time.perf_counter()
    Vs = (Vs + V) & MQ
    Ys = (Ys + Yt) & MQ
    t_agg += time.perf_counter() - t1

    k_mixer = mlkem.decaps(dk, capsule)
    UA = (UA + expand_mask(k_mixer, ctx)) & MT

t1 = time.perf_counter()
UB, noise = decrypt(S, Vs, Ys)
t_dec = time.perf_counter() - t1

T = (UA + UB) & MT
T = np.where(T >= t // 2, T - t, T)

print(f'params: D=2^{Dlog} d={d} B={B} J={J} q=2^{w} t=2^{b} Delta=2^{int(math.log2(Delta))} n={NCL}')
print(f'exact aggregate: {np.array_equal(T, true_sum)}')
print(f'noise: max|nu|={int(np.abs(noise).max())} std={noise.std():.1f} Delta/2={Delta // 2}')
print(f'time: keygen={t_keygen:.2f}s enc/client={np.mean(t_enc):.2f}s mask/client={np.mean(t_mask) * 1e3:.0f}ms '
      f'add/client={t_agg / NCL * 1e3:.0f}ms decrypt={t_dec:.2f}s')
print(f'size: upload/client={w * (d + B) * J / 8 / 2**20:.1f} MiB raw={b * D / 8 / 2**20:.1f} MiB '
      f'public key={w * d * B / 8 / 2**20:.1f} MiB')
