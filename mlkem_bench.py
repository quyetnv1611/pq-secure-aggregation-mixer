import time

import pqcrypto.kem.ml_kem_768 as mlkem

N = 3000

t0 = time.perf_counter()
for _ in range(N):
    ek, dk = mlkem.keygen()
t_keygen = (time.perf_counter() - t0) / N

t0 = time.perf_counter()
for _ in range(N):
    capsule, k1 = mlkem.encaps(ek)
t_encaps = (time.perf_counter() - t0) / N

t0 = time.perf_counter()
for _ in range(N):
    k2 = mlkem.decaps(dk, capsule)
t_decaps = (time.perf_counter() - t0) / N

print(f'ML-KEM-768 keygen={t_keygen * 1e6:.0f}us encaps={t_encaps * 1e6:.0f}us decaps={t_decaps * 1e6:.0f}us '
      f'match={k1 == k2} ek={len(ek)}B capsule={len(capsule)}B secret={len(k1)}B')
