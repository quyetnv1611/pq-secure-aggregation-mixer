# Post-quantum secure aggregation with LWE, ML-KEM and semi-trusted mixers

Code accompanying the paper "Post-Quantum Secure Aggregation for Federated Learning with LWE, ML-KEM, and Semi-Trusted Mixers" (Journal of Military Science and Technology).

| File | Purpose |
|---|---|
| `lp_proto.py` | One aggregation round: ML-KEM masks, packed Lindner–Peikert encryption, ciphertext addition, decryption of the aggregate; checks exactness and reports timings and sizes |
| `mlkem_bench.py` | ML-KEM-768 key generation, encapsulation and decapsulation timings |
| `estimator_check.py` | Security estimates of the two LWE instances with the lattice estimator |
| `est_result.txt` | Output of `estimator_check.py` used in Table 1 |

## Run

```
pip install -r requirements.txt
python lp_proto.py 20 3
python mlkem_bench.py
```

`lp_proto.py` arguments: `log2(D) n d B log2(q) log2(t)` (defaults `20 4 2560 1024 48 28`).

`estimator_check.py` needs SageMath and the [lattice estimator](https://github.com/malb/lattice-estimator):

```
git clone https://github.com/malb/lattice-estimator
cd lattice-estimator
sage -python ../estimator_check.py
```

The sampler uses a rounded Gaussian and NumPy's generator; it is meant for measurements, not for deployment.
