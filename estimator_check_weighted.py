from estimator import LWE, ND

sigma, B = 3.19, 1024

for d, logq in ((2560, 48), (3072, 58)):
    q = 2**logq
    key = LWE.Parameters(n=d, q=q, Xs=ND.DiscreteGaussian(sigma), Xe=ND.DiscreteGaussian(sigma), m=d, tag=f"key d={d} q=2^{logq}")
    ct = LWE.Parameters(n=d, q=q, Xs=ND.Uniform(-1, 1), Xe=ND.DiscreteGaussian(sigma), m=d + B, tag=f"ciphertext d={d} q=2^{logq}")
    for p in (key, ct):
        print("=====", p.tag)
        LWE.estimate(p)
