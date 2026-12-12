from estimator import LWE, ND

d, B, logq, sigma = 2560, 1024, 48, 3.19
q = 2**logq

key = LWE.Parameters(n=d, q=q, Xs=ND.DiscreteGaussian(sigma), Xe=ND.DiscreteGaussian(sigma), m=d, tag="key")
ct = LWE.Parameters(n=d, q=q, Xs=ND.Uniform(-1, 1), Xe=ND.DiscreteGaussian(sigma), m=d + B, tag="ciphertext")

for p in (key, ct):
    print("===== ROUGH", p.tag)
    LWE.estimate.rough(p)

for p in (key, ct):
    print("===== FULL", p.tag)
    LWE.estimate(p)
