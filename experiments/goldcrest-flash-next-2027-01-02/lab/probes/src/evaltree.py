from treestat import *

d = Data("cstep", "steps16", "f248320_4")
cost = clock("cstep")
stat(d)
print(cost)
for alpha in [0, 0.16, 0.35, 0.55]:
    for beta in [0.8, 1.0, 1.15, 1.35]:
        t = tree(d, alpha, power=1, margin=1, temp=beta)
        for price in [0.036, 0.044, 0.052]:
            a, z = trial(d, cost, t, price)
            print(alpha, beta, price, *a.round(3), z[:, 1].astype(int).tolist(), z[:, 4].astype(int).tolist())
