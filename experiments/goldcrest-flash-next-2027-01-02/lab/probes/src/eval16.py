from stepfit import *

c = clock("cstep")
for k in ["f248320_4", "p1_4", "f248320_0"]:
    d = Data("cstep", "steps16", k)
    d.summarize()
    compare(d, c)
