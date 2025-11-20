import pandas as pd
from ffp_model.calc_footprint_FFP_climatology import FFP_climatology

df = pd.read_csv(r"data/input_footprint_kljun_ready_cs130.csv")

res = FFP_climatology(
    zm=df["zm"].tolist(),
    #z0=df["z0"].tolist(),
    sigmav=df["sigma_v"].tolist(),
    umean=df["u_mean"].tolist(),
    ustar=df["u_star"].tolist(),
    h=df["h"].tolist(),
    ol=df["ol"].tolist(),
    wind_dir=df["wind_dir"].tolist(),
    dx=2,
    dy=2,
    domain=[-1000, 1000, -1000, 1000],
    rs=[20., 40., 60., 80.],  # 50% e 80%
    fig=True,
    verbosity=2
)

import numpy as np
np.savetxt("results/footprint_climatology.csv", res["fclim_2d"], delimiter=",")

print("Arquivo gerado: footprint_climatology.csv")
print("Plot exibido na tela.")
