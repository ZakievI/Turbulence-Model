import deepxde as dde 

def init_geom(H, L, t)->list:
    """
        Initializing geometry\\
        Input:\\
        H - height\\
        L - width\\
        t - end time\\
        Output:\\
        [geom, geom for time]

    """
    geom = dde.geometry.Rectangle([0, -H/2], [L, H/2])
    timedomain = dde.geometry.TimeDomain(0, t)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)
    return geom , geomtime