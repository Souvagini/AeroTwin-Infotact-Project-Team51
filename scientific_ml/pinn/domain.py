
import deepxde as dde

from .config import SPACE_MIN, SPACE_MAX, TIME_MIN, TIME_MAX


def create_geometry_time():
    """
    Create a 3D spatial domain combined with a time domain.
    Coordinate order: x, y, z, t.
    All coordinates are normalized.
    """
    spatial_domain = dde.geometry.Cuboid(
        xmin=list(SPACE_MIN),
        xmax=list(SPACE_MAX),
    )

    time_domain = dde.geometry.TimeDomain(
        t0=TIME_MIN,
        t1=TIME_MAX,
    )

    return dde.geometry.GeometryXTime(
        spatial_domain,
        time_domain,
    )
