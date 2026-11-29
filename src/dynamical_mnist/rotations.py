"""Fixed maximin designs for ten class orientations, using only NumPy at runtime.

The line packings were independently optimized with 64 SLSQP starts each.
Their minimum angles match the published numerical reference values; a global
optimality proof is not claimed. See docs/rotation_design.json and
scripts/optimize_rotations.py for provenance and reproduction.
"""

import numpy as np

_PLANE_NORMALS = (
    (-0.4547822746879906, 0.8636122006505013, 0.21759377177946837),
    (0.6052827997775203, -0.2888672356659618, -0.7417468924452546),
    (-0.994333143208796, 0.029618198652402054, 0.10209976799730253),
    (0.031480312298933937, -0.29231396305343393, 0.9558041310548712),
    (-0.09635732734163997, -0.656810532939567, -0.7478737789809308),
    (-0.7204465490497661, 0.5283083605603698, -0.4492739099083068),
    (0.6440582524830382, 0.487663859720808, -0.5893835146411031),
    (0.01880642193060556, -0.8962516578339741, 0.44314702337262857),
    (0.5395508685208062, 0.833994001998101, 0.11549400378216695),
    (0.7592220017552838, 0.2482227348264007, 0.6016372877124575),
)

_ROTATION_QUATERNIONS = (
    (-0.22792120045957823, 0.41357996778848993, 0.6311272795587232, -0.6153713461170757),
    (-0.8462896856143174, -0.28691362858854613, -0.2635481135812993, -0.36334106508996783),
    (-0.5808129648766661, -0.5708595961894362, 0.04070937196263167, 0.5788940907489197),
    (0.01188458173485436, -0.2382592711111586, -0.09395113089728241, -0.9665735675310435),
    (-0.41944013166794925, 0.6741685088602035, -0.3731400193081568, -0.4799305403892228),
    (-0.5901439068638235, 0.2440975432797713, -0.6291979376435934, 0.44300848052981096),
    (-0.03755552027807307, -0.12963400018760077, -0.9353847651026543, -0.32686380972181156),
    (0.8364401344806756, -0.335487324454602, -0.3761019136808341, -0.2153218685732049),
    (-0.028224578290916603, -0.944591139656808, -0.2654774554964294, -0.19097819950270267),
    (0.40511542107787213, 0.5769404555167602, -0.6552908020917092, 0.27132115856861627),
)

def _quaternion_matrix(quaternion):
    """Proper rotation for a unit quaternion in scalar-first (w,x,y,z) order."""
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])


def uniform_rotations(dimensions, seed, *, planar=False):
    """Return ten well-separated proper rotations as an integer-keyed mapping.

    Embedded planes optimize acos(abs(n_i dot n_j)); opposite normals describe
    the same plane. Native 3D frames optimize 2*acos(abs(q_i dot q_j)). Native
    SO(2) frames use ten equally spaced angles. A private seeded RNG applies
    one common left rotation and a permutation, preserving all separations.
    This finite maximin design is not a set of independent Haar-random draws.
    """
    rng = np.random.default_rng(seed)
    if dimensions == 2 and not planar:
        angles = rng.uniform(0, 2*np.pi) + np.arange(10)*(2*np.pi/10)
        matrices = np.array([[[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]] for a in angles])
    elif dimensions == 3:
        if planar:
            matrices = []
            for normal in np.asarray(_PLANE_NORMALS):
                normal = normal / np.linalg.norm(normal)
                # Stable deterministic tangent frame; its spin does not change
                # the plane packing. Padding precedes these column rotations.
                axis = np.eye(3)[np.argmin(np.abs(normal))]
                first = np.cross(axis, normal)
                first /= np.linalg.norm(first)
                second = np.cross(normal, first)
                matrices.append(np.column_stack((first, second, normal)))
            matrices = np.asarray(matrices)
        else:
            matrices = np.array([_quaternion_matrix(np.asarray(q)) for q in _ROTATION_QUATERNIONS])
        # This is one common SO(3) transform, not ten independent rotations.
        common = _quaternion_matrix(rng.normal(size=4))
        matrices = common[None] @ matrices
    else:
        raise ValueError("uniform rotations require SO(2), SO(3), or embedded 2D planes")
    matrices = matrices[rng.permutation(10)].astype(np.float32)
    return {digit: tuple(tuple(float(value) for value in row) for row in matrix)
            for digit, matrix in enumerate(matrices)}
