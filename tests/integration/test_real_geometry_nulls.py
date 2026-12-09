"""End-to-end check of real-geometry null map generation via NiSpace.permute(what="maps")
with the auto-selected null method: the synthetic suite uses maps_method="random" or
synthetic distance matrices, so this is where the default null path on a real parcellation
(Yan100: cortical surface default) runs end-to-end.
"""

import numpy as np

from nispace import NiSpace
from nispace.core.constants import _NULL_DEFAULT_CX_SURF
from nispace.datasets import fetch_reference


def test_permute_maps_real_geometry_default_null():
    x_df = fetch_reference("rsn", parcellation="Yan100", print_references=False, verbose=False)
    y = x_df.iloc[[0]].copy()
    y.index = ["y0"]
    x_rest = x_df.iloc[1:6]

    nsp = NiSpace(x=x_rest, y=y, parcellation="Yan100", verbose=False,
                  n_proc=1)
    nsp.fit()
    nsp.colocalize(method="pearson", verbose=False)
    nsp.permute(what="maps", n_perm=100, seed=1, verbose=False)
    p = nsp.get_p_values(verbose=False)

    assert ((p.to_numpy() > 0) & (p.to_numpy() <= 1)).all()
    nulls = nsp._nulls["maps_null"]
    # the parcellation's registered default (cortical surface method), not a fallback
    assert nsp._parc.get_null_space()[1] == _NULL_DEFAULT_CX_SURF
    assert nulls.null_method == _NULL_DEFAULT_CX_SURF
    assert nulls.data.shape == (5, 100, 100)  # X maps x permutations x parcels
    # spatial nulls are not value permutations of the original map
    x0 = np.sort(x_rest.iloc[0].to_numpy())
    assert not any(np.allclose(np.sort(n), x0) for n in nulls.data[0])
