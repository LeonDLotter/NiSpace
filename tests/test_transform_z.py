"""NiSpace.transform_z(): transform_y() formulas applied to subject-level Z maps."""

import numpy as np
import pandas as pd
import pytest

from nispace import NiSpace

N_PARC = 30
GROUPS = np.array(["a"] * 5 + ["b"] * 5)


@pytest.fixture
def nsp(rng):
    cols = [f"p{i}" for i in range(N_PARC)]
    Y = pd.DataFrame(rng.normal(size=(10, N_PARC)), columns=cols)
    Z = pd.DataFrame(rng.normal(size=(10, N_PARC)), columns=cols)
    X = pd.DataFrame(rng.normal(size=(2, N_PARC)), columns=cols, index=["x0", "x1"])
    return NiSpace(x=X, y=Y, z=Z, parcellation=None, standardize=False,
                   verbose=False).fit()


def _meandiff(df, groups):
    return (df[groups == "a"].mean() - df[groups == "b"].mean()).to_numpy()


def test_transform_z_reuses_groups_of_transform_y(nsp):
    Z = nsp._Z.copy()
    nsp.transform_y("mean(a)-mean(b)", groups=GROUPS)
    assert nsp.transform_z("mean(a)-mean(b)") is nsp
    assert nsp._Z.shape == (1, N_PARC)
    np.testing.assert_allclose(nsp._Z.to_numpy().ravel(), _meandiff(Z, GROUPS), rtol=1e-5)


def test_transform_z_explicit_groups_and_replace_false(nsp):
    Z = nsp._Z.copy()
    groups = GROUPS[::-1]  # a != the groups a later transform_y would set
    out = nsp.transform_z("mean(a)-mean(b)", groups=groups, replace=False)
    assert isinstance(out, pd.DataFrame)
    np.testing.assert_allclose(out.to_numpy().ravel(), _meandiff(Z, groups), rtol=1e-5)
    pd.testing.assert_frame_equal(nsp._Z, Z)  # not replaced


def test_transform_z_identity_default_and_missing_groups(nsp):
    Z = nsp._Z.copy()
    out = nsp.transform_z(replace=False)
    np.testing.assert_allclose(out.to_numpy(), Z.to_numpy(), rtol=1e-6)
    with pytest.raises(ValueError, match="no 'groups' were given .and no transform_y"):
        nsp.transform_z("mean(a)-mean(b)")
    with pytest.raises(ValueError, match="compares groups a and b, but no 'groups'"):
        nsp.transform_y("hedges(a,b)")


def test_colocalize_after_transform_z_is_partial_correlation(nsp):
    X, Y, Z = nsp._X.copy(), nsp._Y.copy(), nsp._Z.copy()
    nsp.transform_y("mean(a)-mean(b)", groups=GROUPS)
    nsp.transform_z("mean(a)-mean(b)")
    nsp.colocalize("pearson")
    got = nsp.get_colocalizations().to_numpy().ravel()

    # reference: correlate the residuals of X and of the Y group difference after
    # regressing the Z group difference (with intercept)
    y = _meandiff(Y, GROUPS)
    z = _meandiff(Z, GROUPS)
    D = np.column_stack([np.ones(N_PARC), z])

    def resid(v):
        return v - D @ np.linalg.lstsq(D, v, rcond=None)[0]

    ref = [np.arctanh(np.corrcoef(resid(X.iloc[i].to_numpy()), resid(y))[0, 1])
           for i in range(2)]
    np.testing.assert_allclose(got, ref, rtol=1e-4)
