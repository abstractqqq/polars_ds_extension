"""PCA/SVD receive host-filtered columns and use position-based matrix copies."""

import numpy as np
import polars as pl
import polars_ds as pds
import pytest


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_pca_host_complete_rows_and_duplicate_names(engine, dtype, center, grouped):
    x = pl.Series("x", list(range(-12, 12)), dtype=dtype)
    z = pl.Series("z", [(i * 7) % 11 for i in range(24)], dtype=dtype)
    x = x.set(pl.Series(np.arange(24) % 11 == 1), None)
    z = z.set(pl.Series(np.arange(24) % 13 == 5), None)
    df = pl.DataFrame([x, z, pl.Series("g", np.arange(24) // 12)])
    df = pl.concat([df.head(5), df.slice(5)], rechunk=False).slice(1)
    # Both expressions have root/output name x. Matrix conversion must depend
    # on their positions, and filtering must precede either column's mean.
    features = [pl.col("x"), pl.col("x") * 2 + pl.col("z")]
    sv = pds.singular_values(*features, center=center).alias("sv")
    pca = pds.pca(*features, center=center).alias("pca")
    if grouped:
        singular = df.lazy().group_by("g").agg(sv).collect(engine=engine).sort("g")
        vectors = (
            df.lazy()
            .group_by("g")
            .agg(pca)
            .collect(engine=engine)
            .sort("g")
            .explode("pca")
            .unnest("pca")
        )
    else:
        singular = df.lazy().select(sv).collect(engine=engine)
        vectors = df.lazy().select(pca).collect(engine=engine).unnest("pca")
    for g in range(2 if grouped else 1):
        part = df.filter(pl.col("g") == g) if grouped else df
        valid = np.array(
            [a is not None and b is not None for a, b in part.select("x", "z").iter_rows()]
        )
        np_type = np.float32 if dtype == pl.Float32 else np.float64
        a, b = part["x"].to_numpy()[valid], part["z"].to_numpy()[valid]
        matrix = np.column_stack([a, 2 * a + b]).astype(np_type)
        if center:
            matrix = matrix - matrix.mean(axis=0)
        matrix = matrix.astype(float)
        expected = np.linalg.svd(matrix, compute_uv=False)
        np.testing.assert_allclose(singular["sv"][g], expected, rtol=2e-6, atol=1e-6)
        out = vectors.filter(pl.col("g") == g) if grouped else vectors
        values = out["singular_value"].to_numpy()
        weights = np.asarray(out["weight_vector"].to_list())
        np.testing.assert_allclose(values, expected, rtol=2e-6, atol=1e-6)
        np.testing.assert_allclose(
            weights.T @ np.diag(values**2) @ weights, matrix.T @ matrix, rtol=1e-6, atol=1e-6
        )


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
def test_principal_components_keeps_null_rejection(engine):
    frame = pl.DataFrame({"x": [1.0, None, 3.0], "y": [1.0, 2.0, 3.0]})
    with pytest.raises(pl.exceptions.ComputeError, match="null values found"):
        frame.lazy().select(pds.principal_components("x", "y")).collect(engine=engine)
