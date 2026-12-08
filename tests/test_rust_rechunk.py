import polars as pl
import polars_ds as pds


def test_lin_reg_multichunk_weights():
    parts = [
        pl.DataFrame({"x": [1.0, 2.0], "y": [2.0, 4.0], "w": [1.0, 1.0]}),
        pl.DataFrame({"x": [3.0, 4.0], "y": [6.0, 8.0], "w": [1.0, 1.0]}),
    ]
    df = pl.concat(parts, rechunk=False)
    assert df["w"].n_chunks() == 2

    # lin_reg
    coeffs = df.select(pds.lin_reg("x", target="y", weights="w"))[0, 0]
    assert len(coeffs) > 0

    # lin_reg_pred
    pred = df.select(pds.lin_reg("x", target="y", weights="w", return_pred=True))
    assert len(pred) == 4

    # lin_reg_report
    rep = df.select(pds.lin_reg_report("x", target="y", weights="w"))
    assert len(rep) > 0
