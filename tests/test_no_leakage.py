import duckdb
import numpy as np
import pandas as pd
from phonebooth.io import clean_snaps
from phonebooth.validation import transform


def test_reg_only():
    db = duckdb.connect()
    db.execute("""create table games as select * from (values
    (1,2023,'PRE'),(2,2023,'REG'),(3,2023,'POST')) g(game_id,season,season_type);
    create table player_play as select *, case when play_id=7 then NULL else 'C' end as pass_result from games cross join (values
    (1,1,NULL,'0','1',false),(2,1,'Y','1','1',false),(3,1,'N','bad','1',false),
    (4,1,'N','1','2',true),(5,1,'N','1','bad',NULL),(6,1,'N','1','0',NULL),(7,1,'N','1','1',false))
    p(play_id,nfl_id,play_nullified_by_penalty,player_get_off,time_to_pressure,unblocked_pressure)""")
    clean_snaps(db)
    assert db.sql(
        "select game_id,play_id,blocked from snaps order by play_id"
    ).fetchall() == [(2, 1, 1), (2, 4, 0), (2, 5, 0), (2, 6, 1)]


def test_train_only():
    train = pd.DataFrame({"a": [1.0, 3.0, np.nan], "b": [np.nan] * 3})
    test = pd.DataFrame({"a": [np.nan, 1000.0], "b": [5.0, np.nan]})
    x, t = transform(train, test)
    np.testing.assert_allclose(x[:, 0], [-np.sqrt(1.5), np.sqrt(1.5), 0])
    np.testing.assert_allclose(t, [[0, 5], [998 * np.sqrt(1.5), 0]])
    np.testing.assert_equal(x, transform(train, test * 1000)[0])


def test_count_glm_matches_independent_fit():
    from phonebooth.validation import logits
    from scipy.optimize import minimize

    x = np.column_stack((np.ones(9), np.arange(9) - 4))
    k = np.array([1, 0, 2, 9, 3, 1, 7, 4, 10])
    n = np.arange(20, 29)

    def loss(b):
        eta = x @ b
        return (n * np.logaddexp(0, eta) - k * eta).sum() + 0.5 * b[1] ** 2

    fit = minimize(loss, [0.0, 0.0], method="BFGS")
    pred, _ = logits(x[None], x[None], k, n, 1.0)
    np.testing.assert_allclose(pred[0], x @ fit.x, atol=1e-6)
