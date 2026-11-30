"""Tests for the staged get_nwb_processed: select_sessions, load_nwb_data,
process_nwb_data. NWB loading is patched out, so these run on synthetic sessions."""

import unittest
from unittest import mock

try:
    import numpy as np
    import pandas as pd

    from rachel_analysis_utils import data_curation_helpers as dch
    from rachel_analysis_utils import nwb_utils as r_utils
except ImportError as e:  # CI installs this package without its runtime deps
    raise unittest.SkipTest(f"runtime dependencies not installed: {e}")


PARAMS = dict(
    channels={"G_0": "DA"},
    preprocessing="dff-bright_mc-iso-IRLS",
    fitted_model="QLearning_L1F1_CK1_softmax",
)


def _trials(ses_idx, biased, n=200, seed=0):
    """Trials for one session; biased => right side slower and more variable."""
    rng = np.random.default_rng(seed)
    resp = np.repeat([0.0, 1.0], n // 2)
    left = rng.normal(0.25, 0.02, n // 2)
    right = rng.normal(0.65, 0.25, n // 2) if biased else rng.normal(0.25, 0.02, n // 2)
    return pd.DataFrame({"ses_idx": ses_idx,
                         "choice_time_in_trial": np.concatenate([left, right]),
                         "animal_response": resp})


class FakeNWB:
    """Stands in for an open NWB: just remembers which session it is."""

    def __init__(self, session_id):
        self.session_id = session_id


# session_id -> (finished_trials, ignore_rate, lick-biased?, trials raise?)
SESSIONS = {
    "behavior_1_2025-01-01_10-00-00": (300, 0.10, False, False),  # A: kept
    "behavior_1_2025-01-01_11-00-00": (100, 0.10, True, False),   # A2: same day, fewer trials
    "behavior_1_2025-01-02_10-00-00": (300, 0.60, True, False),   # B: high ignore AND biased
    "behavior_1_2025-01-03_10-00-00": (300, 0.10, True, False),   # C: biased only
    "behavior_1_2025-01-04_10-00-00": (300, 0.10, False, True),   # D: trials fail
}
A, A2, B, C, D = SESSIONS


def _path(session_id):
    return f"s3://bucket/{session_id}/nwb/{session_id}.nwb"


def _ses_idx(session_id):
    return dch._to_ses_idx(session_id)


def _fake_load(path):
    return FakeNWB(path.split("/")[-1].removesuffix(".nwb"))


def _fake_session(nwb):
    finished, ignore, _, _ = SESSIONS[nwb.session_id]
    return pd.DataFrame({
        "subject_id": ["1"],
        "ses_idx": [_ses_idx(nwb.session_id)],
        "nwb_suffix": [dch._to_nwb_suffix(nwb.session_id)],
        "session_date": [pd.Timestamp(nwb.session_id.split("_")[2])],
        "finished_trials": [finished],
        "ignore_rate": [ignore],
    })


def _fake_trials(nwb, **_):
    _, _, biased, fails = SESSIONS[nwb.session_id]
    if fails:
        raise ValueError("bad trials table")
    seed = list(SESSIONS).index(nwb.session_id)
    return _trials(_ses_idx(nwb.session_id), biased, seed=seed)


def _curation():
    rows = [{"subject": "1", "session_id": s, "fiber": "G_0", "target": "DA",
             "keep": True, "dropped_by": np.nan, "drop_reason": np.nan} for s in SESSIONS]
    return dch.prepare_curation(pd.DataFrame(rows))


class SelectSessionsTest(unittest.TestCase):
    """Stage 1: session-level curation before any FIP is read."""

    def setUp(self):
        aind = r_utils.nwb_utils
        self.load = mock.patch.object(aind, "load_nwb_from_filename",
                                      side_effect=_fake_load)
        self.mock_load = self.load.start()
        for name, fn in [("create_df_session", _fake_session),
                         ("create_df_trials", _fake_trials)]:
            patcher = mock.patch.object(aind, name, side_effect=fn)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.load.stop)
        # deliberately not in date order
        self.paths = [_path(s) for s in [D, C, A2, B, A]]
        with mock.patch("builtins.print"), mock.patch("warnings.warn"):
            self.df_sess, self.curation, self.nwb_dict = r_utils.select_sessions(
                self.paths, curation=_curation(), **PARAMS)

    def test_kept_sessions_sorted_by_date(self):
        """Dedupe and ignore rate drop A2 and B; lick bias drops nothing."""
        self.assertEqual(self.df_sess["ses_idx"].tolist(),
                         [_ses_idx(A), _ses_idx(C), _ses_idx(D)])

    def test_nwb_dict_matches_df_sess(self):
        """nwb_dict holds exactly df_sess's sessions, in df_sess order."""
        self.assertEqual(list(self.nwb_dict), self.df_sess["s3_location"].tolist())

    def test_each_file_opened_once(self):
        """One open per file, the dropped ones included."""
        opened = [c.args[0] for c in self.mock_load.call_args_list]
        self.assertEqual(sorted(opened), sorted(self.paths))

    def test_same_day_recordings_not_pooled(self):
        """A's lick-bias metrics come from A's trials alone, not A + A2."""
        expected = dch.get_lick_bias_metrics(_fake_trials(FakeNWB(A)))
        row = self.df_sess.set_index("ses_idx").loc[_ses_idx(A)]
        self.assertAlmostEqual(row["lat_bias_abs"], expected[0])
        self.assertAlmostEqual(row["var_lat_bias_abs"], expected[1])

    def test_failed_trials_kept_with_nan(self):
        """D's trials raise: it is kept, with NaN lick-bias metrics."""
        row = self.df_sess.set_index("ses_idx").loc[_ses_idx(D)]
        self.assertTrue(np.isnan(row["lat_bias_abs"]))
        self.assertFalse(row["lick_bias"])

    def test_lick_bias_never_drops(self):
        """C is lick-biased but kept; only B's high ignore rate drops a session."""
        cur = self.curation.set_index("ses_idx")
        self.assertEqual(cur.loc[_ses_idx(B), "dropped_by"], "high_ignore_rate")
        self.assertTrue(cur.loc[_ses_idx(C), "keep"])
        self.assertTrue(pd.isna(cur.loc[_ses_idx(C), "dropped_by"]))
        self.assertNotIn("lick_bias", set(cur["dropped_by"].dropna()))

    def test_lick_bias_flag(self):
        """Only the biased, kept session C is flagged; D (no trials) is not."""
        flag = self.df_sess.set_index("ses_idx")["lick_bias"]
        self.assertEqual(flag.to_dict(), {_ses_idx(A): False, _ses_idx(C): True,
                                          _ses_idx(D): False})

    def test_metrics_added_to_curation(self):
        """Curation rows carry the same metrics as df_sess, by session."""
        cur = self.curation.set_index("ses_idx")
        sess = self.df_sess.set_index("ses_idx")
        for col in ["lat_bias_abs", "var_lat_bias_abs"]:
            for ses in sess.index:
                self.assertEqual(cur.loc[ses, col], sess.loc[ses, col]) \
                    if not pd.isna(sess.loc[ses, col]) else \
                    self.assertTrue(pd.isna(cur.loc[ses, col]))
        self.assertTrue(cur.loc[_ses_idx(C), "lick_bias"])

    def test_unchosen_recording_removed_from_curation(self):
        """The duplicate A2 recording's curation rows are gone."""
        self.assertNotIn(A2, set(self.curation["session_id"]))


class SelectSessionsNoCurationTest(unittest.TestCase):
    """Without curation, stage 1 never builds trials."""

    def test_no_trials_built(self):
        """create_df_trials is not called when curation is None."""
        aind = r_utils.nwb_utils
        with mock.patch.object(aind, "load_nwb_from_filename", side_effect=_fake_load), \
                mock.patch.object(aind, "create_df_session", side_effect=_fake_session), \
                mock.patch.object(aind, "create_df_trials") as trials, \
                mock.patch("warnings.warn"):
            df_sess, curation, nwb_dict = r_utils.select_sessions(
                [_path(A), _path(C)], curation=None, **PARAMS)
        trials.assert_not_called()
        self.assertIsNone(curation)
        self.assertEqual(len(df_sess), 2)


class EmptyGuardsTest(unittest.TestCase):
    """Stages exit early instead of fitting or loading nothing."""

    def test_load_nwb_data_empty(self):
        """No sessions: three empty frames, get_all_df_for_nwb not called."""
        with mock.patch.object(r_utils.co_utils, "get_all_df_for_nwb") as load:
            out = r_utils.load_nwb_data({}, **PARAMS)
        load.assert_not_called()
        self.assertTrue(all(df.empty for df in out))

    def test_process_stops_when_curation_drops_every_fiber(self):
        """apply_curation_df_fip empties df_fip: no model fit is attempted."""
        ses = _ses_idx(A)
        df_sess = pd.DataFrame({"ses_idx": [ses]})
        df_trials = pd.DataFrame({"ses_idx": [ses, ses]})
        df_events = pd.DataFrame({"ses_idx": [ses]})
        df_fip = pd.DataFrame({"ses_idx": ses, "patch_cord": "G_0",
                               "event": "G_0_dff-bright_mc-iso-IRLS",
                               "data": [1.0, 2.0]})
        curation = _curation()
        curation["keep"] = False
        with mock.patch.object(r_utils.co_utils, "get_foraging_model_info",
                               side_effect=AssertionError("model fit ran")), \
                mock.patch("builtins.print"):
            out = r_utils.process_nwb_data(df_sess, df_trials, df_events, df_fip,
                                           curation=curation, **PARAMS)
        self.assertTrue(out[0].empty)
        self.assertEqual(len(out), 5)

    def test_get_nwb_processed_when_every_session_dropped(self):
        """Stage 1 drops everything: empty 5-tuple, nothing loaded."""
        empty = pd.DataFrame({"ses_idx": pd.Series(dtype=object)})
        with mock.patch.object(r_utils, "select_sessions",
                               return_value=(empty, "cur", {})), \
                mock.patch.object(r_utils, "load_nwb_data") as load, \
                mock.patch("builtins.print"):
            out = r_utils.get_nwb_processed(["x"], curation="cur", **PARAMS)
        load.assert_not_called()
        self.assertEqual(out[4], "cur")
        self.assertTrue(all(df.empty for df in out[:4]))


if __name__ == "__main__":
    unittest.main()
