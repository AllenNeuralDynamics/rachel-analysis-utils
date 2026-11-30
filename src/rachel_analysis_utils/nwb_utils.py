

import warnings
import glob
import logging
import pandas as pd
import numpy as np
from pathlib import Path
import json
import pyarrow.parquet as pq

from aind_dynamic_foraging_data_utils import nwb_utils, enrich_dfs
from aind_dynamic_foraging_data_utils import code_ocean_utils as co_utils

from rachel_analysis_utils import data_curation_helpers



import copy
import re

logger = logging.getLogger(__name__)

def pick_side(side_pos, seg_bounds, per_seg_min):
    if len(side_pos) == 0 or per_seg_min == 0:
        return np.array([]), []
    side_by_seg = []
    for lo, hi in seg_bounds:
        side_in = side_pos[(side_pos >= lo) & (side_pos < hi)]
        side_in_subset = np.random.choice(side_in, size = per_seg_min, replace = False)
        side_by_seg.append(np.sort(side_in_subset))
    all_selected = np.sort(np.concatenate([arr for arr in side_by_seg if arr.size]))
    return all_selected, side_by_seg
    
def subsample_lr_thirds(nwb, per_seg_min = 50):
    nwb_subset = copy.deepcopy(nwb)
    df_trials = nwb.df_trials
    n = len(df_trials)
    
    # thirds boundaries (integer division)
    t1 = n // 3
    t2 = 2 * n // 3

    positions = df_trials['trial'].values

    left_mask = df_trials['animal_response'].to_numpy() == 0
    right_mask = df_trials['animal_response'].to_numpy() == 1

    left_pos = positions[left_mask]
    right_pos = positions[right_mask]

    # compute per-third minimums
    seg_bounds = [(0, t1), (t1, t2), (t2, n)]
    for lo, hi in seg_bounds:
        left_in = left_pos[(left_pos >= lo) & (left_pos < hi)]
        right_in = right_pos[(right_pos >= lo) & (right_pos < hi)]
        per_seg_min = int(min(int(min(left_in.size, right_in.size)), per_seg_min))

    left_idx, left_by_seg = pick_side(left_pos, seg_bounds, per_seg_min)
    right_idx, right_by_seg = pick_side(right_pos, seg_bounds, per_seg_min)

    # ensure equal totals (they should be by construction)
    keep = min(left_idx.size, right_idx.size)
    left_idx = left_idx[:keep]
    right_idx = right_idx[:keep]

    sel_idx = np.sort(np.concatenate([left_idx, right_idx]))
    df_sub = df_trials[df_trials['trial'].isin(sel_idx)].copy()

    nwb_subset.df_trials = df_sub
    return nwb_subset

def split_nwb_by_choice(nwb):
    nwb_split = copy.deepcopy(nwb)
    nwb_split.df_trials_left = nwb.df_trials.query('animal_response == 0.0')
    nwb_split.df_trials_right = nwb.df_trials.query('animal_response == 1.0')
    nwb_split.df_trials_ignore = nwb.df_trials.query('animal_response == 2.0')
    return nwb_split

def split_nwb_by_time(nwb):
    num_trials = np.max(nwb.df_trials['trial'])
    mid_point = int(num_trials/2)
    nwb_split_early, nwb_split_late = copy.deepcopy(nwb), copy.deepcopy(nwb)
    nwb_split_early.df_trials = nwb.df_trials.query(f'trial < {mid_point}')
    nwb_split_late.df_trials = nwb.df_trials.query(f'trial >= {mid_point}')

    return (nwb_split_early, nwb_split_late)

# Memory-compact dtypes applied when df_fip is loaded (~86% smaller than object/float64).
# ses_idx is left as plain strings on purpose (it is used for equality/split downstream).
FIP_CATEGORY_COLS = ["event", "patch_cord", "preprocessing", "ses_idx"]
FIP_FLOAT32_COLS = ["data", "data_z", "data_norm", "data_z_norm"]


def _read_df_fip_compact(path):
    """Read a df_fip parquet with string columns as category and signals as float32.

    Strings are read straight into dictionary form (no transient object-dtype copy).
    timestamps / raw_timestamps stay float64 on purpose. Columns missing from the file
    are skipped.
    """

    cols = set(pq.ParquetFile(path).schema_arrow.names)
    cat_cols = [c for c in FIP_CATEGORY_COLS if c in cols]
    df = pq.read_table(path, read_dictionary=cat_cols).to_pandas()
    f32 = [c for c in FIP_FLOAT32_COLS if c in df.columns]
    df[f32] = df[f32].astype("float32")
    return df


class dummy_nwb:
    def __init__(self, df_trials, df_events, df_fip, ses_idx = None, df_licks = None, grouped = False) -> None:
        if grouped is True:
            self.df_events = df_events
            self.df_fip = df_fip
            self.df_trials = df_trials
            self.session_id = ', '.join(df_trials.ses_idx.unique())
            return
        if ses_idx is None and grouped is False:

            if len(df_trials.ses_idx.unique()) > 1 or \
                len(df_events.ses_idx.unique()) > 1 or \
                len(df_fip.ses_idx.unique()) > 1:

                warnings.warn('multiple sessions found, only one will be attached to this nwb')
            ses_idx = df_trials.ses_idx.unique()[0]
             
                
        assert df_fip[df_fip['ses_idx'] == ses_idx].shape[0] != 0 ,(
            "No session exists in the df_fip"
        )
        self.session_id = ses_idx
        self.df_events = df_events[df_events['ses_idx'] == ses_idx]
        self.df_fip = df_fip[df_fip['ses_idx'] == ses_idx].copy().reset_index(drop=True)
        self.df_trials = df_trials[df_trials['ses_idx'] == ses_idx]
        if df_licks:
            self.df_licks = df_licks[df_licks['ses_idx'] == ses_idx]

        nwb_file_name = glob.glob(f"/root/capsule/data/**{ses_idx}**/nwb/**.nwb")
        if len(nwb_file_name):
            self.nwb_file_loc = nwb_file_name[0]
        else:
            self.nwb_file_loc = None
        

    def __str__(self):
        return f"session {self.session_id}"

    def __repr__(self):
        return f"{self.session_id}"

    def save(self, plot_loc, df_sess = None):
        """
        Save dataframe attributes into:
            plot_loc / session_id / <attr>.parquet
        """

        session_folder = Path(plot_loc) / str(self.session_id)
        session_folder.mkdir(parents=True, exist_ok=True)

        for attr, val in self.__dict__.items():
            if isinstance(val, pd.DataFrame):
                # print(f"now saving {attr}")

                if attr == "df_events" and "data" in val.columns:
                    val["data"] = val["data"].astype(str)
                
                # df = self.convert_df_to_saveable_format(val)
                if attr == "df_trials" and "side_bias_confidence_interval" in val.columns:
                        val["side_bias_confidence_interval_low"] = val["side_bias_confidence_interval"].apply(lambda x: x[0])
                        val["side_bias_confidence_interval_high"] = val["side_bias_confidence_interval"].apply(lambda x: x[1])
                        val = val.drop(columns=["side_bias_confidence_interval"])
                val.to_parquet(session_folder / f"{attr}.parquet", index=False, engine="fastparquet")

        return session_folder

    @classmethod
    def load(cls, session_folder, load_fip = False):
        """
        Load object from a saved session folder.
        """

        session_folder = Path(session_folder)

        obj = cls.__new__(cls)
        obj.session_id = session_folder.name
        obj.nwb_file_loc = None

        for file in session_folder.glob("*.parquet"):
            if "df_fip" in file.name:
                if load_fip == False:
                    continue
                setattr(obj, file.stem, _read_df_fip_compact(file))
                continue
            setattr(obj, file.stem, pd.read_parquet(file, engine="fastparquet"))

        return obj

def save_nwb_list(flat_dummy_nwbs, plot_loc, df_curation, df_sess=None, df_qc=None):
    """
    Save a list or list-of-lists of dummy_nwb objects, plus the run's tables.

    Folder structure:
        plot_loc/
            df_sess_<subjects>.csv      (optional)
            df_curation_<subjects>.csv  (optional)
            df_qc_<subjects>.csv        (optional)
            <subject_id>/
                <session_id>/
                    <attr>.parquet

    flat_dummy_nwbs may be empty (e.g. curation dropped every session): the tables are
    still saved, named by the subjects in df_sess or, failing that, df_curation.
    """
    Path(plot_loc).mkdir(parents=True, exist_ok=True)
    subject_ids = set()

    for nwb in flat_dummy_nwbs:

        subject_id = str(nwb.session_id).split("_")[0]
        subject_ids.add(subject_id)

        subject_folder = Path(plot_loc) / subject_id
        subject_folder.mkdir(parents=True, exist_ok=True)

        # call the class save method
        print(f'now saving {nwb.session_id}')
        nwb.save(subject_folder)

    if not subject_ids:
        # nothing loaded (curation dropped everything): name by the tables instead
        if df_sess is not None and len(df_sess):
            subject_ids = set(df_sess["subject_id"].astype(str))
        elif df_curation is not None and len(df_curation):
            subject_ids = set(df_curation["subject"].astype(str))
    subject_ids_sorted = sorted(subject_ids)
    suffix = "_".join(subject_ids_sorted)

    # save optional df_sess once per subject
    if df_sess is not None:
        print(f"now saving df_sess")
        df_sess.to_csv(
            Path(plot_loc) / f"df_sess_{suffix}.csv"
        )
    if df_curation is not None:
        print(f"now saving df_curation")
        df_curation.to_csv(
            Path(plot_loc) / f"df_curation_{suffix}.csv",
            index=False,
        )
    if df_qc is not None:
        print(f"now saving df_qc")
        df_qc.to_csv(
            Path(plot_loc) / f"df_qc_{suffix}.csv",
            index=False,
        )



def load_nwb_list(plot_loc, load_fip = False):
    """
    Load dummy_nwb objects from:

        plot_loc/
            df_sess.csv (optional)
            <subject_id>/
                <session_id>/
                    df_events.parquet
                    df_fip.parquet
                    df_trials.parquet
    """

    plot_loc = Path(plot_loc)

    nwbs = []
    df_sess = None

    # load df_sess if present
    sess_files = sorted(plot_loc.glob("df_sess*.csv"))
    if len(sess_files):
        print(f"loading {len(sess_files)} df_sess file(s)")
        dfs = [pd.read_csv(f) for f in sess_files]
        # concatenate into a single dataframe
        df_sess = pd.concat(dfs, ignore_index=True)
    else:
        print("no df_sess found at plot location, skipping")
        df_sess = None

    # load df_slope if present
    slope_files = glob.glob(f"{plot_loc}/**/rpe_slope.csv")
    bg_files = glob.glob(f"{plot_loc}/**/bg_coef**.csv")
    if bg_files:
        print("loading df_bg")
        dfs = []
        for file in bg_files:
            df = pd.read_csv(file)
            channel = Path(file).stem.removeprefix("bg_coef_")
            df["channel"] = channel
            dfs.append(df)
        df_bg = pd.concat(dfs, ignore_index=True)
        df_bg[["subject_id", "session_id"]] = df_bg["session_id"].str.split("_", n=1, expand=True)

    else:
        print("no bg_coef files found at plot location, skipping")
        df_bg = None

    if slope_files:
        print("loading df_slope")
        df_slope = pd.concat([pd.read_csv(file) for file in slope_files], ignore_index=True)
        df_slope = df_slope.rename(columns = {'date':'session_id', 'channel':'channel_pp'})
    else:
        print("no rpe_slope.csv found at plot location, skipping")
        df_slope = None

    # load sessions
    for subject_folder in sorted(plot_loc.iterdir()):

        if not subject_folder.is_dir():
            continue

        for session_folder in sorted(subject_folder.iterdir()):

            if not session_folder.is_dir():
                continue

            print(f"loading {session_folder.name}")

            nwb = dummy_nwb.load(session_folder, load_fip = load_fip)
            nwbs.append(nwb)

    return nwbs, df_sess, df_slope, df_bg



def get_dummy_nwbs(df_trials, df_events, df_fip):
    ses_idx_list = df_trials.ses_idx.unique()
    dummy_nwbs_list = []
    ses_dates_order = np.argsort(pd.to_datetime([ses_idx.split('_')[1] for ses_idx in ses_idx_list]))

    for ses_idx in ses_idx_list[ses_dates_order]:
        # Check if ses_idx exists in all 3 dataframes
        if (
            ses_idx in df_events['ses_idx'].values and
            ses_idx in df_fip['ses_idx'].values and
            ses_idx in df_trials['ses_idx'].values
        ):
            df_trials_i = df_trials[df_trials['ses_idx'] == ses_idx]
            df_events_i = df_events[df_events['ses_idx'] == ses_idx]
            df_fip_i = df_fip[df_fip['ses_idx'] == ses_idx]

            dummy_nwbs_list.append(dummy_nwb(df_trials_i, df_events_i, df_fip_i))
        else:
            warnings.warn(f"Skipping {ses_idx}: not found in all input DataFrames.", UserWarning)

    return dummy_nwbs_list

def get_dummy_nwbs_by_subject(df_trials, df_events, df_fip):
    df_trials['subject_id'] =  df_trials['ses_idx'].str.split('_').str[0]
    df_events['subject_id'] =  df_events['ses_idx'].str.split('_').str[0]
    df_fip['subject_id'] =  df_fip['ses_idx'].str.split('_').str[0]
    subject_id_list = df_trials.subject_id.unique()
    dummy_nwbs_list = []
    for subject_id in subject_id_list:
        # Check if ses_idx exists in all 3 dataframes
        if (
            subject_id in df_events['subject_id'].values and
            subject_id in df_fip['subject_id'].values and
            subject_id in df_trials['subject_id'].values
        ):
            df_trials_i = df_trials[df_trials['subject_id'] == subject_id]
            df_events_i = df_events[df_events['subject_id'] == subject_id]
            df_fip_i = df_fip[df_fip['subject_id'] == subject_id]

            dummy_nwbs_list.append(get_dummy_nwbs(df_trials_i, df_events_i, df_fip_i))
        else:
            warnings.warn(f"Skipping {subject_id}: not found in all input DataFrames.", UserWarning)

    return dummy_nwbs_list

def get_date_and_week_interval(df, start_date):
    date_series = pd.to_datetime(df['ses_idx'].str.split('_').str[1], format='%Y-%m-%d')
    week_interval_series = ((date_series - start_date).dt.days // 7) + 1
    return week_interval_series

def split_nwbs_by_week(nwbs_all):

    nwbs_by_week = []
    nwb_week_i = []
    curr_week = 1
    for nwb in nwbs_all:
        week_interval = nwb.df_trials.week_interval.unique()[0]
        if week_interval == curr_week:
            nwb_week_i.append(nwb)
        else:
            nwbs_by_week.append(nwb_week_i)
            nwb_week_i = [nwb]
            curr_week = week_interval
    nwbs_by_week.append(nwb_week_i)

    return nwbs_by_week

def split_nwbs_by_subject(nwbs_all):
    nwbs_by_subject = {}
    for nwb in nwbs_all:
        subject_id = nwb.session_id.split('_')[0]
        if subject_id not in nwbs_by_subject:
            nwbs_by_subject[subject_id] = []
        nwbs_by_subject[subject_id].append(nwb)

    return nwbs_by_subject

def enrich_nwb_by_week(df_sess, df_trials, df_events, df_fip):
    start_date = pd.to_datetime(df_sess['session_date'].min())

    df_sess['week_interval'] = get_date_and_week_interval(df_sess, start_date)
    df_trials['week_interval'] = get_date_and_week_interval(df_trials, start_date)
    df_events['week_interval'] = get_date_and_week_interval(df_events, start_date)
    df_fip['week_interval'] = get_date_and_week_interval(df_fip, start_date)

    return (df_sess, df_trials, df_events, df_fip)

def get_dummy_nwbs_by_week(df_sess,df_trials, df_events, df_fip):

    if 'week_interval' not in df_sess:
        df_sess, df_trials, df_events, df_fip = enrich_nwb_by_week(df_sess, df_trials, df_events, df_fip)
    week_interval_list = df_trials.week_interval.unique()
    dummy_nwbs_list = []
    for week_interval in week_interval_list:
        # Check if ses_idx exists in all 3 dataframes
        if (
            week_interval in df_events['week_interval'].values and
            week_interval in df_fip['week_interval'].values and
            week_interval in df_trials['week_interval'].values
        ):
            df_trials_i = df_trials[df_trials['week_interval'] == week_interval]
            df_events_i = df_events[df_events['week_interval'] == week_interval]
            df_fip_i = df_fip[df_fip['week_interval'] == week_interval]

            dummy_nwbs_list.append(get_dummy_nwbs(df_trials_i, df_events_i, df_fip_i))
        else:
            warnings.warn(f"Skipping {week_interval}: not found in all input DataFrames.", UserWarning)

    return df_sess, dummy_nwbs_list



def combine_dummy_nwbs_to_dfs(dummy_nwbs_list):
    """
    Given a list of dummy_nwb objects, concatenate their df_trials, df_events, and df_fip
    into three large DataFrames.

    Parameters
    ----------
    dummy_nwbs : list of dummy_nwb

    Returns
    -------
    tuple of pd.DataFrame
        (df_trials_all, df_events_all, df_fip_all)
    """

    df_trials_list = []
    df_events_list = []
    df_fip_list = []

    for nwb in dummy_nwbs_list:
        df_trials_list.append(nwb.df_trials)
        df_events_list.append(nwb.df_events)
        df_fip_list.append(nwb.df_fip)

    df_trials_all = pd.concat(df_trials_list, ignore_index=True)
    df_events_all = pd.concat(df_events_list, ignore_index=True)
    df_fip_all = pd.concat(df_fip_list, ignore_index=True)

    return df_trials_all, df_events_all, df_fip_all

def attach_dfs(nwb_file):

    nwb_file.df_events = nwb_utils.create_df_events(nwb_file)
    nwb_file.df_fip = nwb_utils.create_df_fip(nwb_file)
    nwb_file.df_trials = nwb_utils.create_df_trials(nwb_file)

    return nwb_file


def split_fiber(df_fip, preprocessing):
    """
    Split df_fip['event'] into 'patch_cord' ('G_0') and 'preprocessing' columns.

    get_all_df_for_nwb filters to channels built by appending the preprocessing
    suffix, so every event carries it and the split is exact.
    """
    suffix = "" if preprocessing == "raw" else f"_{preprocessing}"
    df_fip = df_fip.copy()
    df_fip["patch_cord"] = df_fip["event"].str.removesuffix(suffix)
    df_fip["preprocessing"] = preprocessing
    return df_fip


def _interested_channels(parameters):
    """Full FIP stream names for parameters['channels'] under the run's preprocessing,
    e.g. 'G_0' -> 'G_0_dff-bright_mc-iso-IRLS' (unchanged when preprocessing is 'raw')."""
    channels = list(parameters["channels"].keys())
    if parameters["preprocessing"] != "raw":
        channels = [channel + "_" + parameters["preprocessing"] for channel in channels]
    return channels


def select_sessions(file_locations, curation=None, **parameters):
    """
    Stage 1 of get_nwb_processed: build df_sess and apply every session-level curation
    rule, before any FIP data is read.

    Opens each NWB once and keeps the open object, so load_nwb_data can reuse it
    instead of opening the file a second time.

    file_locations: NWB paths (or a single path)
    curation: the run's curation table, or None. When given, the session rules run in
        this order, and the first rule to drop a session records its reason:
        drop_unchosen_recordings, drop_high_ignore_sessions. Lick-bias metrics are
        added to df_sess and curation but never drop a session.

    Returns (df_sess, curation, nwb_dict).
        df_sess: one row per kept session, sorted by session_date. With curation it
            also carries lat_bias_abs, var_lat_bias_abs and lick_bias (a flag). May be empty
            when every session was dropped.
        curation: updated table, or None when none was given.
        nwb_dict: {s3_location: open NWB} for exactly the sessions in df_sess, in
            df_sess order. If you filter df_sess between stages, narrow this the same
            way: nwb_dict = {p: nwb_dict[p] for p in df_sess["s3_location"]}.
    """
    if isinstance(file_locations, str):
        file_locations = [file_locations]

    # one open per session; trials are built here only to feed the lick-bias rule, and
    # load_nwb_data rebuilds them from the same open object
    nwb_dict, sess_frames, trial_frames = {}, [], []
    for i, path in enumerate(file_locations, 1):
        print(f"Loading NWB {i}/{len(file_locations)}: {path.split('/')[-1]}")
        nwb = nwb_utils.load_nwb_from_filename(path)
        print(f"  opened {path.split('/')[-1]}")
        nwb_dict[path] = nwb
        df_ses = nwb_utils.create_df_session(nwb)
        df_ses["s3_location"] = path
        sess_frames.append(df_ses)
        if curation is not None:
            try:
                df_tr = nwb_utils.create_df_trials(nwb, verbose=False)
                df_tr["s3_location"] = path
                trial_frames.append(df_tr)
            except Exception as e:
                # not dropped here: the session keeps NaN lick-bias metrics, and
                # load_nwb_data skips it on the same error, as it always has
                print(f"No trials for {path}: {e}; lick-bias QC skipped for it.")
    df_sess = pd.concat(sess_frames)

    # check for multiple sessions on the same day
    dup_mask = df_sess.duplicated(subset=['ses_idx'], keep=False)
    if dup_mask.any():
        warnings.warn(f"Duplicate sessions found for ses_idx: {df_sess[dup_mask]['ses_idx'].tolist()}."
                        "Keeping the one with more finished trials.")
        df_sess = (df_sess.sort_values(by=['ses_idx','finished_trials'], ascending=False)
                         .drop_duplicates(subset=['ses_idx'], keep='first')
                  )

    if curation is not None:
        # the curation CSV holds a row per recording regardless of what was dispatched,
        # so narrow it to the recordings kept above even when df_sess had no duplicates
        curation = data_curation_helpers.drop_unchosen_recordings(curation, df_sess)
        curation, df_sess = data_curation_helpers.drop_high_ignore_sessions(curation, df_sess)

        # keyed by s3_location, not ses_idx: two same-day recordings share a ses_idx, and
        # matching on it would pool both into one lick-bias estimate
        df_trials_raw = pd.concat(trial_frames, ignore_index=True) if trial_frames else pd.DataFrame()
        if len(df_trials_raw):
            df_trials_raw = df_trials_raw[df_trials_raw["s3_location"].isin(df_sess["s3_location"])]
        curation, df_sess = data_curation_helpers.add_lick_bias_metrics(
            curation, df_sess, df_trials_raw)

    # sort sessions
    df_sess = (df_sess.sort_values(by=['session_date'])
                         .reset_index(drop=True)
              )

    # only the kept sessions, in df_sess order; dropped sessions' objects are released
    nwb_dict = {path: nwb_dict[path] for path in df_sess["s3_location"]}
    return df_sess, curation, nwb_dict


def load_nwb_data(nwb_dict, **parameters):
    """
    Stage 2 of get_nwb_processed: read df_trials, df_events and df_fip from the NWBs
    select_sessions already opened, without opening them again.

    nwb_dict: {s3_location: open NWB} from select_sessions, in the order to load.

    Returns (df_trials, df_events, df_fip); df_fip carries split_fiber's patch_cord and
    preprocessing columns. A session whose trials, FIP or events fail to build is
    skipped as in co_utils.get_all_df_for_nwb.
    """
    if not nwb_dict:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    (df_trials, df_events, df_fip) = co_utils.get_all_df_for_nwb(
        filename_sessions=list(nwb_dict.values()),
        interested_channels=_interested_channels(parameters))

    if len(df_fip):
        df_fip = split_fiber(df_fip, parameters['preprocessing'])
    return df_trials, df_events, df_fip


def process_nwb_data(df_sess, df_trials, df_events, df_fip, curation=None, **parameters):
    """
    Stage 3 of get_nwb_processed: fiber-level curation, the foraging-model fit and the
    trial/FIP enrichment.

    Fiber curation runs first because it renames df_fip['event'] to each fiber's curated
    target, and the FIP enrichment names its df_trials columns after 'event'. The
    poor-model-fit curation runs before the FIP enrichment so the fiber trial table
    inherits its blanked columns.

    Returns (df_sess_fm, df_trials_final, df_events, df_fip_final, curation).
    Note: enrich_nwb_by_week, the last step, adds week_interval to its input frames in
    place.
    """
    if len(df_fip) and curation is not None:
        if not parameters.get("qc_curation", False):
            logger.info("Curation provided: the intended measurements in parameters['channels'] "
                        "are ignored in favor of the CSV's targets.")

        df_fip = data_curation_helpers.apply_curation_df_fip(df_fip, curation)

        # sessions left with no fibers would otherwise linger in df_sess while
        # get_dummy_nwbs skips them, so drop them here to keep the two in step
        kept_sessions = set(df_fip['ses_idx'].unique())
        df_sess = df_sess[df_sess['ses_idx'].isin(kept_sessions)]
        df_trials = df_trials[df_trials['ses_idx'].isin(kept_sessions)]

        if df_sess.empty:
            # nothing left to fit; same shape the empty-load path returns
            print("Curation left no fibers in any session; no model fit run.")
            return (df_sess, df_trials, df_events, df_fip, curation)

    df_trials_fm, df_sess_fm = co_utils.get_foraging_model_info(df_trials, df_sess, loc = None, model_name = parameters["fitted_model"])

    df_trials_enriched = enrich_dfs.enrich_df_trials_fm(df_trials_fm)

    # poor fits only spoil RPE / Q-value analyses, so remove the fit, not the session.
    # Runs before enrich_fip_in_df_trials so the fiber trial table inherits it
    if curation is not None:
        enrich_cols = df_trials_enriched.columns.difference(df_trials_fm.columns)
        curation, df_sess_fm, df_trials_enriched = data_curation_helpers.curate_poor_model_fits(
            curation, df_sess_fm, df_trials_enriched, enrich_cols)
    else:
        df_sess_fm[data_curation_helpers.POOR_FIT_COLUMN] = False  # no curation: every fit counts

    if len(df_fip):
        [df_fip_all, df_trials_fip_enriched] = enrich_dfs.enrich_fip_in_df_trials(df_fip, df_trials_enriched)
        (df_fip_final, df_trials_final, _) = enrich_dfs.remove_tonic_df_fip(df_fip_all, df_trials_enriched, df_trials_fip_enriched)
    else:
        warnings.warn(f"channels {_interested_channels(parameters)} not found in df_fip.")
        df_fip_final = df_fip
        # the model-fit trials, not the raw ones: callers read RPE / Q columns from it
        # whether or not any fiber was found
        df_trials_final = df_trials_enriched

    # remove preprocessing suffix from df_trials
    if parameters['preprocessing'] != "raw":
        suffix = '_' + parameters['preprocessing']
        df_trials_final = df_trials_final.rename(columns=lambda c: c.replace(suffix, '') if c.startswith('data') else c)

    # add week intervals
    df_sess_fm, df_trials_final, df_events, df_fip_final = enrich_nwb_by_week(df_sess_fm, df_trials_final, df_events, df_fip_final)
    # return all dataframes, plus curation narrowed to the loaded recordings
    # (None when no curation was given)
    return (df_sess_fm, df_trials_final, df_events, df_fip_final, curation)


def get_nwb_processed(file_locations, curation=None, **parameters):
    """
    Load, curate and enrich the sessions in file_locations:
    select_sessions -> load_nwb_data -> process_nwb_data. Call those directly to stop
    after any stage, e.g. select_sessions alone to tune session-level QC thresholds
    without reading FIP data.

    Returns (df_sess, df_trials, df_events, df_fip, curation). When curation drops every
    session, df_sess is empty, the three data frames are empty, and no FIP is read.
    """
    df_sess, curation, nwb_dict = select_sessions(file_locations, curation=curation, **parameters)
    if df_sess.empty:
        # nothing left to load; hand the curation back so the caller can still save it
        print("Every session was dropped by curation; no NWB data loaded.")
        return (df_sess, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), curation)

    df_trials, df_events, df_fip = load_nwb_data(nwb_dict, **parameters)
    return process_nwb_data(df_sess, df_trials, df_events, df_fip,
                            curation=curation, **parameters)