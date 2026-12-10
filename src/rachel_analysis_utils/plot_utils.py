import seaborn as sns
from rachel_analysis_utils import analysis_utils


def wrap_label(label, width=25):
    """Wrap a long underscore-separated column name onto multiple lines (break after underscores)."""
    lines, cur = [], ""
    for part in label.split("_"):
        piece = part if not cur else f"{cur}_{part}"
        if cur and len(piece) > width:
            lines.append(cur + "_")
            cur = part
        else:
            cur = piece
    lines.append(cur)
    return "\n".join(lines)


def plot_bayer_glimcher(nwb, avg_signal_col, ax, max_lag=6):
    # get trial-level data
    df_trials = nwb.df_trials
    y_col = avg_signal_col
    # run regression
    results = analysis_utils.regression_choice_time_vs_reward(df_trials, reward_col='earned_reward', max_lag=max_lag, y_col=y_col)

    coef_df = results['coef'].reset_index().rename(columns={'index': 'lag'})
    # drop the intercept ('const') row; only lag terms are plotted
    coef_df = coef_df[coef_df['lag'].str.contains(r'lag\d+', regex=True)].copy()
    coef_df['lag_num'] = coef_df['lag'].str.extract(r'lag(\d+)', expand=False).astype(int)
    coef_df['session_id'] = nwb.session_id

    # plot coefficients with error bars
    sns.lineplot(x='lag_num', y='coef', data=coef_df, ax=ax, marker='o')
    ax.errorbar(x=coef_df['lag_num'], y=coef_df['coef'],
                yerr=[coef_df['coef'] - coef_df['ci_lower'], coef_df['ci_upper'] - coef_df['coef']],
                fmt='none', c='black', capsize=5)
    ax.axhline(0, color='gray', linestyle='--')
    ax.set_xlabel('Reward Lag (0=current trial)')
    ax.set_ylabel('Regression Coefficient on Choice Time')
    ax.set_xticks(coef_df['lag_num'].unique())
    return ax, coef_df, y_col


def plot_RPE_by_avg_signal(df_trials, avg_signal_col, ax):

    # clean data, split df_trials
    df_trials_clean = df_trials.dropna(subset = [avg_signal_col, 'RPE_earned'])

    if len(df_trials_clean) == 0:
        print("no RPE_earned values found, skipping plot")
        return ax

    df_trials_neg = df_trials_clean.query('RPE_earned < 0')
    df_trials_pos = df_trials_clean.query('RPE_earned >= 0')


    # Scatter for RPE_earned < 0
    if not df_trials_neg.empty:
        sns.scatterplot(
            data=df_trials_neg,
            x='RPE_earned',
            y=avg_signal_col ,
            hue='ses_idx',
            s=40,
            alpha=0.7,
            legend=False,
            ax = ax
        )
        (x_fit, y_fit, slope) = analysis_utils.get_RPE_by_avg_signal_fit(df_trials_neg, avg_signal_col)
        ax.plot(x_fit, y_fit, color='blue', lw=2, label=f'RPE < 0: {slope:.3f}')


    # lmplot for RPE_earned > 0 (overlay line only)
    if not df_trials_pos.empty:
        # Plot scatter for positive as well for context
        sns.scatterplot(
            data=df_trials_pos,
            x='RPE_earned',
            y=avg_signal_col,
            hue='ses_idx',
            s=40,
            alpha=0.7,
            marker='X',
            legend=False,
            ax = ax
        )
        (x_fit, y_fit, slope) = analysis_utils.get_RPE_by_avg_signal_fit(df_trials_pos, avg_signal_col)
        ax.plot(x_fit, y_fit, color='red', lw=2, label=f'RPE >= 0: {slope:.3f}')
    ax.set_xlabel('RPE_earned')
    ax.set_ylabel(wrap_label(avg_signal_col))
    ax.legend(framealpha=0.5, title = "LM fitted slopes", fontsize='small')

    return ax
