export type CallRow = {
  ticker: string; date: string; word_count: number; prepared_word_count: number; qa_word_count: number;
  positive_rate_per_1k: number; negative_rate_per_1k: number; uncertainty_rate_per_1k: number;
  hedge_rate_per_1k: number; prepared_hedge_rate_per_1k: number; qa_hedge_rate_per_1k: number;
  net_tone: number; sentiment_score_0_10: number; hedge_terms: string; positive_terms: string;
  negative_terms: string; uncertainty_terms: string; return_5d: number; drawdown_5d: number;
  abnormal_return_5d: number; abnormal_drawdown_5d: number; baseline_date: string; window_end_date: string;
};

export type Coefficient = {
  specification: string; target: string; feature: string; coefficient: number; ci_low: number; ci_high: number;
  p_value_hc3: number; q_value_fdr_bh?: number; r_squared: number; n_observations: number; excluded_ticker?: string;
};

export type Model = {
  coefficients: Record<string, number>; p_values_hc3: Record<string, number>;
  confidence_intervals_95_hc3: Record<string, [number, number]>; r_squared: number; n_observations: number;
};

export type DashboardData = {
  metadata: { calls: number; companies: number; date_start: string; date_end: string; excluded_observations: number; last_analysis_date: string; transcript_text_public: boolean; sector_analysis_reason: string; };
  results: {
    univariate_hedge_model: Model; multivariate_controls_model: Model;
    spearman_hedge_vs_drawdown: { rho: number; p_value: number };
    coefficient_comparison: Coefficient[]; leave_one_ticker_out: Coefficient[]; outlier_sensitivity: Coefficient[];
    signal_screen: Coefficient[]; prepared_vs_qa: Record<string, number>; yearly_estimates: Coefficient[];
    temporal_holdout: { n_train: number; n_test: number; train_end: string; test_start: string; test_rmse: number; test_r_squared: number; method: string };
    influential_calls: Array<{ ticker: string; date: string; hedge_rate_per_1k: number; drawdown_5d: number; cooks_distance: number }>;
  };
  calls: CallRow[];
};
