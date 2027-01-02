# Viva map: where to find what
| Question | Code | Test |
|---|---|---|
| How are bars computed from raw trades? | `src/c03/data/barstore.py` `compute_bars` | `tests/unit/test_barstore.py` (slow reference for every column) |
| How do you know the data is right? | `barstore.py` `crosscheck`, `cmd_verify` | `tests/integration/test_store.py` |
| What does each column mean? | `docs/DATA_DICTIONARY.md` | `test_columns_match_dictionary` |
| Where are the settings? | `configs/`, `src/c03/common/config.py` | `tests/unit/test_config.py` |
| How are synthetic events made? | `src/c03/synth/injectors.py`, `configs/synth.yaml` | `tests/unit/test_synth.py` |
| How is a pump-and-dump event made? | `src/c03/synth/pump_model.py` | `test_template_describes_the_pump`, protocol S-R1 repair round 1 |
| Where do the pump sizes come from? | `src/c03/synth/pumps.py` `measure` | `python -m c03 synth calibrate`, table in `results/S2.md` |
| How are features computed and scaled? | `src/c03/features/` | `tests/unit/test_features.py` (slow reference) |
| Can a feature see the future? | `features/normalise.py` | `tests/leakage/test_no_future.py` |
| How does each model work? | `src/c03/models/autoencoder.py`, `xgb.py`, `transformer.py`; simple rules in `baselines.py` | `tests/integration/test_models.py` |
| What does a model get as training data? | `src/c03/models/dataset.py` | `test_training_set_has_no_dev_day_no_tail_and_equal_events` |
| How is a detector judged? | `src/c03/models/evaluate.py`, `protocols/M1_models.md` | `tests/unit/test_evaluate.py` |
| What was tried when the first models missed real pumps, and what came out? | `protocols/M1_models.md` (diagnosis, repair round 1 and its result), `train.py` `choose_arm`, `synth/plan.py` `build_extension` | `test_extra_days_are_new_train_days_and_keep_the_plan` |
| How do real pumps enter the training? | `src/c03/models/pump_check.py` `read_training_event`, `dataset.py` `_real_rows` | `test_real_pumps_join_the_training_as_family_f1` |
| What did other papers do, and what did we take? | `docs/RELATED_WORK.md` | |
| Does it work on real manipulation? | `src/c03/models/pump_check.py` (rehearsal, 2019 pumps); protocol V2, `results/S6_real_pumps_2020.md` | `test_pump_rehearsal_finds_a_planted_burst` |
| How is it validated on real data, and what can that not show? | `protocols/V2_real_pumps.md`, `docs/REAL_DATA_PLAN.md`, `src/c03/validate/real_pumps.py` | `test_real_pumps_are_opened_once_and_go_on_after_a_stop` |
| Why was this choice made? | `docs/DECISIONS.md` | |
| What was fixed before seeing results? | `protocols/` | |
| Why did the transformer get worse on synthetic events in round 2? | `protocols/M1_models.md`, result of repair round 2 | |
| How are three detectors joined into one score? | `src/c03/scoring/fusion.py`, `protocols/S4_score.md` | `tests/unit/test_scoring.py` |
| The market changes. How do the models keep up? | `src/c03/models/refresh.py`, `src/c03/scoring/refreshed.py`, `protocols/M4_refresh.md` | `test_refresh_never_sees_its_own_days` |
| Does it work on data nobody looked at, and on a pattern nobody was shown? | `src/c03/scoring/opened.py`, `configs/fake_breakout.yaml`, `protocols/T1_test.md` | `test_test_with_the_models_of_its_months_on_another_machine`, `test_fake_breakout_breaks_the_last_hour_and_comes_back` |
| Which hypothesis failed on TEST, and what was done about it? | `src/c03/scoring/opened.py` `measure` (H-S7), `src/c03/figures.py` `months_outside`, `results/S4_test.md` | `test_months_outside_the_range_are_named_with_their_side` |
| Do the models see the pattern, or only that something was planted? | `src/c03/scoring/placebo.py`, `src/c03/orderbook/check.py`, protocols T1 section 5 and L2 sections 5 to 7 | `test_the_placebo_check_scores_like_the_history_and_closes_test`, `test_planting_nothing_leaves_no_trace`, `test_version_b_plants_the_same_patterns_in_another_way` |
| Where do the pictures of the report come from, and can they show a closed TEST? | `src/c03/figures.py` | `test_closed_results_are_not_drawn`, `test_a_day_shows_the_same_states_as_the_score` |
| What does the T-GNN do without an order book? | `src/c03/models/graph.py`, `protocols/M3_graph.md` | `test_graph_looks_back_only_and_the_short_way_is_equal`, `test_every_feature_has_few_neighbours_and_no_edges_means_no_messages` |
| How does a broken relation between features show? | `src/c03/models/comovement.py` | `test_comovement_sees_a_broken_relation_and_not_a_larger_move` |
| What happens when scoring is stopped halfway? | `src/c03/scoring/saved.py` | `test_a_stopped_run_goes_on_and_both_outputs_need_one_pass` |
| Where does the 0-100 Integrity Score come from? | `src/c03/scoring/integrity.py` `p_values`, `display_score` | `test_p_values_match_a_slow_loop`, `test_display_score_has_the_agreed_points` |
| How is the ALERT level set? | `integrity.py` `budget_level`, `adaptive_level` | `test_budget_level_keeps_the_budget`, `test_adaptive_level_brings_the_rate_back_after_a_shift` |
| How do we know TEST was opened only once? | `src/c03/scoring/run.py` `cmd_test` | `test_test_is_opened_once` |
| How can the system find a kind of manipulation nobody showed it? | `src/c03/models/disturb.py`, `sequence.py`, `protocols/M2_unseen.md` | `tests/unit/test_disturb.py` |
| How do we know the left-out family really is unseen? | `src/c03/models/unseen.py` `stretches` | `test_a_left_out_family_leaves_no_trace_in_the_stretches` |
| Which simple statistics look for unusual minutes, and why several time scales? | `src/c03/models/scan.py`, `protocols/M5_scan.md` | `tests/unit/test_scan.py` |
| How is an order book built from updates only, and how do we know it is right? | `src/c03/orderbook/rebuild.py`, `protocols/L2_orderbook.md` | `test_rebuilt_book_equals_a_simple_one` |
| What does spoofing look like for the models, and what do they compare it with? | `src/c03/orderbook/plant.py`, `features.py` | `test_every_rule_reacts_to_its_pattern`, `test_features_look_back_only` |
| How are the order-book detectors trained, and how do we know a left-out pattern is unseen? | `src/c03/orderbook/detector.py` | `test_a_left_out_pattern_leaves_no_trace` |
| How was the order-book detector chosen, and was its TEST opened only once? | `src/c03/orderbook/result.py`, `protocols/L2_orderbook.md` section 4 | `test_tune_freezes_and_test_is_opened_once` |
| What was tried to find order-book patterns nobody showed? | `src/c03/orderbook/arms.py`, `src/c03/models/sequence.py` `mixed`, protocol L2 section 8 | `test_arms_are_compared_without_opening_test`, `test_whole_groups_are_disturbed_together` |
| How were the order-book days chosen? | `src/c03/orderbook/build.py` `plan` | `test_plan_is_fixed_and_covers_all_splits` |
| How does the work move to another machine without opening TEST? | `src/c03/data/move.py` | `test_the_work_moves_to_another_machine_and_back` |
| Why a transformer and not only XGBoost? | `protocols/M2_unseen.md`, `xgboost_disturbed` in `unseen.py` | |
| How strong is the effect of an alert, and how long until the market is back to usual? | `src/c03/impact/measure.py`, `survival.py`, `protocols/R1_impact.md`, `results/S7_impact.md` | `test_planted_recovery_time_comes_back`, `test_survival_curve_counts_censored_cases` |
| Do alerts with more evidence have a larger impact, and what happens to spread and depth? | `src/c03/impact/links.py`, protocol R1 (H-R2, H-R4) | `test_more_evidence_and_larger_impact_go_together`, `test_spread_and_depth_are_measured_on_order_book_days_only` |
| How good is the order-book detector, and what does it not find? | `results/L2_test.md`, `src/c03/orderbook/result.py` | `cmd_test` opens TEST once: `tests/unit/test_orderbook_detector.py` |
| How do you know the measured impact is not there on quiet days too? | `impact/run.py` `placebo`, `measure.py` `controls` | `test_quiet_moments_have_no_impact_and_the_daily_pattern_is_gone` |
| Why did the system raise this alert? | `src/c03/explain/shapley.py`, `protocols/E1_evidence.md` part A | `test_contributions_are_exact_and_add_up` |
| How sure is an alert? | `src/c03/uncertainty/evidence.py`, E1 part B | `test_evidence_level_counts_the_checks` |
| Are explanations, evidence level and similar moments tested? What do the numbers not say? | `protocols/E1_evidence.md`, "Result" | `test_evidence_command_measures_dev_and_keeps_test_closed` |
| How does the system say which manipulation pattern an alert looks like? | `src/c03/pattern/namer.py`, `protocols/N1_pattern_name.md` | `test_clear_patterns_get_their_name_and_normal_minutes_none` |
| What if it looks like none of them? | `src/c03/pattern/namer.py` `names_at` (conformal, one pattern has to be left) | `test_a_pattern_that_was_never_shown_gets_no_name` on made-up data; on TEST H-N3 **failed**: 75% still get a name (`protocols/N1_pattern_name.md`, "Result") |
| TEST was already opened: what does the result of the names count for? | `protocols/N1_pattern_name.md`, "What TEST can and cannot count for" | - |
| Are the explanations judged by models that already know the TEST months? | `src/c03/engine/scorer.py` `MonthScorer`, `src/c03/engine/evidence.py`, E1 "Additions" | `test_test_with_the_models_of_its_months_on_another_machine` |
| Why did BTC get no ALERT on 5 August 2024? | `src/c03/figures.py` `event_ranks`, `results/S4_test.md` | `results/S4_test.md`, "Three known market events" |
| Did this happen before? Can a neighbour come from the future? | `src/c03/similar/index.py`, E1 part C | `test_neighbours_come_from_the_past_of_the_same_coin_and_stay_apart` |
| What is a model version, and can it change after its release? | `src/c03/engine/bundle.py`, `registry.py` | `test_a_changed_detector_is_refused_and_versions_are_never_rewritten` |
| How are the models retrained, and what if the new one is worse? | `src/c03/engine/retrain.py`, `protocols/M7_release.md` | `test_retraining_makes_a_checked_version_and_leaves_confirmed_alerts_out`, `test_versions_switch_and_go_back` |
| Did you try it on real manipulation, and what did you find wrong? | `src/c03/validate/real_pumps.py`, `level.py`, `results/S6_rehearsal_2019.md`, `results/S6_level_2019.md`, `docs/REAL_DATA_PLAN.md` | `test_rehearsal_uses_the_earlier_pumps_and_leaves_the_hold_out_closed`, `test_level_of_the_product_on_longer_histories` |
| What came out on real pumps that the system had never seen? | `results/S6_real_pumps_2020.md`, protocol V2 "Result" | `test_real_pumps_are_opened_once_and_go_on_after_a_stop` |
| Is the price rule really that bad, or did you cut it? | `src/c03/validate/price_check.py`, protocol V2 "After the opening" | `test_a_cut_rule_cannot_find_pumps_when_quiet_days_reach_the_cut` |
| Where do the real pumps come from, and is one pump counted twice? | `src/c03/validate/lists.py`, `configs/pump_lists.yaml`, protocol V2 "More lists" | `test_one_pump_in_several_lists_counts_once`, `test_later_pumps_are_refused` |
| How does it do on real pumps that you never used for a choice? | `src/c03/validate/lists.py` `check`, `results/S6_lists_2019.md` | `test_new_lists_are_tried_on_late_2019_only` |
| What did you do about the two failed hypotheses, and why is that not cheating? | `src/c03/engine/version2.py`, `src/c03/pattern/gate.py`, `protocols/N2_version2.md` | `test_version_2_is_chosen_without_the_later_days`, `test_strange_moments_lose_their_name_and_known_ones_keep_it` |
| Does it work on a pattern and a month that nobody had seen? | `src/c03/engine/december.py`, `configs/december.yaml`, protocol N2 sections 4 and 7, `results/S8_december_2026.md` | `test_december_opens_once_after_the_authors_choice`, `test_marking_the_close_ends_at_a_full_hour_and_fades`, `test_floor_or_ceiling_takes_the_movement_away_and_gives_it_back` |
| Does it react to something real on BTC, and not only to planted events? | `src/c03/validate/real_btc.py`, `configs/real_btc.yaml`, `protocols/B1_real_btc.md` | `test_models_know_nothing_after_their_month`, `test_cases_are_trained_apart_measured_once_and_never_released`, `test_only_an_alert_that_starts_inside_counts` |
| Why were there too many alerts in some months, and what did you do about it? | `src/c03/scoring/monthly.py`, `protocols/H7_alerts_per_month.md` | `test_excess_at_the_start_of_the_months_is_seen`, `test_test_months_explain_but_never_compare` |
| Is the live score the same as the score that was tested? | `src/c03/engine/live.py` `Coin` | `test_live_minutes_equal_the_history` |
| What happens when the connection to Binance breaks? | `live.py` `Minutes.repair` | `test_live_bars_equal_the_bar_store_even_when_messages_were_lost`, `test_lost_trades_that_cannot_be_fetched_are_no_data` |
| How do other components use C03, and what if a route changes? | `docs/API_CONTRACT.md`, `src/c03/api/app.py` | `test_openapi_is_the_stored_contract` |
| How would the database be replaced? | `src/c03/store/repository.py`, the only file with SQL | `tests/unit/test_repository.py` |

New rows are added at the end of every stage.
