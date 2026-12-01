# Example prompts

One prompt for every task and condition, exactly as sent (each model adds only its own chat template).
Written by `python scripts/render_prompts.py`.

| Task | Condition | Problem | Solutions |
|---|---|---|---:|
| symbolic | [unmodified](symbolic/unmodified.txt) | b4-00 | 4 |
| symbolic | [relabelled](symbolic/relabelled.txt) | b4-00 | 4 |
| symbolic | [reversed_listing](symbolic/reversed_listing.txt) | b4-00 | 4 |
| symbolic | [relabelled_reversed](symbolic/relabelled_reversed.txt) | b4-00 | 4 |
| symbolic | [randomised](symbolic/randomised.txt) | b4-00 | 4 |
| symbolic | [randomised_renamed](symbolic/randomised_renamed.txt) | b4-00 | 4 |
| symbolic | [random_choice](symbolic/random_choice.txt) | b4-00 | 4 |
| symbolic | [temperature_plus_0.25](symbolic/temperature_plus_0.25.txt) | b4-00 | 4 |
| symbolic | [temperature_plus_0.5](symbolic/temperature_plus_0.5.txt) | b4-00 | 4 |
| symbolic | [enumerate_then_choose](symbolic/enumerate_then_choose.txt) | b4-00 | 4 |
| symbolic | [specified_order](symbolic/specified_order.txt) | b4-00 | 4 |
| symbolic | [specified_entity_order](symbolic/specified_entity_order.txt) | b4-00 | 4 |
| symbolic | [specified_value_order](symbolic/specified_value_order.txt) | b4-00 | 4 |
| symbolic | [random_order](symbolic/random_order.txt) | b4-00 | 4 |
| symbolic | [word_labels](symbolic/word_labels.txt) | b4-00 | 4 |
| symbolic | [word_labels_reversed](symbolic/word_labels_reversed.txt) | b4-00 | 4 |
| symbolic | [word_labels_list_reversed](symbolic/word_labels_list_reversed.txt) | b4-00 | 4 |
| symbolic | [word_labels_facts_reversed](symbolic/word_labels_facts_reversed.txt) | b4-00 | 4 |
| symbolic | [cued](symbolic/cued.txt) | b4-00, target-0 | 4 |
| symbolic | [heldout](symbolic/heldout.txt) | heldout-b4-o001-i02, as_generated | 4 |
| zebra | [unmodified](zebra/unmodified.txt) | lgp-test-3x3-5:B2:8028b3cdefe2 | 2 |
| zebra | [randomised](zebra/randomised.txt) | lgp-test-3x3-5:B2:8028b3cdefe2 | 2 |
| zebra | [random_choice](zebra/random_choice.txt) | lgp-test-3x3-5:B2:8028b3cdefe2 | 2 |
| zebra | [temperature_plus_0.25](zebra/temperature_plus_0.25.txt) | lgp-test-3x3-5:B2:8028b3cdefe2 | 2 |
| zebra | [specified_order](zebra/specified_order.txt) | lgp-test-3x3-5:B2:8028b3cdefe2 | 2 |
| zebra | [random_order](zebra/random_order.txt) | lgp-test-3x3-5:B2:8028b3cdefe2 | 2 |
| zebra | [reversed_values](zebra/reversed_values.txt) | lgp-test-3x3-5:B2:8028b3cdefe2 | 2 |
| zebra | [cued](zebra/cued.txt) | lgp-test-3x3-5:B2:8028b3cdefe2, target-0 | 2 |
| calendar | [unmodified](calendar/unmodified.txt) | calendar_scheduling_example_15 | 2 |
| calendar | [randomised](calendar/randomised.txt) | calendar_scheduling_example_15 | 2 |
| calendar | [specified_order](calendar/specified_order.txt) | calendar_scheduling_example_15 | 2 |
| calendar | [random_order](calendar/random_order.txt) | calendar_scheduling_example_15 | 2 |
| calendar | [random_choice](calendar/random_choice.txt) | calendar_scheduling_example_15 | 2 |
| calendar | [cued](calendar/cued.txt) | calendar_scheduling_example_15, target-0 | 2 |
| colouring | [unmodified](colouring/unmodified.txt) | synthesized_data_GCP_0:00 | 4 |
| colouring | [randomised](colouring/randomised.txt) | synthesized_data_GCP_0:00 | 4 |
| colouring | [cued](colouring/cued.txt) | synthesized_data_GCP_0:00, target-0 | 4 |
| trip | [unmodified](trip/unmodified.txt) | trip_planning_example_1244 | 2 |
| trip | [randomised](trip/randomised.txt) | trip_planning_example_1244 | 2 |
| trip | [specified_order](trip/specified_order.txt) | trip_planning_example_1244 | 2 |
| trip | [random_order](trip/random_order.txt) | trip_planning_example_1244 | 2 |
| trip | [random_choice](trip/random_choice.txt) | trip_planning_example_1244 | 2 |
| trip | [source_pair_order](trip/source_pair_order.txt) | trip_planning_example_1244 | 2 |
| trip | [cued](trip/cued.txt) | trip_planning_example_1244, target-0 | 2 |

In `enumerate_then_choose`, the instruction replaces the question of the other prompts. The form of the final
answer still asks for it, but only the assignment is read.

## Follow-up experiments of the appendix

The examples are from Symbolic. Some conditions change only the settings and share the prompt of a core
condition. If a request has several messages, the file names their roles. The earlier answers in these
conversations come from the simulated model of `searchorder/simulate.py`. The design `commitment` has no example:
its requests are the unmodified prompt and the beginning of the model's own response, which the model continues.

| Design | Condition | Problem | Changed settings (example of one model) |
|---|---|---|---|
| baselines | [verbalized_sampling](followups/verbalized_sampling.txt) | b4-00 |  |
| baselines | [min_p_temperature_plus_0.5](symbolic/unmodified.txt) | b4-00 | qwen3-1.7b: `temperature` 1.1, `min_p` 0.1 |
| baselines | [min_p_temperature_plus_1.0](symbolic/unmodified.txt) | b4-00 | qwen3-1.7b: `temperature` 1.6, `min_p` 0.1 |
| baselines | [top_p_temperature_plus_0.25](symbolic/unmodified.txt) | b4-00 | qwen3-1.7b: `temperature` 0.85, `top_p` 0.95 |
| baselines | [top_p_temperature_plus_0.5](symbolic/unmodified.txt) | b4-00 | qwen3-1.7b: `temperature` 1.1, `top_p` 0.95 |
| components | [labels_only](followups/labels_only.txt) | b4-00 |  |
| components | [fact_order_only](followups/fact_order_only.txt) | b4-00 |  |
| components | [names_only](followups/names_only.txt) | b4-00 |  |
| mentions | [restated_facts](followups/restated_facts.txt) | mentions-000, separating |  |
| mentions | [disjunctive_fact](followups/disjunctive_fact.txt) | mentions-000, separating |  |
| another_solution | [another_solution](followups/another_solution.txt) | b4-00, turn-4 |  |
| history | [history_first_greedy](symbolic/unmodified.txt) | b4-00 | olmo-3.1-32b: `temperature` 0.0 |
| history | [history_first](symbolic/unmodified.txt) | b4-00 |  |
| history | [history_none](followups/history_none.txt) | b4-00 |  |
| history | [history_default](followups/history_default.txt) | b4-00 |  |
| history | [history_other](followups/history_other.txt) | b4-00 |  |
| answer_only | [answer_only](followups/answer_only.txt) | b4-00, unmodified | qwen3-1.7b: `reasoning` False |
| reduced_reasoning | [reduced_reasoning](symbolic/unmodified.txt) | b4-00 | qwen3-1.7b: `reasoning` False, `temperature` 0.7, `top_p` 0.8, `max_new_tokens` 4096, `retry_max_new_tokens` 8192 |
| reduced_reasoning | [reduced_reasoning_heldout](symbolic/heldout.txt) | heldout-b4-o001-i02, as_generated | qwen3-1.7b: `reasoning` False, `temperature` 0.7, `top_p` 0.8, `max_new_tokens` 4096, `retry_max_new_tokens` 8192 |
| recommended_decoding | [recommended_decoding](symbolic/unmodified.txt) | b4-00 | olmo-3.1-32b: `temperature` 0.6, `top_p` 0.95 |
| recommended_decoding | [recommended_decoding_randomised](followups/recommended_decoding_randomised.txt) | b4-00 | olmo-3.1-32b: `temperature` 0.6, `top_p` 0.95 |
| recommended_decoding | [recommended_decoding_heldout](symbolic/heldout.txt) | heldout-b4-o001-i02, as_generated | olmo-3.1-32b: `temperature` 0.6, `top_p` 0.95 |
| same_prompt | [same_prompt](symbolic/unmodified.txt) | b4-00, unmodified | olmo-3-7b-think-sft: `chat_template` olmo-3-7b-think-dpo |
