# Zero-shot D Action L1 (D full sampled)

Evaluation uses `local/calvin_d_full_v3`, first 100 dataloader batches, `batch_size=128` (`num_frames=12800`).

| model | checkpoint_step | eval_dataset | eval_subset | num_frames | mean_action_l1 |
| --- | --- | --- | --- | --- | --- |
| B only | 1000 | local/calvin_d_full_v3 | first_100_batches_b128 | 12800 | 0.501466 |
| B only | 2000 | local/calvin_d_full_v3 | first_100_batches_b128 | 12800 | 0.496208 |
| ABC | 1000 | local/calvin_d_full_v3 | first_100_batches_b128 | 12800 | 0.499484 |
| ABC | 2000 | local/calvin_d_full_v3 | first_100_batches_b128 | 12800 | 0.494795 |
