"""
The experimental campaign.

  plan       every run of the paper, as a list of configurations (make_config, make_plan)
  run_one    run one configuration in its own process and write <out_dir>/<key>.json
  launch     run a plan in parallel, one process per run, with resume
  run_slice  the share of the plan given to one Slurm array task
"""
