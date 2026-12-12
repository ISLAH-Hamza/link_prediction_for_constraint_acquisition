"""
ML-QuAcq: machine-learned recommendation queries for constraint acquisition, inside QuAcq and GrowAcq (PyConA 0.4.3).

Subpackages:
  methods      the learning methods: P-QuAcq (fixed), ML-QuAcq-E (edge-based MLP), ML-QuAcq-N (relational GIN)
  experiments  plan of the campaign, one run, parallel launch with resume, Slurm share
  analysis     progress, export and summary of the results

This module imports nothing heavy on purpose: run_one sets the thread variables before numpy and torch are loaded.
"""
__version__ = "1.0.0"
