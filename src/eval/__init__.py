"""Downstream evaluation harnesses (needle retrieval over structured documents).

Kept import-light on purpose: ``scripts/run_eval_synthetic.py --help`` should not
pay for torch/transformers imports, so submodules are imported explicitly.
"""
