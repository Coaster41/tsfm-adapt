"""Infra: environment, per-node cache, bundles, array runner, submit commands (owned by the infra worktree).

Imports nothing heavy (no torch) so the runner can stage the node before the training code loads.
"""
