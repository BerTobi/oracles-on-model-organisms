# Code that ran on the pilot pod

The files here are the code bundle as uploaded to the pilot pod (3 December 2026). Twelve files of that bundle are left
out of this copy: the trainer setup `pod_setup.sh` with `crossmodel_patch.py` and ten `apply_*.py` patch scripts, which
were written for earlier work. Their combined effect on Karvonen's trainer @ 9816813 is
`code/orgoracle/trainer_9816813.diff`, which gives byte-identical trainer files (checked 8 December 2026, see
`LOGBOOK.md`); `code/orgoracle/setup_trainer.sh` applies it with the same package versions. The originals are in the
earlier repository's `code/` folder at commit b5bb4b1 (its `pod_setup.sh` there lacks only the `pyarrow==21.0.0` pin).
`phase0_setup.sh` here is now `code/orgoracle/setup_test_env.sh`.
