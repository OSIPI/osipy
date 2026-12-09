# SEPAL reference data

`hifi_reference.json` holds DESPOT1-HIFI reference values generated with
[SEPAL](https://github.com/mjt320/SEPAL) 1.3.2 (M. Thrippleton, University of
Edinburgh, Apache-2.0): forward-model signals from `sepal.t1_fit.spgr_signal`
and `sepal.t1_fit.irspgr_signal`, and `sepal.t1_fit.HIFI` fits of noisy
signals. It is used by `tests/unit/dce/test_t1_hifi.py`.

Times are in milliseconds (SEPAL itself works in seconds). The two protocols
are illustrative and not taken from a specific study.

## Regeneration

SEPAL is not an osipy dependency.

```bash
pip install sepal==1.3.2
python scripts/generate_hifi_reference.py
```
