"""
check_mpeak_scale.py — Calibrate sigma_col (f_colour) against the intrinsic
spread of log10(Mpeak_Scale) at fixed Vpeak, separately for centrals and
satellites, using a checkpoint file.

Run from ~/DirectSHAM/pipeline after cosmodesi_env (login node is fine):
    python check_mpeak_scale.py [checkpoint.fits]
Default: seed000 fiducial North checkpoint.
"""
import sys
import numpy as np
import fitsio

DEFAULT = ("/global/cfs/cdirs/desi/users/smcole/DirectSHAM/16thNov/N_neigh_lum50/"
           "seed000_sig_lgv0.24_0.42_fc0.00_al0.02/subhalos_N_70.0_N_neigh_vpeak1000.fits")
fn = sys.argv[1] if len(sys.argv) > 1 else DEFAULT

cols_avail = fitsio.FITS(fn)[1].get_colnames()
print("Columns:", cols_avail)
need = [c for c in ("Vpeak", "Mpeak_Scale", "upid", "FracZpeak") if c in cols_avail]
missing = {"Vpeak", "Mpeak_Scale", "upid"} - set(need)
if missing:
    sys.exit(f"Missing columns {missing}: cannot run this check on this file.")

d = fitsio.read(fn, columns=need)
lgv = np.log10(d["Vpeak"])        # note: post-scatter Vpeak in the checkpoint
lga = np.log10(d["Mpeak_Scale"])
sat = d["upid"] != -1
a_max = d["Mpeak_Scale"].max()
print(f"\nN = {len(d):,}   satellite fraction = {sat.mean():.3f}   max Mpeak_Scale = {a_max:.4f}")

print("\n lgVpeak bin | f_sat | cen: frac at a_max, std(log a) | sat: std(log a), median(log a)")
for lo in np.arange(2.0, 2.8, 0.1):
    m = (lgv >= lo) & (lgv < lo + 0.1)
    if m.sum() < 1000:
        continue
    c, s = m & ~sat, m & sat
    at_max = np.mean(np.isclose(d["Mpeak_Scale"][c], a_max, atol=1e-4))
    print(f"  {lo:.1f}-{lo+0.1:.1f}   | {s.sum()/m.sum():.3f} | "
          f"{at_max:6.3f}, {np.std(lga[c]):.3f}             | "
          f"{np.std(lga[s]):.3f}, {np.median(lga[s]):+.3f}")

if "FracZpeak" in need:
    print("\nMean FracZpeak: centrals {:.3f}, satellites {:.3f}".format(
        np.mean(d["FracZpeak"][~sat]), np.mean(d["FracZpeak"][sat])))
