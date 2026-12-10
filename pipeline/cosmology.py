# cosmology.py

from astropy.cosmology import FlatLambdaCDM

cosmo = FlatLambdaCDM(H0=100, Om0=0.313, Tcmb0=2.725)