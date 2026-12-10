import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import host_subplot
import kcorrections as k
from kcorrections import DESI_KCorrection
import numpy as np
from scipy import stats
import astropy.units as u
import fitsio
from astropy.table import join,Table,Column,vstack
from astropy.coordinates import SkyCoord
from rootfinders import root_itp,root_sec,root_itp2
from cosmology import cosmo
from astropy.io import fits
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator,SmoothBivariateSpline, BSpline, interp1d
from scipy.optimize import brentq
from scipy.special import logsumexp, logit, erf, expit
from collections import defaultdict
from desiutil.plots import prepare_data, init_sky, plot_grid_map, plot_healpix_map, plot_sky_circles, plot_sky_binned



import warnings
warnings.filterwarnings('ignore', module='astropy.io.fits')





    
#Define Sample selection cuts and their display styles
#and other "global" variables so they can be defined in any routine
def selection(reg):
    """sets up the selection cuts for each region so that a consistent set can be used everywhere"""
    f_ran=1.0 #random sampling fraction
    Qevol=0.78 #0.78 #Assumed luminosity evolution parameter
    Qr=Qevol #These are identical and throwback to one we assumed it was the same in all bands
    Qg=0.91 #These are the values found and listed in the paper
    Qz=0.45
    Qw1=0.70    #Normal Bright limit 12 !!!!
    area_N_Y1=2393.4228/(4*np.pi*(180.0/np.pi)**2)
    area_S_Y1=5358.2728/(4*np.pi*(180.0/np.pi)**2)
    area_N_Y3=3827.50/(4*np.pi*(180.0/np.pi)**2) #from assuming 2500 randoms/sqdeg in catalog 0 
    area_S_Y3=8527.58/(4*np.pi*(180.0/np.pi)**2)
    South={'zmin': 0.01, 'zmax': 0.6, 'bright': 0.0, 'faint': 19.5, 'faint_FAINT': 20.175,\
          'area': area_S_Y3, 'col': 'red' , 'style': 'solid', 'f_ran': f_ran,\
          'Qevol': Qevol, 'Qg': Qg, 'Qr': Qr, 'Qz': Qz, 'Qw1': Qw1}
    North={'zmin': 0.01, 'zmax': 0.6, 'bright': 0.0, 'faint': 19.54,  'faint_FAINT': 20.22,\
          'area': area_N_Y3, 'col': 'blue', 'style': 'dashed', 'f_ran': f_ran,\
          'Qevol': Qevol, 'Qg': Qg, 'Qr': Qr, 'Qz': Qz, 'Qw1': Qw1}
    if (reg=='N'):
        x=North
    elif (reg=='S'):
        x=South
    else:
        print('Selection(region): unknown region')  
    x['fsky'] = x['area']  # alias for backwards compatibility
    return x


#Define the fiducial LF parameters so they only need to be set in one place
def fiducial(band):
    """sets up fiducial LF parameters in each band with the values from Sam's table"""
    gband ={'phi_star': 10.0**(-1.91), 'alpha': -1.26, 'mstar': -19.98}
    rband ={'phi_star': 10.0**(-2.06), 'alpha': -1.28, 'mstar': -20.97}
    zband ={'phi_star': 10.0**(-2.15), 'alpha': -1.28, 'mstar': -21.88}
    w1band={'phi_star': 10.0**(-2.13), 'alpha': -1.20, 'mstar': -21.78}
    match band:
        case 'r':
            x = rband
        case 'g':
            x = gband
        case 'z':
            x = zband
        case 'w1':
            x = w1band
        case _:
            print("fiducial(): invalid band name.")
    return x

def CheckParametersMatch():
    """Check the parameters stored in the meta data match those being used in this analysis."""
    #Check the selection parameter in S and N regions
    Sel=selection('S')
    assert dat.meta['FAINT_S'] == Sel['faint'], f"Faint limits do not match: {dat.meta['FAINT_S']} != {Sel['faint']}"
    assert dat.meta['BRIGHT_S'] == Sel['bright'], f"Bright limits do not match: {dat.meta['BRIGHT_S']} != {Sel['bright']}"
    assert dat.meta['ZMAX_S'] == Sel['zmax'], f"Zmax do not match: {dat.meta['ZMAX_S']} != {Sel['zmax']}"
    assert dat.meta['ZMIN_S'] == Sel['zmin'], f"Zmin do not match: {dat.meta['ZMIN_S']} != {Sel['zmin']}"
    assert dat.meta['QEVOL_S'] == Sel['Qevol'], f"Qevol do not match: {dat.meta['QEVOL_S']} != {Sel['Qevol']}"
    assert dat.meta['QG_S'] == Sel['Qg'], f"Qg do not match: {dat.meta['QG_S']} != {Sel['Qg']}"
    assert dat.meta['QR_S'] == Sel['Qr'], f"Qr do not match: {dat.meta['QR_S']} != {Sel['Qr']}"
    assert dat.meta['QZ_S'] == Sel['Qz'], f"Qz do not match: {dat.meta['QZ_S']} != {Sel['Qz']}"
    assert dat.meta['QW1_S'] == Sel['Qw1'], f"Qw1 do not match: {dat.meta['QW1_S']} != {Sel['Qw1']}"
    assert dat.meta['AREA_S'] == Sel['area'], f"Areas do not match: {dat.meta['AREA_S']} != {Sel['area']}"
    assert dat.meta['F_RAN_S'] == Sel['f_ran'], f"f_ran do not match: {dat.meta['F_RAN_S']} != {Sel['f_ran']}"
    assert dat.meta['COL_S'] == Sel['col'], f"Colours do not match: {dat.meta['COL_S']} != {Sel['col']}"
    assert dat.meta['STYLE_S'] == Sel['style'], f"Styles do not match: {dat.meta['STYLE_S']} != {Sel['style']}"
    Sel=selection('N')
    assert dat.meta['FAINT_N'] == Sel['faint'], f"Faint limits do not match: {dat.meta['FAINT_N']} != {Sel['faint']}"
    assert dat.meta['BRIGHT_N'] == Sel['bright'], f"Bright limits do not match: {dat.meta['BRIGHT_N']} != {Sel['bright']}"
    assert dat.meta['ZMAX_N'] == Sel['zmax'], f"Zmax do not match: {dat.meta['ZMAX_N']} != {Sel['zmax']}"
    assert dat.meta['ZMIN_N'] == Sel['zmin'], f"Zmin do not match: {dat.meta['ZMIN_N']} != {Sel['zmin']}"
    assert dat.meta['QEVOL_N'] == Sel['Qevol'], f"Qevol do not match: {dat.meta['QEVOL_N']} != {Sel['Qevol']}"
    assert dat.meta['QG_N'] == Sel['Qg'], f"Qg do not match: {dat.meta['QG_N']} != {Sel['Qg']}"
    assert dat.meta['QR_N'] == Sel['Qr'], f"Qr do not match: {dat.meta['QR_N']} != {Sel['Qr']}"
    assert dat.meta['QZ_N'] == Sel['Qz'], f"Qz do not match: {dat.meta['QZ_N']} != {Sel['Qz']}"
    assert dat.meta['QW1_N'] == Sel['Qw1'], f"Qw1 do not match: {dat.meta['QW1_N']} != {Sel['Qw1']}"
    assert dat.meta['AREA_N'] == Sel['area'], f"Areas do not match: {dat.meta['AREA_N']} != {Sel['area']}"
    assert dat.meta['F_RAN_N'] == Sel['f_ran'], f"f_ran do not match: {dat.meta['F_RAN_N']} != {Sel['f_ran']}"
    assert dat.meta['COL_N'] == Sel['col'], f"Colours do not match: {dat.meta['COL_N']} != {Sel['col']}"
    assert dat.meta['STYLE_N'] == Sel['style'], f"Styles do not match: {dat.meta['STYLE_N']} != {Sel['style']}"
    
    # Check cosmology used matches with that used to create the catalogue
    assert UseCosmicRedshift == ca.cosmo.Om0, f"Omega_0 does not match: {dat.meta['OM0']} != {ca.cosmo.Om0}"
    assert dat.meta['H0'] == ca.cosmo.H0.value, f"H_0 does not match: {dat.meta['H0']} != {ca.cosmo.H0.value}"
    assert dat.meta['TCMB0'] == ca.cosmo.Tcmb0.value, f"Omega_0 does not match: {dat.meta['OM0']} != {ca.cosmo.Tcmb0.value}"

    # If set give reminders of what other options were selected when creating this catalogue
    if "PMATCH" in dat.meta:
        if (dat.meta["PMATCH"]): print('In this catalogue, the absolute magnitude distribution of South was forced to agree with North.')
    if "ZFLOW" in dat.meta:
        if (dat.meta["ZFLOW"]): print('In this catalogue, CMB redshifts corrected for local peculiar velocities were used to compute distances and evolution.')
    
        
    
# load in chosen columns from random catalogues
def Y3load_catalogues(fpath,columns=None):
    """Load the Y3 LSS catalogue"""
    # to get orginal behaviour set columns=None
    if (columns == None):
        dat = Table.read(fpath)
    else:    
        dat = Table.read(fpath)[columns]
        
    # Rename column PHOTSYS which is N/S to the "reg" column this code uses
    dat.rename_column('PHOTSYS', 'reg')

    # If requeseted Place holders for addtional quantitites that will be calculated 
    if (columns== None): 
        dat.add_column(Column(name='REST_GMR_0P1', data=np.zeros(dat['RA'].size)))  #place holder into which to load colours
        dat.add_column(Column(name='ijack', data=np.zeros(dat['RA'].size, dtype=int)))
        #If requested apparent magnitudes avoiding infinities where fluxes are 0 or negative
        dat.add_column(Column(name='gmag', data=22.5-2.5*np.log10(np.clip(dat['flux_g_dered'],1.0e-10,None)) ))
        dat.add_column(Column(name='rmag', data=22.5-2.5*np.log10(dat['flux_r_dered']) ))
        dat.add_column(Column(name='zmag', data=22.5-2.5*np.log10(np.clip(dat['flux_z_dered'],1.0e-10,None)) ))
        dat.add_column(Column(name='w1mag', data=22.5-2.5*np.log10(np.clip(dat['flux_w1_dered'],1.0e-10,None)) ))
        #and Observerframe colour 
        dat.add_column(Column(name='gmr_obs', data=dat['gmag']-dat['rmag']))


    return dat


def  load_full_catalogue_subsets(fullfile):
    """Read the full catalogue and extract the good and observed subsets"""    
    zmin = 0.0  # Should be the minimum redshift cut used in making the clustering catalogue and should probably be set to exlcude stars i.e. 0.00125 or so
    #pre-select which columns I want to read to reduce memory usage.
    cols = ['TARGETID','MORPHTYPE','EBV','PSFDEPTH_R','GALDEPTH_R','MW_TRANSMISSION_R','SHAPE_R','FLUX_R','FIBERFLUX_R','TSNR2_BGS','ZWARN','Z_not4clus','GOODHARDLOC','DELTACHI2','PHOTSYS']
    fullarray = fitsio.read(fullfile, columns=cols)
    full= Table(fullarray)
    del fullarray
    #full = Table.read(fullfile, include_names=cols)
    
    # Compute magnitudes and fibre magnitudes and add to the full table
    full.add_column(Column(name='rmag', data=22.5-2.5*np.log10(full['FLUX_R']/full['MW_TRANSMISSION_R']) ))
    full.add_column(Column(name='fib_rmag', data=22.5-2.5*np.log10(full['FIBERFLUX_R']/full['MW_TRANSMISSION_R']) ))
    print('Size of Full catalogue',full['rmag'].size)

    #Throw away objects with fibre mag>23 as they should not be in BGS but this because the photometry changed and we should keep them
    #full = full[(full['fib_rmag']<23.0)] 
    #print('size of Full catalogue if limited to r_fib<23 cut',full['rmag'].size)
    print('Faintest Fibre mag:',np.amax(full['fib_rmag']),'NB BGS was limited to r_fib=23 in an earlier version of the photometry')


    #The observed subset is defined by those reachable by a fibre (ZWARN not Nan) that isn't broken (ZWARN=999999) that achieves a GOODHARDLOC and is predicted to yield decent SNR
    mask =  (full['TSNR2_BGS']>1000.0)  & (full['ZWARN']*0 == 0) &  (full['GOODHARDLOC'] == 1) #& (full['ZWARN'] != 999999)
    #From the observed subset we ideally want to remove all stars but settle for removing just the spectroscopically confirmed stars
    mask = ~mask  | (full['Z_not4clus']<zmin) #true for all the unobserved (~mask) and all the observed that are stars (z<zmin)
    mask = ~mask  # now false for the above, i.e. true for all observed that aren't spectroscopically confirmed to be z<zmin (stars)
    observed=full[mask].copy()
    #The subset of galaxies with good redshift have no ZWARN have large DELTACHI2 and are above zmin (i.e. not stars)
    mask_zgood =(observed['DELTACHI2'] > 40) & (observed['ZWARN'] == 0) & (observed['Z_not4clus']>zmin)
    zgood=observed[mask_zgood].copy()
    
    #zgood.info('stats')
    print('number of objects in the observed subset',  observed['TARGETID'].size)
    print('number of objects in the good redshift subset',zgood['TARGETID'].size)
    #observed.info('stats')
    print('Faintest Observed Fibre mag:',np.amax(observed['fib_rmag']))
    
    
    return zgood, observed, full


def load_catalogues(fpathN,fpathS):
    """Load earlier LSS catalogues that were split N and """
    datS = Table.read(fpathS)
    datS.add_column(Column(name='reg', data=["S" for x in range(datS['Z'].size)]))
    datN = Table.read(fpathN)
    datN.add_column(Column(name='reg', data=["N" for x in range(datN['Z'].size)]))

    #Combine into a single table with the two parts flagged by the value in 
    #the reg column and delete the original tables
    dat=vstack(([datS, datN]), join_type='exact', metadata_conflicts='warn')
    del datS,datN

    #remove z_ref=0.0 columns to avoid mis-use
    dat.remove_column('ABSMAG_RP0')
    dat.remove_column('REST_GMR_0P0')
    dat['REST_GMR_0P1']=0.0


    # Add derived columns

    #Apparent magnitudes
    dat.add_column(Column(name='gmag', data=22.5-2.5*np.log10(dat['flux_g_dered']) ))
    dat.add_column(Column(name='rmag', data=22.5-2.5*np.log10(dat['flux_r_dered']) ))
    dat.add_column(Column(name='zmag',\
                data=22.5-2.5*np.log10(np.clip(dat['flux_z_dered'],1.0e-10,None)) ))

    #Observerframe colour
    dat.add_column(Column(name='gmr_obs', data=dat['gmag']-dat['rmag']))
#    dat.add_column(Column(name='OBS_GMR', data=dat['gmag']-dat['rmag']))

    return dat


def load_catalogue(fpath):
    """load older LSS catalogu"""
    dat = Table.read(fpath)
    dat.add_column(Column(name='reg', data=dat['PHOTSYS'] ))
    # dummy arrays in which to later store the correct quantities
    dat.add_column(Column(name='REST_GMR_0P1', data=dat['flux_g_dered'] ))
    dat.add_column(Column(name='REST_GMR_0P0', data=dat['flux_g_dered'] ))
    dat.add_column(Column(name='ABSMAG_RP1', data=dat['flux_g_dered'] ))
    dat.add_column(Column(name='ABSMAG_RP0', data=dat['flux_g_dered'] ))


    
    dat.info('stats')
    # Add derived columns

    #Apparent magnitudes
    dat.add_column(Column(name='gmag',\
                data=22.5-2.5*np.log10(np.clip(dat['flux_g_dered'],1.0e-10,None)) ))
    dat.add_column(Column(name='rmag',\
                data=22.5-2.5*np.log10(np.clip(dat['flux_r_dered'],1.0e-10,None)) ))
    dat.add_column(Column(name='zmag',\
                data=22.5-2.5*np.log10(np.clip(dat['flux_z_dered'],1.0e-10,None)) ))

    #Observerframe colour
    dat.add_column(Column(name='gmr_obs', data=np.clip((dat['gmag']-dat['rmag']),None,3.76)))
    dat.add_column(Column(name='OBS_GMR', data=np.clip((dat['gmag']-dat['rmag']),None,3.76)))

    return dat


# Code to return fraction of Petrosian flux as a function of nsersic byt look up from tabulated values
def Petro_frac(nsersic):
    n_sersic=np.asarray([0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,\
                         1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,2.6,2.7,\
                        2.8,2.9,3.0,3.1,3.2,3.3,3.4,3.5,3.6,3.7,3.8,3.9,4.0,4.1,4.2,4.3,\
                         4.4,4.5,4.6,4.7,4.8,4.9,5.0,5.1,5.2,5.3,5.4,5.5,5.6,5.7,5.8,5.9,6.0])
    frac_sersic=np.asarray([1.0,1.0,1.0,1.0,1.0,0.999,0.998,0.996,0.994,0.991,0.988,0.984,0.979,\
                        0.975,0.970,0.965,0.959,0.954,0.948,0.942,0.936,0.930,0.924,0.918,0.912,0.906,0.900,0.894,\
                            0.888,0.882,0.876,0.870,0.864,0.858,0.852,0.846,0.840,0.834,0.829,0.823,0.817,0.811,\
                            0.806,0.800,0.795,0.789,0.784,0.778,0.773,0.767,0.762,0.757,0.752,0.747,0.741,0.736,0.731,0.726,0.721])
    frac=np.interp(nsersic,n_sersic,frac_sersic)
    return  frac


# Flag each galaxy by which redshift bin it is in, whether it forms part of the corresponding volumne limited sample and
# whether it is the portion that is complete for all colours and  record for it the volume of that redshift bin
# i.e. defines dat['izbin'], dat['invollim'] and dat['vollim']
# also returns absolute magnitude completeness bounds for each slice in each region 
def redshiftslices(dat,zbin_edges,regions,plotfrac=0.2):
    """Flag galaxies by redshift slice, flag as whether in volume limited subset etc"""
    nzslices=zbin_edges.size-1 # number of redshift slices
    # record which bin each galaxy falls in
    dat['izbin']= np.searchsorted(zbin_edges,dat['Z'],side='right')-1
    # For each galaxy flag as invollim if it meets the selection cuts througout the volume
    dat['invollim']= (dat['zmax']>=zbin_edges[dat['izbin']+1]) & (dat['zmin']<=zbin_edges[dat['izbin']])
    # For each galaxy compute the volume of the volume limited sample it is in (N and S have to be done separately as areas differ)
    dat['vollim']=np.zeros(len(dat)) #initialize
    dat['compl'] = Column([False] * len(dat), dtype=bool) #initialize
    for reg in regions:
        Sel=selection(reg)
        regmask=(dat['reg']==reg)
        dat['vollim'][regmask]=Sel['area']*(4.0*np.pi/3.0)*( (cosmo.comoving_distance(zbin_edges[dat['izbin'][regmask]+1]).value)**3 - (cosmo.comoving_distance(zbin_edges[dat['izbin'][regmask]]).value)**3 )

    #Compute the bounding bright and faint absolute magnitude limits in each slice  (colour dependent when using colour dependent k-correction)
    #Place holders for magnitude bounds
    bright_bound_red=np.zeros((2,nzslices))
    bright_bound_blue=np.zeros((2,nzslices))
    bright_bound=np.zeros((2,nzslices))
    faint_bound_red=np.zeros((2,nzslices))
    faint_bound_blue=np.zeros((2,nzslices))
    faint_bound=np.zeros((2,nzslices))
    ireg=-1
    for reg in regions:
        ireg += 1
        Sel=selection(reg) # import selection cuts
        print('ireg',ireg,reg)
        # limiting blue and red colours to use extreme k-corrections when computing completeness bounds
        GMR_blue=0.0*np.ones(nzslices)   
        GMR_red=1.1*np.ones(nzslices)
        kcorr_r  = DESI_KCorrection(band='R', file='jmext', photsys=reg) # Set up k-correction for this photometric region
        
        bright_bound_red[ireg,:]= k.ABSMAG(Sel['bright'],zbin_edges[:-1],GMR_red,kcorr_r,Sel['Qevol']) #bright limit set by low redshift edge of the slice
        faint_bound_red[ireg,:]=  k.ABSMAG(Sel['faint'],zbin_edges[1:],GMR_red,kcorr_r,Sel['Qevol'])   #faint limit set by high redshift edge of the slice
        bright_bound_blue[ireg,:]= k.ABSMAG(Sel['bright'],zbin_edges[:-1],GMR_blue,kcorr_r,Sel['Qevol']) #bright limit set by low redshift edge of the slice
        faint_bound_blue[ireg,:]=  k.ABSMAG(Sel['faint'],zbin_edges[1:],GMR_blue,kcorr_r,Sel['Qevol'])   #faint limit set by high redshift edge of the slice
        faint_bound[ireg,:]=np.minimum(faint_bound_red[ireg,:],faint_bound_blue[ireg,:]) #store the most restrictive of the two
        bright_bound[ireg,:]=np.maximum(bright_bound_red[ireg,:],bright_bound_blue[ireg,:])#store the most restrictive of the two
        #print('bright_bound_red',bright_bound_red[ireg,:])
        #print('bright_bound_blue',bright_bound_blue[ireg,:])
        #print('bright_bound',bright_bound[ireg,:])
        #print('faint_bound_red',faint_bound_red[ireg,:])
        #print('faint_bound_blue',faint_bound_blue[ireg,:])
        #print('faint_bound',faint_bound[ireg,:])
        # loop over the redshift bins and plot the limits on each bin as horizontal line segments
        for i in range(nzslices): 
            span =np.array([zbin_edges[i],zbin_edges[i+1]])
            top =faint_bound_red[ireg,i]+0.0*span
            plt.plot(span,top,color='red', linestyle=Sel['style'],linewidth=2.0)
            bottom =bright_bound_red[ireg,i]+0.0*span
            plt.plot(span,bottom,color='red', linestyle=Sel['style'],linewidth=2.0)
            span =np.array([zbin_edges[i],zbin_edges[i+1]])
            top =faint_bound_blue[ireg,i]+0.0*span
            plt.plot(span,top,color='blue', linestyle=Sel['style'],linewidth=2.0)
            bottom =bright_bound_blue[ireg,i]+0.0*span
            plt.plot(span,bottom,color='blue', linestyle=Sel['style'],linewidth=2.0)
        regmask=(dat['reg']==reg)
        # define a completeness flag if within the most restrictive magnitude bounds for this region
        dat['compl'][regmask]= (dat['ABSMAG_RP1'][regmask]<faint_bound[ireg,dat['izbin']][regmask]) & (dat['ABSMAG_RP1'][regmask]>bright_bound[ireg,dat['izbin']][regmask])
        #print('dat[compl]',dat['compl'])
    
        # plot a random sample colour coded by bin for this region
        rmask = (np.random.rand(dat['Z'].size)<plotfrac) & regmask
        vlmask = dat['invollim'] & regmask
        vlrmask=rmask & dat['invollim'] & regmask
        complmask=dat['compl'] & regmask
        #loop over the redshift bins
        for jzbin in range(0,nzslices):  
            print('Number in volume limited sample:',jzbin,' with limits:',zbin_edges[jzbin],'<z<',zbin_edges[jzbin+1],'N=',((dat['izbin']==jzbin) & vlmask).sum())
        plt.scatter(dat['Z'][rmask],dat['ABSMAG_RP1'][rmask],marker=',',lw=0,s=0.1,c=10-dat['izbin'][rmask],cmap='inferno',label=reg)
        plt.scatter(dat['Z'][vlrmask],dat['ABSMAG_RP1'][vlrmask],marker=',',lw=0,s=0.1,c=dat['izbin'][vlrmask],cmap='jet')
        plt.xlim(0.0,0.6)
        plt.xlabel(r'$z$')
        plt.ylabel(r'$M_r$')
        plt.legend(loc='upper right')
        plt.show()

    
    ireg =-1
    for reg in regions:
         ireg+=1
         Sel=selection(reg) # import selection cuts
         # loop over the redshift bins and plot the limits on each bin as horizontal line segments
         for i in range(nzslices): 
            span =np.array([zbin_edges[i],zbin_edges[i+1]])
            top =faint_bound[ireg,i]+0.0*span
            plt.plot(span,top,color='red', linestyle=Sel['style'],linewidth=2.0,label='Faint limit')
            bottom =bright_bound[ireg,i]+0.0*span
            plt.plot(span,bottom,color='red', linestyle=Sel['style'],linewidth=2.0,label='Bright limit')
         # plot volume limited samples and colour complete samples for this region
         plt.scatter(dat['Z'][vlmask],dat['ABSMAG_RP1'][vlmask],marker=',',lw=0,s=1,c=dat['izbin'][vlmask],cmap='jet',label=reg)
         plt.scatter(dat['Z'][complmask],dat['ABSMAG_RP1'][complmask],marker=',',lw=0,s=1,c=dat['izbin'][complmask],cmap='inferno')
         plt.xlim(0.0,0.6)
         plt.xlabel('$z$')
         plt.ylabel('$M_r$')
         #plt.legend()
         plt.show()
    # plot histogram of the number of objects in each bin overall and in volume limited subset
    plt.hist(dat['Z'],bins=zbin_edges,label='All',alpha=0.5)
    plt.hist(dat['Z'][vlmask],bins=zbin_edges,label='Volume limited',alpha=0.5)
    plt.hist(dat['Z'][complmask],bins=zbin_edges,label='Complete over colour',alpha=0.5)
    plt.xlim(0.0,0.6)
    plt.xlabel('$z$')
    plt.legend()
    plt.show()
    return faint_bound,bright_bound


def solve_jackknife_nonsq(data, ndiv_ra=4, ndiv_dec=5, offset=275):
    """
    Find the boundaries to split up data into jackknife areas based on (ra, dec) in (ndiv_ra x ndiv_dec) chunks.
    The offset allows the RA edge of the first bin to be chosen. (should be run on the random catalogue)
    """
    
    print('length of data table:',len(data))        
    njack         = ndiv_ra * ndiv_dec
    #jk_volfrac    = (njack - 1.) / njack 

    dpercentile_ra   = 100. / ndiv_ra
    dpercentile_dec  = 100. / ndiv_dec

    percentiles_ra   = np.arange(dpercentile_ra, 100. + dpercentile_ra, dpercentile_ra)
    percentiles_dec   = np.arange(dpercentile_dec, 100. + dpercentile_dec, dpercentile_dec)
    #print('RA percentiles:',percentiles_ra)
    #print('dec percentiles:', percentiles_dec)
    
    
    # Set up a astropy table to store the RA and Dec values of the boundaries initialised to zero
    limits        = Table()
    limits['ralow'] = np.zeros(njack)
    limits['rahigh'] = np.zeros(njack)
    limits['declow'] = np.zeros(njack)
    limits['dechigh'] = np.zeros(njack)

    jk = 0
    # create a temporary version of the RA angle shifted by the selected offset modulo 360 degrees
    RA_JK = (data['RA'] + offset) % 360

    for ra_per in percentiles_ra:
        #Find the next RA band
        # Given a vector V of length N, the q-th percentile of V is the q-th ranked value in a sorted copy of V. 
        # https://docs.scipy.org/doc/numpy-1.9.2/reference/generated/numpy.percentile.html
        ra_per=np.minimum(99.999999,ra_per)  #avoid >100 by rounding error
        #print('ra_per',ra_per,ra_per - dpercentile_ra)
        rahigh    = np.percentile(RA_JK, ra_per)
        ralow     = np.percentile(RA_JK, ra_per - dpercentile_ra)

        #print('processing RA band:')
        #print('{:.6f}\t{:.6f}'.format(ralow, rahigh))

        for dec_per in percentiles_dec:
            #define mask to select data in this RA band
            isin    = (RA_JK >= ralow) & (RA_JK <= rahigh)
            dec_per=np.minimum(99.999999,dec_per)  #avoid >100 by rounding error

            # find the next dec band
            #print('dec_per',dec_per,dec_per - dpercentile_dec)
            dechigh = np.percentile(data[f'DEC'][isin], dec_per)
            declow  = np.percentile(data[f'DEC'][isin], dec_per - dpercentile_dec)

            #print('processing dec band:')
            #print(r'\t{:.6f}\t{:.6f}'.format(declow, dechigh))

            #store the limits of this band in the limits table 
            limits['ralow'][jk]   = ralow
            limits['rahigh'][jk]  = rahigh
            limits['declow'][jk]  = declow
            limits['dechigh'][jk] = dechigh
            
            # move onto the next region
            jk     += 1

    # before returning remove the offset applied to the RA values
    # create a version of the RA angle shifted by the selected offset modulo 360 degrees
    limits['ralow'] = (limits['ralow'] - offset) % 360
    limits['rahigh'] = (limits['rahigh'] - offset) % 360
    del RA_JK

    return  njack, limits
###########################################################################################################################
#  Set jackknife indices for the objects in data[regmask]
def set_jackknife(dat, regmask, limits, noffset, njack, verbose=False):
  """Assign each object to jackknife regions (previously set up by solve_jackknife_nonsq())"""
  # initialise min and max assigned per region   
  min_assigned=100000000
  max_assigned=0  
    
  for ijack in range(0, njack ):  
         # mask to select data in the ijack'th jackknife region
         if (limits['ralow'][ijack]<limits['rahigh'][ijack]): #if window does not straddle the 0/360 deg boundary as a result of applying the offset then the mask is simple
            injack = regmask & (dat['RA']>= limits['ralow'][ijack]) & (dat['RA']<= limits['rahigh'][ijack]) & (dat['DEC']>= limits['declow'][ijack]) & (dat['DEC']<= limits['dechigh'][ijack])
         else:  # otherwise we have to use this more complicated version
              injack = regmask & (((dat['RA']>= 0.0 ) & (dat['RA']<= limits['rahigh'][ijack])) | ((dat['RA']>=  limits['ralow'][ijack]) & (dat['RA']<=360.0))) & (dat['DEC']>= limits['declow'][ijack]) & (dat['DEC']<= limits['dechigh'][ijack])
         min_assigned=np.minimum(min_assigned,np.count_nonzero(injack))  
         max_assigned=np.maximum(max_assigned,np.count_nonzero(injack))   
         if (verbose): print('assigning',np.count_nonzero(injack),'objects to jackknife region',ijack+noffset)
         dat['ijack'][injack]=ijack+noffset
  print('The number of objects assigned in each region falls in the range:',min_assigned,' to ',max_assigned)
      
  #   The above ought to assign all objects to a jackknife region but rounding errors mean some escape. 
  #  The following code assigns any escapees to the nearest jackknife region by expanding each region by an amount eps.  
  num_missed=  np.count_nonzero(dat['ijack'][regmask]==-999) 
  eps=0.05
  iter=0  
  while (num_missed>0 & iter<5):
        eps=eps*2.0
        print('Attempting to assign the remaining unassigned  ',num_missed,' objects by expanding jackknife regions by ',eps,' degrees')
        mask= regmask & (dat['ijack']==-999) # just the objects in this region that have not been assigned
        for ijack in range(0, njack ):
          # mask to select data in the ijack'th jackknife region
          if (limits['ralow'][ijack]<limits['rahigh'][ijack]): #if window does not straddle the 0/360 deg boundary as a result of applying the offset then the mask is simple
            injack = mask & (dat['RA']>= limits['ralow'][ijack]-eps) & (dat['RA']<= limits['rahigh'][ijack]+eps) & (dat['DEC']>= limits['declow'][ijack]-eps) & (dat['DEC']<= limits['dechigh'][ijack]+eps)
          else:  # otherwise we have to use this more complicated version
            injack = mask & (((dat['RA']>= 0.0 ) & (dat['RA']<= limits['rahigh'][ijack]+eps)) | ((dat['RA']>=  limits['ralow'][ijack]-eps) & (dat['RA']<=360.0))) & (dat['DEC']>= limits['declow'][ijack]-eps) & (dat['DEC']<= limits['dechigh'][ijack]+eps)
          if(np.count_nonzero(injack)>0):
            print('reassigning',np.count_nonzero(injack),'additional objects to jackknife region',ijack+noffset)
            dat['ijack'][injack]=ijack+noffset
        iter += 1
        num_missed=  np.count_nonzero(dat['ijack'][regmask]==-999) 
      
  # report if still some unassigned 
  if ( num_missed>0): print('There are still ',np.num_missed,'unassigned objects in this region')          
  return

##########################################################################################################################
def z_tozLG(dat):
    """Transform redshift from Heliocentric to Local Group velocity frame.
    Tested on data in GAMA catalogue https://www.gama-survey.org/dr4/schema/table.php?id=488
    """
    
    #Velocity of the sun baryocentre in the Local Group Frame
    v_LG=316.0 # km/s  NED and AJ 111, 794, 1996
    RA_LG=np.deg2rad(325.371)  # l=93deg b=-4deg also from NED converted to RA,DEC by NED and to radians here
    DEC_LG=np.deg2rad(47.527)  
    #Projection of this velocity along object RA and dec. Note objects RA and dec in degrees but LG already converted to radians
    v_proj=v_LG*(np.sin(np.deg2rad(dat['DEC']))*np.sin(DEC_LG)+np.cos(np.deg2rad(dat['DEC']))*np.cos(DEC_LG)*np.cos(np.deg2rad(dat['RA'])-RA_LG))
    #Compute redshift in the LG frame assuming input redshift is Heliocentric
    dat.add_column(Column(name='ZLG', data= (1.0+dat['Z'])*(1.0+v_proj/(299792.458))-1.0 ))
    return

def z_tozCMB(dat, CosmicFlowCorrect=True):
    """Transform redshift from Heliocentric to CMB velocity frame with or without correction for cosmic flows
    """
    #Velocity of the sun baryocentre in the CMB frame
    v_CMB=368.0 # km/s  NED and AJ 111, 794, 1996
    RA_CMB=np.deg2rad(167.8455)  # l=263.85deg b=48.25deg also from NED converted to RA,DEC by astro-py
    DEC_CMB=np.deg2rad(-6.8825)  
    #Speed of light
    c_light=299792.458 # km/s
    #Projection of this velocity along object RA and dec. Note objects RA and dec in degrees but CMB already converted to radians
    v_proj=v_CMB*(np.sin(np.deg2rad(dat['DEC']))*np.sin(DEC_CMB)+np.cos(np.deg2rad(dat['DEC']))*np.cos(DEC_CMB)*np.cos(np.deg2rad(dat['RA'])-RA_CMB))
    #Compute redshift in the CMB frame assuming input redshift is Heliocentric
    dat.add_column(Column(name='ZCMB', data= (1.0+dat['Z'])*(1.0+v_proj/(299792.458))-1.0 ))
    if CosmicFlowCorrect:   # see https://projets.ip2i.in2p3.fr/cosmicflows/
        #Also compute the CMB frame redshift after correcting for peculiar velocity using Cosmic Flows 4
        dcut=500.0  # Only correct below 500 Mpc/h 
        dsigma=5.0  # and taper to zero to remove sharp edge that will stop convergence 
        nsig=4.0
        mask=(dat['Z']*c_light/100.0<dcut)     
        zcfc=dat['ZCMB'][mask] #initial guess
        zcfc_p=np.zeros(zcfc.shape) # just set up array, values don't matter
        
        rmask = np.ones(zcfc.shape, dtype=bool) #initial to true which redshifts will be iterated
        n=rmask.sum() #number we still have to correct
        i=0
        print('Iterating to get flow corrected redshifts')
        while ((n > 0)):
            i+=1 #increment iteration counter
            print('iteration ',i,' still to converge ',n)
            distance=c_light*zcfc[rmask]/100.0   #low redshift distance ignoring peculiar velocity (seems to be what CF4 call distance)
            vflow,sgpos=v_flow(dat['RA'][mask][rmask],dat['DEC'][mask][rmask],distance)
            vradial= (sgpos[0,:]*vflow[0,:] +sgpos[1,:]*vflow[1,:]+ sgpos[2,:]*vflow[2,:])/np.sqrt(sgpos[0,:]**2 +sgpos[1,:]**2+ sgpos[2,:]**2)
            tmask=(dcut-distance<nsig*dsigma)
            vradial[tmask]=vradial[tmask]*np.exp(-((nsig*dsigma-dcut+distance[tmask])/dsigma)**2) # apply taper
            zcfc_p[rmask]=(1.0+dat['ZCMB'][mask][rmask])*(1.0-vradial/c_light)-1.0
            rmask_new = (np.abs(zcfc-zcfc_p)>0.0001*np.abs(zcfc)) #This updates the mask to use on the next iteration
            zcfc[rmask]=zcfc_p[rmask]  # update all those we recomputed on this iteration     
            rmask=rmask_new
            n=rmask.sum()
        if (n==0): print("All flow corrected redshifts have converged.")    
        #Once iterated to stable values add this as a column in the data table
        dat.add_column(Column(name='Zcos', data= dat['ZCMB'])) #values before correction to initialise the whole column
        dat['Zcos'][mask]=zcfc  # replace by flow corrected redshift for the nearby subset               
    del v_proj,distance,vradial,zcfc,zcfc_p,mask,rmask,rmask_new,tmask  #clean up                   
    return

def v_flow(ra,dec,distance):
    """Returns the supergalactic VSGX,VSGXY,VSGZ [km/s] at the nearest grid point in the Cosmic Flows 4 grided velocity field
       Based on data files that can be found at https://projets.ip2i.in2p3.fr/cosmicflows/.
       The code was tested to reproduce the bulk flows reported in Table 1 of https://arxiv.org/pdf/2211.16390
       and to reproduce the redshifts of the Coma and Virgo clusters.
    """
  
    # ra [deg], dec [deg], distance [Mpc/h] converted to supergalactic (l,b)
    GC = SkyCoord(ra=ra,dec=dec, distance=distance, frame='fk5',equinox='J2000.000', unit=(u.deg,u.deg))
    sgl = GC.supergalactic.sgl
    sgb = GC.supergalactic.sgb
                    
    # Now further convert Supergalactic coordinates, SGX,SGY,SGZ
    SGC =SkyCoord(sgl=sgl, sgb=sgb, distance=distance, frame='supergalactic', unit=(u.deg, u.deg))
    sgx = SGC.cartesian.x.value  # .value extracts the numerical value from the Quantity
    sgy = SGC.cartesian.y.value
    sgz = SGC.cartesian.z.value
                
    # Load the CF4gp velocity FITS
    hdul = fits.open("CF4gp_new_64-z008_velocity.fits") # from https://projets.ip2i.in2p3.fr/cosmicflows/
    data = hdul[0].data.astype(float)   # shape = (3, 64, 64, 64)
    data=data*52.0 #factor documentation says should be included!
    coords=np.linspace(-500.0*(1.0-1.0/64.0),500.0*(1.0-1.0/64.0),64) #grid cell centres


    # Build interpolators
    vsgx=data[0]
    vx_interp = RegularGridInterpolator((coords, coords, coords), vsgx,
                                    bounds_error=False, fill_value=0.)
    vsgy=data[1]
    vy_interp = RegularGridInterpolator((coords, coords, coords), vsgy,
                                    bounds_error=False, fill_value=0.)
    vsgz=data[2]
    vz_interp = RegularGridInterpolator((coords, coords, coords), vsgz,
                                    bounds_error=False, fill_value=0.)

    
    pts = np.column_stack((sgx, sgy, sgz))


    return np.asarray([vx_interp(pts), vy_interp(pts), vz_interp(pts)]),np.asarray([sgx,sgy,sgz]) # return velocity components at grid points and supergalactic sgx,sgy,sgz



    



# Function that defines the absolute magnitude that corresponds to the faint apparent magnitude limit of the survey (here the default is 19.5 but can be changed)
# given the colour and redshift of the galaxy
def Mr_limit(z, rest_GMR, kcorr_r, mlim=19.5, Qevol=0.78):
    """
    Example: DESI BGS absolute magnitude limit
    including colour-dependent K-correction and single e-correction
    """
    
    # convert to arrays even when called with scalar values so that kcorr_r() doesn't object
    z_arr   = np.atleast_1d(z)
    c_arr   = np.atleast_1d(rest_GMR)

    DMOD=25.0+5.0*np.log10(cosmo.luminosity_distance(z_arr).value)  

    
    MLIM=mlim-DMOD-kcorr_r.k(z_arr,c_arr)+Qevol*(z-0.1)
    return MLIM




# Function to compute the limiting colours at which a galaxy of this magnitude makes the selection at this redshift
def col_limit(z, Mr, kcorr_r, cmin=0.0, cmax=1.5, mlim=19.5):
    """
    Solve M_r = M_lim(z, c) for c.
    """
    # ensure z and Mr are scalar floats as required by brentq()
    z = float(z)
    Mr = float(Mr)

    # function whose root we find 
    # i.e. when does the absolute magnitude implied by the apparent magnitude limit equal the absolute magnitude of the galaxy in question
    def f(c):
        return Mr - Mr_limit(z, c, kcorr_r, mlim=mlim)

    # We first have to see if the extremes of the colour distribution bracket the root.
    # They may not as either all or no galaxies of this absolute magnitude at this redshift may be bright enough for selection regardless of their colour.
    fa = f(cmin)
    fb = f(cmax)

    # Root exists in the interval so we find the root and return the limiting colour
    if fa * fb < 0.0:
        return brentq(f, cmin, cmax)

    # No root: handle gracefully
    if fa > 0.0 and fb > 0.0:
        # Fainter than limit throughout → limiting colour is bluest
        return cmin

    if fa < 0.0 and fb < 0.0:
        # Brighter than limit throughout → limiting colour is reddest
        return cmax

    # Extremely rare edge case: exactly on the boundary
    if fa == 0.0:
        return cmin
    if fb == 0.0:
        return cmax

    # Fallback (should not occur)
    return np.nan
# Make plots of the k-corrections to check they are sensible and smooth in both redshift and colour
def recompute_rest_col_mag(dat,regions, fsf, fresh=False, plot=True, forceN=False, R_only=False):
    """Assign restframe colours from g-r vs redshift lookup table and ABSMAG using k-correction polynomials"""

    if "ABSMAG_RP1" not in dat.colnames:
        if R_only:
            dat.add_column(Column(name='ABSMAG_RP1', data=np.zeros(dat['Z'].size))) #place holder into which to load absolute mags
        else:    
            dat.add_column(Column(name='ABSMAG_RP1', data=np.zeros(dat['Z'].size))) #place holder into which to load absolute mags
            dat.add_column(Column(name='ABSMAG_W1P1', data=np.zeros(dat['Z'].size)))#place holder into which to load absolute mags
            dat.add_column(Column(name='ABSMAG_ZP1', data=np.zeros(dat['Z'].size))) #place holder into which to load absolute mags
            dat.add_column(Column(name='ABSMAG_GP1', data=np.zeros(dat['Z'].size))) #place holder into which to load absolute mags
            dat.add_column(Column(name='ABSMAG_GP1_gk', data=np.zeros(dat['Z'].size))) #place holder into which to load absolute mags
        
    
    for reg in regions:
      if forceN: 
          lookupreg = 'N'
      else:
          lookupreg = reg
      print('Computing restframe colours for region ',reg, 'using lookup for region ',lookupreg )
      Sel=selection(reg) # define selection parameters for this region
      regmask=(dat['reg']==reg)#mask to select objects in specified region

      if fresh == True:
          fsfmask=(fsf['PHOTSYS']==reg)
          k.construct_colour_table(fsf, reg, plot=plot)
      else: 
          print('using precomputed k-corrections')         
          
      # call to use the lookup table to assign rest-frame colours  
      k.colour_table_lookup(dat, regmask, lookupreg, replot=plot, fresh=False)     

      if R_only:
           # call to assign k-corrected magnitudes in the r-band  
          kcorr_rM  = DESI_KCorrection(band='R', file='jmext', photsys=lookupreg) #set k-correction for region
          dat['ABSMAG_RP1'][regmask]=k.ABSMAG(dat['rmag'][regmask],dat['Z'][regmask],dat['REST_GMR_0P1'][regmask],kcorr_rM,Sel['Qevol'],zcos=dat['Zcos'][regmask])
      else:    
          # call to assign k-corrected magnitudes in the W1-band  
          kcorr_rM  = DESI_KCorrection(band='W1', file='jmext', photsys=lookupreg) #set k-correction for region
          dat['ABSMAG_W1P1'][regmask]=k.ABSMAG(dat['w1mag'][regmask],dat['Z'][regmask],dat['REST_GMR_0P1'][regmask],kcorr_rM,Sel['Qw1'],zcos=dat['Zcos'][regmask])
          
          # call to assign k-corrected magnitudes in the z-band
          kcorr_rM  = DESI_KCorrection(band='Z', file='jmext', photsys=lookupreg) #set k-correction for region
          dat['ABSMAG_ZP1'][regmask]=k.ABSMAG(dat['zmag'][regmask],dat['Z'][regmask],dat['REST_GMR_0P1'][regmask],kcorr_rM,Sel['Qz'],zcos=dat['Zcos'][regmask])  
    
          # call to assign k-corrected magnitudes in the r-band  
          kcorr_rM  = DESI_KCorrection(band='R', file='jmext', photsys=lookupreg) #set k-correction for region
          dat['ABSMAG_RP1'][regmask]=k.ABSMAG(dat['rmag'][regmask],dat['Z'][regmask],dat['REST_GMR_0P1'][regmask],kcorr_rM,Sel['Qevol'],zcos=dat['Zcos'][regmask])
    
          # call to assign k-corrected magnitudes in the g-band
          kcorr_rM  = DESI_KCorrection(band='G', file='jmext', photsys=lookupreg) #set k-correction for region
          dat['ABSMAG_GP1_gk'][regmask]=k.ABSMAG(dat['gmag'][regmask],dat['Z'][regmask],dat['REST_GMR_0P1'][regmask],kcorr_rM,Sel['Qg'],zcos=dat['Zcos'][regmask])
          dat["ABSMAG_GP1"][regmask]=dat["ABSMAG_RP1"][regmask]+dat["REST_GMR_0P1"][regmask] + (Sel['Qg']-Sel['Qevol'])*(dat['Z'][regmask]-0.1)
            
          #Following Call is probably not needed but resets kcorr_rM t the r band as it was before this code computed g, z, and w1 absolute magnitudes
          kcorr_rM  = DESI_KCorrection(band='R', file='jmext', photsys=lookupreg) #set k-correction for region
        


    return



#Compute zmax,zmin and along with v and vmax add to the data table    
def compute_zmax(dat,regions,forceN=False,sample='BRIGHT'):
    """Compute zmax and zmin using k-correction polynomials.
    sample='BRIGHT': zmax at Sel['faint'] and zmin at Sel['bright'] -> columns zmax, zmin
    sample='FAINT' : zmax at Sel['faint_FAINT'] only             -> column  zfmax"""
    if sample not in ('BRIGHT','FAINT'):
        raise ValueError(f"compute_zmax: unknown sample {sample}")
    faint_key = 'faint' if sample=='BRIGHT' else 'faint_FAINT'

    # We want to solve
    # appmag=ABSMAG_R+ DMOD(z)  +kcorr_r.k(z, rest_GMR) -Qevol*(z-0.1) = maglimit [19.5 for BSG S]
    # which is equivalent to 
    # 'magdiff' = maglimit-ABSMAG_R = DMOD  +kcorr_r.k(z, rest_GMR) -Qevol*(z-0.1) 
    # Difference in apparent and absolute magnitude, magapp-ABSMAG, as a function of redshift
    def magdiff(z,rest_GMR,Qevol):
        DMOD=25.0+5.0*np.log10(np.maximum(cosmo.luminosity_distance(z).value,1.0e-08)) 
        magdiff =  DMOD  +kcorr_r.k(z, rest_GMR) -Qevol*(z-0.1)
        return magdiff

    # Detect and flag whether we have a single redshift or peculiar velocity must be taken into account as
    # we have separate ZHelio (affecting k-correction) and Zcos (deterining distance)
    if 'ZHelio' in dat.colnames: 
        tworedshifts=True
    else:
        tworedshifts=False    
    zmax=np.zeros(dat['Z'].size) # and zmax values
    zmin=np.zeros(dat['Z'].size) # and zmin values
    for reg in regions:
        print('starting region ',reg)
        Sel=selection(reg) # define selection parameters for this region
        #set up k-corrections for region
        if forceN: 
            lookupreg='N'
        else:
            lookupreg=reg
        kcorr_r  = DESI_KCorrection(band='R', file='jmext', photsys=lookupreg) #set k-correction for region
        regmask=(dat['reg']==reg)#mask to select objects in specified region
        mask = regmask # At one time we also limited by bright and faint magnitude limit but that is now done at the start of the pipeline
        print('Sample size in this region and between faint and bright apparent magnitude limits:',mask.sum())
        
        magdiff_target=Sel[faint_key]-dat['ABSMAG_RP1']  
        #We need to set up the interval [zguess0,zguess1] that bounds the root zmax
        #If dat['Z']=dat['Zcos'] then the lower bound zguess0 would simply be dat['Z']=dat['Zcos']. But when they differ even 
        #their minimum is not strict bound though it works in nearly all cases.
        if tworedshifts:
            zguess0=np.minimum(dat['ZHelio'],dat['Zcos'])
        else:
            zguess0=dat['Z'].copy()
        # We have to trap the cases where this is not the bound and for them set zguess0=0
        magdiff_guess0=magdiff(zguess0,dat['REST_GMR_0P1'],Sel['Qevol'])
        trap=(magdiff_guess0>magdiff_target)
        print('Number of cases trapped where the lower bound needs adjusting:',trap[mask].sum())
        zguess0[trap]=0.0 # reseting their lower limit to the hard bound of z=0
        magdiff_guess0=magdiff(zguess0,dat['REST_GMR_0P1'],Sel['Qevol'])
        trap=(magdiff_guess0>magdiff_target)
        print('Number of cases still trapped where the lower bound needs adjusting:',trap[mask].sum())
        zguess1=Sel['zmax']+0.0*zguess0 # "sample_zmax"
        #If the root is at greater than zguess1="sample_zmax" the root finder will just return zguess1  (the b limit in the rootfinder code)
        ztol=0.00001
        zmax[mask]=root_itp2(magdiff,dat['REST_GMR_0P1'][mask],Sel['Qevol'],magdiff_target[mask],ztol,zguess0[mask],zguess1[mask])
        print('zmax values found')
        if sample=='FAINT':
            continue                      # no zmin for the FAINT limit   

        magdiff_target=Sel['bright']-dat['ABSMAG_RP1']
        #The zmin we want has to be between the following two values
        zguess0=np.zeros(dat['Z'].size)+Sel['zmin'] # "sample_zmin"
        if tworedshifts:
            zguess1=np.maximum(dat['ZHelio'],dat['Zcos'])
        else:  
            zguess1=dat['Z'].copy()
        # We have to trap the few cases where this is not the bound and for them set zguess1="sample_zmax"
        magdiff_guess1=magdiff(zguess1,dat['REST_GMR_0P1'],Sel['Qevol'])
        trap=(magdiff_guess0<magdiff_target)
        print('Number of cases trapped where the upper bound needs adjusting:',trap[mask].sum())
        zguess1[trap]=Sel['zmax'] # reseting their lower limit to the hard bound of the samplez max
        magdiff_guess1=magdiff(zguess1,dat['REST_GMR_0P1'],Sel['Qevol'])
        trap=(magdiff_guess0<magdiff_target)
        print('Number of cases still trapped where the upper bound needs adjusting:',trap[mask].sum())
        
        #They are fed into the root finder in reverse order so that if root is at less than zguess0="sample_zmin" the root finder
        # will just return zguess0 (the b limit in the root findr code) which is what we want.
        ztol=0.00001
        zmin[mask]=root_itp2(magdiff,dat['REST_GMR_0P1'][mask],Sel['Qevol'],magdiff_target[mask],ztol,zguess1[mask],zguess0[mask]) 
        print('zmin values found')
        
        zcheck=  (zmin[mask]-Sel['zmin'])
        if (np.min(zcheck)<0): print('ERROR: object with zmin<Sel[zmin]')

        del zcheck,zguess0,zguess1,mask,magdiff_target,magdiff_guess0,magdiff_guess1     #tidy up

        #Checking selection bounds 
        print('Checking selection limits')
        if ((zmax[regmask].max()>Sel['zmax']).any()): 
            print('Error: Some zmax values greater than sample zmax cut')
            pmask= (zmax>Sel['zmax']) & regmask
            print('Cases of zmax>',Sel['zmax'],zmax[pmask]) 
            del pmask
        if ((zmin[regmask].min()<Sel['zmin']).any()): 
            print('Error: Some zmin values less than sample zmin cut')
            pmask= (zmin<Sel['zmin']) & regmask
            print('Cases of zmin<',Sel['zmin'],zmin[pmask]) 
            del pmask
            
    if sample=='FAINT':
        dat.add_column(Column(name='zfmax', data=zmax))
        del regmask,zmin,zmax
        return      

    dat.add_column(Column(name='zmax', data=zmax))
    dat.add_column(Column(name='zmin', data=zmin))

    del regmask,zmin,zmax  #tidy up  
    return

#Sets up interpolated functions that return the volume within z for the specified region 
#its inverse function z_of_vol and also distance modulus as a function of redshift
#    
# Direct cosmological calculations (comoving distance, luminosity distance) are
# expensive when called on arrays of millions of points. Instead we compute each
# quantity once on a fine redshift grid and use np.interp for all subsequent
# lookups. With 10000 grid points over 0 < z < 1 the interpolation error is
# negligible for BGS redshifts.    
def make_vol_interp(reg):
    """Return vol_of_z and z_of_vol interpolation functions for the given region."""
    Sel = selection(reg)
    # Redshift grid. Starts at 0.0001 rather than 0.0 to avoid log10(0) = -inf
    # in the distance modulus calculation. No BGS galaxy has z < 0.001 so this
    # is safe. The grid extends to z=1.0, well beyond the BGS limit of z~0.5.
    zgrid   = np.linspace(0.0001, 1.0, 10000)
    
    # Cumulative comoving volume as a function of redshift.
    # vol = fsky * (4pi/3) * D_C^3(z), where D_C is the comoving distance in Mpc/h.
    volgrid = Sel['area'] * (4*np.pi/3) * cosmo.comoving_distance(zgrid).value**3
    
    def vol_of_z(z):
        """Convert redshift to cumulative comoving volume (Mpc/h)^3."""
        return np.interp(z, zgrid, volgrid)
    
    def z_of_vol(vol):
        """Convert cumulative comoving volume (Mpc/h)^3 to redshift."""
        return np.interp(vol, volgrid, zgrid)

    # Note: dmod_of_z does not depend on the region sky area and would give
    # identical results for any region. It is included here for convenience
    # so that callers need only make one call to obtain all three functions.
    dmod_grid = 25.0 + 5.0*np.log10(cosmo.luminosity_distance(zgrid).value)

    def dmod_of_z(z):
        """Convert redshift to distance modulus."""
        return np.interp(z, zgrid, dmod_grid)
    
    return vol_of_z, z_of_vol, dmod_of_z



def add_vminvmax(dat, regions, zsplit=0.0, dz=0, silent=False):
    """
    Compute galaxy-relative volume coordinates v, vmin and vmax from redshifts
    and add them as columns to dat.

    The volume coordinate is the cumulative comoving volume
    vol = fsky * (4pi/3) * D_C^3(z), where fsky is the sky area of the region.
    The galaxy-relative coordinate v = vol(Z) - vmin runs from 0 to vmax,
    where vmin = vol(zmin) and vmax = vol(zmax) - vmin.

    Optionally, a DeltaZ-windowed set of coordinates (vwin, vwinmin, vwinmax)
    can be computed by passing dz>0. These restrict each galaxy's visibility
    window to within dz of its observed redshift, and are used when constructing
    random catalogues.

    Optionally, the sample can be split at zsplit into two redshift bins, with
    vmax clipped at the split redshift for galaxies below it and vmin clipped
    for galaxies above it. This is used when computing clustering statistics
    in separate redshift bins.

    Parameters
    ----------
    dat : astropy Table
        Galaxy catalogue with columns Z, zmin, zmax and reg.
        Volume coordinate columns are added or overwritten in place.
    regions : str or sequence of str
        Survey region(s) to process (e.g. 'N' or 'S').
    zsplit : float, optional
        If > 0, split the sample into two redshift bins at this redshift.
        Default is 0.0 (no split).
    dz : float, optional
        If > 0, also compute DeltaZ-windowed volume coordinates vwin, vwinmin,
        vwinmax with each galaxy's visibility window clipped to within dz of
        its observed redshift. Default is 0 (no windowing).
    silent : bool, optional
        If True, suppress progress messages. Default is False.
    """

    # If dz>0, compute DeltaZ-windowed visibility limits and corresponding
    # volume coordinates. These are stored as vwin, vwinmin, vwinmax and are
    # used in random_catalogue() to restrict clone redshift displacements.
    if dz > 0:
        dat['zwinmin'] = np.clip(dat['zmin'], a_min=dat['Z'] - dz, a_max=np.inf)
        dat['zwinmax'] = np.clip(dat['zmax'], a_min=-np.inf,        a_max=dat['Z'] + dz)
        vmax = np.zeros(dat['Z'].size)
        vmin = np.zeros(dat['Z'].size)
        v    = np.zeros(dat['Z'].size)
        for reg in regions:
            vol_of_z, _, _ = make_vol_interp(reg)
            if not silent: print('For redshift windows: starting region', reg)
            regmask       = (dat['reg'] == reg)
            vmin[regmask] = vol_of_z(dat['zwinmin'][regmask])
            v[regmask]    = vol_of_z(dat['Z'][regmask])       - vmin[regmask]
            vmax[regmask] = vol_of_z(dat['zwinmax'][regmask]) - vmin[regmask]
        if 'vwin' in dat.colnames:
            dat.replace_column('vwin',    Column(name='vwin',    data=v))
            dat.replace_column('vwinmax', Column(name='vwinmax', data=vmax))
            dat.replace_column('vwinmin', Column(name='vwinmin', data=vmin))
        else:
            dat.add_column(Column(name='vwin',    data=v))
            dat.add_column(Column(name='vwinmax', data=vmax))
            dat.add_column(Column(name='vwinmin', data=vmin))

    # Compute the standard volume coordinates from the full visibility limits
    # zmin and zmax. These are always computed regardless of dz or zsplit.
    vmax = np.zeros(dat['Z'].size)
    vmin = np.zeros(dat['Z'].size)
    v    = np.zeros(dat['Z'].size)
    for reg in regions:
        vol_of_z, _, _ = make_vol_interp(reg)
        if not silent: print('starting region', reg)
        regmask       = (dat['reg'] == reg)
        vmin[regmask] = vol_of_z(dat['zmin'][regmask])
        v[regmask]    = vol_of_z(dat['Z'][regmask])    - vmin[regmask]
        vmax[regmask] = vol_of_z(dat['zmax'][regmask]) - vmin[regmask]

    # If zsplit>0, overwrite the volume coordinates for each redshift bin
    # so that vmax is clipped at zsplit for galaxies below the split and
    # vmin is clipped at zsplit for galaxies above it. This ensures that
    # galaxies in each bin are only visible within their respective bin.
    if zsplit > 0.0:
        if not silent: print('Splitting the sample into two redshift bins at z_split=', zsplit)
        for reg in regions:
            vol_of_z, _, _ = make_vol_interp(reg)
            if not silent: print('starting region', reg)

            # Lower bin: z <= zsplit. vmax is clipped so galaxies cannot
            # contribute volume above the split redshift.
            regmask       = (dat['reg'] == reg) & (dat['Z'] <= zsplit)
            vmin[regmask] = vol_of_z(dat['zmin'][regmask])
            v[regmask]    = vol_of_z(dat['Z'][regmask])                           - vmin[regmask]
            vmax[regmask] = vol_of_z(np.clip(dat['zmax'][regmask], None, zsplit)) - vmin[regmask]

            # Upper bin: z > zsplit. vmin is clipped so galaxies cannot
            # contribute volume below the split redshift.
            regmask       = (dat['reg'] == reg) & (dat['Z'] > zsplit)
            vmin[regmask] = vol_of_z(np.clip(dat['zmin'][regmask], zsplit, None))
            v[regmask]    = vol_of_z(dat['Z'][regmask])                           - vmin[regmask]
            vmax[regmask] = vol_of_z(dat['zmax'][regmask])                        - vmin[regmask]

    # Store or overwrite the volume coordinate columns in dat.
    if 'v' in dat.colnames:
        dat.replace_column('v',    Column(name='v',    data=v))
        dat.replace_column('vmax', Column(name='vmax', data=vmax))
        dat.replace_column('vmin', Column(name='vmin', data=vmin))
    else:
        dat.add_column(Column(name='v',    data=v))
        dat.add_column(Column(name='vmax', data=vmax))
        dat.add_column(Column(name='vmin', data=vmin))
    return
    


    
def plot_kcorr(regions):
    """plot k-correction polynomials"""
    # extract the default colour sequence to have more control of line colors
    prop_cycle = plt.rcParams['axes.prop_cycle']
    colors = prop_cycle.by_key()['color']

    for reg in regions:
        # set up the k-corrections for this photometry system region
        kcorr_r  = DESI_KCorrection(band='R', file='jmext', photsys=reg)
        Sel=selection(reg) # define selection parameters for this region
        z=np.linspace(0.0,0.6,300)
        icol=-1
        #for rest_GMR in np.array([0.39861393, 0.53434181, 0.6534462 , 0.76661587, 0.86391068,
       #0.93073082, 0.9832058 ]): #
            
        for rest_GMR in np.linspace(0.0,1.1,8):   
            GMR=rest_GMR*np.ones(z.size)
            icol += 1
            k=kcorr_r.k(z, GMR)
            label=reg+': G-R='+np.array2string(rest_GMR)
            plt.plot(z,k,label=label,color=colors[icol],linestyle=Sel['style']) 
    plt.xlabel('$z$')    
    plt.ylabel('$k^r(z)$')  
    plt.legend(loc=(1.04,0))    
    plt.show()


    return


#Plot how z_max depends on absolute magnitude and colour code by rest frame colour
def plot_zmax_absmag(dat):
    """ Plot how z_max depends on absolute magnitude and colour code by rest frame colour"""
    cmap= plt.get_cmap('jet')
    col=np.clip(((dat['REST_GMR_0P1']+0.5)/2.0),0.0,1.0)
    plt.scatter(dat['ABSMAG_RP1'],dat['zmax'], marker='.', c=col ,cmap=cmap, linewidths=0,s=0.25,alpha=0.2,label='colour coded by rest frame colour')
    plt.xlim([-12,-23])
    plt.ylim([0.0,0.62])
    plt.ylabel(r'$z_{max}$')
    plt.xlabel(r'$M_r - 5 \log h$')
    plt.legend()
    plt.show()
    return



#Plot how z_min depends on absolute magnitude and colour code by rest frame colour
def plot_zmin_absmag(dat):
    """ Plot how z_min depends on absolute magnitude and colour code by rest frame colour"""
    cmap= plt.get_cmap('jet')
    col=np.clip(((dat['REST_GMR_0P1']+0.5)/2.0),0.0,1.0)
    plt.scatter(dat['ABSMAG_RP1'],dat['zmin'], marker='.', c=col ,cmap=cmap, linewidths=0,s=0.25,alpha=0.2,label='colour coded be rest-frame colour')
    plt.xlim([-12,-23])
    #plt.ylim([0.0,0.1])
    plt.ylabel(r'$z_{min}$')
    plt.xlabel(r'$M_r - 5 \log h$')
    plt.legend()
    plt.show()
    return



#Plot how z_max depends z colour code by absolute magnitude
def plot_zmax_z(dat):
    """Plot how z_max depends z colour code by absolute magnitude"""
    cmap= plt.get_cmap('jet')
    col=np.clip(((dat['ABSMAG_RP1']+22)/10.0),0.0,1.0)
    plt.scatter(dat['Z'],dat['zmax'], marker='.', c=col ,cmap=cmap, linewidths=0,s=0.25,alpha=0.2,label='no point should have z>zmax')
    plt.xlim([0.0,0.6])
    plt.ylim([0.0,0.6])
    plt.ylabel('$z_{max}$')
    plt.xlabel('$z$')
    plt.legend()
    plt.show()
    return



#Plot how z_min depends z colour code by absolute magnitude
def plot_zmin_z(dat):
    """Plot how z_min depends z colour code by absolute magnitude"""
    cmap= plt.get_cmap('jet')
    col=np.clip(((dat['ABSMAG_RP1']+22)/10.0),0.0,1.0)
    plt.scatter(dat['Z'],dat['zmin'], marker='.', c=col ,cmap=cmap, linewidths=0,s=0.25,alpha=0.2,label='no point should have z<zmin')
    plt.xlim([0.0,0.6])
    #plt.ylim([0.0,0.6])
    plt.ylabel('$z_{min}$')
    plt.xlabel('$z$')
    plt.legend()
    plt.show()
    return


# make a histogram comparing the redshift distributions to selection limits
def hist_nz(dat,ran,regions):
    """Plot the redshuft distribution dN/dz """
    bins = np.arange(0, 0.6, 0.01)
    bin_cen=(bins[:-1] + bins[1:]) / 2.0
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        #kcorr_r  = DESI_KCorrection(band='R', file='jmext', photsys=reg) #set k-correction for region
        regmask=(dat['reg']==reg)#mask to select objects in specified region    
        mask = (regmask) & (dat['Z'] > Sel['zmin']) & (dat['rmag'] < Sel['faint']) & (dat['Z'] < Sel['zmax']) & (dat['rmag'] > Sel['bright']) #sample selection
        wcount,binz=np.histogram(dat[mask]['Z'], bins=bins,  density=True, weights=dat[mask]['WEIGHT'])
        count,binz=np.histogram(dat[mask]['Z'], bins=bins,  density=True)
        plt.plot(bin_cen, wcount, label='Weighted '+reg, color=Sel['col'], linestyle=Sel['style'],linewidth=2.0)
        plt.plot(bin_cen, count, label=reg, linewidth=1.0, color=Sel['col'], linestyle=Sel['style'])  
    #Repeat for the randoms             
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        #kcorr_r  = DESI_KCorrection(band='R', file='jmext', photsys=reg) #set k-correction for region
        regmask=(ran['reg']==reg)#mask to select objects in specified region    
        mask = (regmask) & (ran['Z'] > Sel['zmin']) & (ran['rmag'] < Sel['faint']) & (ran['Z'] < Sel['zmax']) & (ran['rmag'] > Sel['bright']) #sample selection
        wcount,binz=np.histogram(ran[mask]['Z'], bins=bins,  density=True, weights=ran[mask]['WEIGHT'])
        count,binz=np.histogram(ran[mask]['Z'], bins=bins,  density=True)
        plt.plot(bin_cen, wcount, label='Weighted '+reg, color=Sel['col'], linestyle=Sel['style'], linewidth=0.5)
        plt.plot(bin_cen, count, label='randoms'+reg, color=Sel['col'], linestyle=Sel['style'], linewidth=0.5)
    plt.xlabel('z')
    plt.ylabel('dP/dz')
    plt.xlim([0,0.6])
    plt.ylim([0,4.4])
    plt.legend()
    plt.show()
    return

# plot the V/Vmax distribution for the selected sample
def plot_v_vmax(dat,regions):
    """plot the V/Vmax distribution for the selected sample"""
    bin_edges = np.linspace(0.0, 1.0, 50)
    dbin=bin_edges[1]-bin_edges[0]
    #v_vmax=np.copy(dat['vmax'])
    
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        regmask=(dat['reg']==reg)#mask to select objects in specified region    
        mask = (regmask) & (dat['Z'] > Sel['zmin']) & (dat['Z'] < Sel['zmax']) & (dat['rmag'] > Sel['bright']) & (dat['rmag'] < Sel['faint']) #sample selection
        plt.hist(dat['v'][mask]/dat['vmax'][mask], bins=bin_edges, histtype='step', density=True, weights=dat[mask]['WEIGHT'],  label='Weighted '+reg)
        plt.hist(dat['v'][mask]/dat['vmax'][mask], bins=bin_edges, histtype='step', density=True, label=reg )
    plt.xlabel('$V/V_{max}$')
    plt.ylabel('$P(V/V_{max})$')
    plt.plot([0.0,1.0],[1.0,1.0],color='black')
    plt.xlim([0,1.0])
    plt.ylim([0.8,1.2])
    plt.legend()
    plt.show()
    return

# magnitude-reshifts scatterplot
# to check data extends to the selection limits
def plot_mag_z(dat,regions,contours=False):
    """magnitude-reshifts scatterplot"""
    # Plotting ranges
    range=[[0.0,0.65],[15.5,19.55]]
    sigma=1.0 # smoothing to apply before making contours

    def flatten(l):        # limits of data to use in histogram()
        return [item for sublist in l for item in sublist]

    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        regmask=(dat['reg']==reg)#mask to select objects in specified region  
        # Selection to remove stars and apply faint magnitude
        mask = (regmask) & (dat['Z'] > Sel['zmin']) & (dat['Z'] < Sel['zmax']) &  (dat['rmag'] < Sel['faint']) #sample selection
        print('All:',reg,'z range:',dat[regmask]['Z'].min(),dat[regmask]['Z'].max())
        print('Selected:',reg,'z range:',dat[regmask]['Z'].min(),dat[regmask]['Z'].max())
        print('All:',reg,'rmag range:',dat[regmask]['rmag'].min(),dat[regmask]['rmag'].max())
        print('Selected:',reg,'rmag range:',dat[regmask]['rmag'].min(),dat[regmask]['rmag'].max())
        # scatter plot
        plt.scatter(dat[mask]['Z'], dat[mask]['rmag'], marker='.', linewidths=0, alpha=0.5, s=0.25, color=Sel['col'])
        # plot limits
        plt.plot(range[0],[Sel['faint'],Sel['faint']], color=Sel['col'],linestyle='solid',linewidth=0.2)
        plt.plot(range[0],[Sel['bright'],Sel['bright']], color=Sel['col'],linestyle='solid',linewidth=0.2)
        plt.plot([Sel['zmin'],Sel['zmin']],range[1], color=Sel['col'],linestyle='solid',linewidth=0.2)
        plt.plot([Sel['zmax'],Sel['zmax']],range[1], color=Sel['col'],linestyle='solid',linewidth=0.2)
        if contours:
            extent=flatten(range)  # flattened version to use in contour()
            counts,x,y=np.histogram2d(dat[mask]['Z'], dat[mask]['rmag'],bins=100, range=range)
            counts=gaussian_filter(counts,sigma)*1.0e+06/np.count_nonzero(mask) #contour units arbitrary!
            plt.contour(counts.transpose(),extent=extent,levels=[20,40,80,160,320,640],colors=Sel['col'])
    

    plt.xlim(range[0])
    plt.ylim(range[1])
    plt.xlabel('z')
    plt.ylabel('r')
    plt.show()
    return



# Colour-Magnitude Scatter plot with marginal histograms
def plot_col_mag(dat,regions):
    """colour-magnitude scatterplot"""
    def flatten(l):        # limits of data to use in histogram()
        return [item for sublist in l for item in sublist]

    range=[[-0.1,1.3],[-23.99,-14]] # range to use for colour and absolute magnitude limits (both selection and plotting limits)
    nbin=100                       # number of bins per dimension
    sigma=1                        # gaussian smoothing in units of bin width
    levels= [160,320,640,1280,2560,5120,10240,20480] # contour levels in points per bin

    # Start with a square Figure.
    fig = plt.figure(figsize=(6, 6))
    # Add a gridspec with two rows and two columns and a ratio of 1 to 4 between
    # the size of the marginal axes and the main axes in both directions.
    # Also adjust the subplot parameters for a square plot.
    gs = fig.add_gridspec(2, 2,  width_ratios=(4, 1), height_ratios=(1, 4),
                      left=0.1, right=0.9, bottom=0.1, top=0.9,
                      wspace=0.0, hspace=0.0)
    # Create the Axes.
    axcolmag = fig.add_subplot(gs[1, 0])
    axcolmag_histx = fig.add_subplot(gs[0, 0], sharex=axcolmag)
    axcolmag_histy = fig.add_subplot(gs[1, 1], sharey=axcolmag)

    axcolmag_histx.tick_params(axis="x", labelbottom=False) #suppress default axis labels
    axcolmag_histy.tick_params(axis="y", labelleft=False)

    

    #Marginal Colour distribution
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        #Object selection mask
        smask=(dat['Z'] > Sel['zmin']) & (dat['REST_GMR_0P1']>-0.1)  & (dat['REST_GMR_0P1']<1.4) & (dat['rmag']>Sel['bright']) & (dat['rmag'] < Sel['faint'])
        regmask = (dat['reg']==reg)
        #sample selection
        mask = (regmask) & (smask)
        hist,x=np.histogram(dat['REST_GMR_0P1'][mask],bins=nbin,range=range[0])
        hist=hist/Sel['area']
        bin_centres= 0.5*(x[1:]+x[:-1])
        axcolmag_histx.plot(bin_centres,hist,color=Sel['col'])
        ymax=1.1*hist.max()
        axcolmag_histx.set(ylim=[0,ymax])

    #Marginal absolute magnitude distribution
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        #Object selection mask
        smask=(dat['Z'] > Sel['zmin']) & (dat['REST_GMR_0P1']>-0.1)  & (dat['REST_GMR_0P1']<1.4) & (dat['rmag']>Sel['bright']) & (dat['rmag'] < Sel['faint'])
        regmask = (dat['reg']==reg)
        #sample selection
        mask = (regmask) & (smask)
        hist,x=np.histogram(dat['ABSMAG_RP1'][mask],bins=nbin,range=range[1])
        hist=hist/Sel['area']
        bin_centres= 0.5*(x[1:]+x[:-1])
        axcolmag_histy.plot(hist,bin_centres,color=Sel['col'])
        xmax=1.1*hist.max()
        axcolmag_histy.set(xlim=[0,xmax])
        
    #2D scatter plots
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        #Object selection mask
        smask=(dat['Z'] > Sel['zmin']) & (dat['REST_GMR_0P1']>-0.1)  & (dat['REST_GMR_0P1']<1.4) & (dat['rmag']>Sel['bright']) & (dat['rmag'] < Sel['faint'])
        regmask = (dat['reg']==reg)
        #sample selection
        mask = (regmask) & (smask)
        axcolmag.scatter(dat[mask]['REST_GMR_0P1'],dat[mask]['ABSMAG_RP1'], marker='.', linewidths=0,s=0.25,color=Sel['col'],alpha=0.1,label='South')
        #Contours of the point distribution in the scatter plots
        extent=flatten(range)  # flattened version to use in contour()
        counts,x,y=np.histogram2d(dat['REST_GMR_0P1'][mask],dat['ABSMAG_RP1'][mask],bins=nbin,range=range)
        counts=gaussian_filter(counts,sigma)/Sel['area']
        axcolmag.contour(counts.transpose(),extent=extent,levels=levels, colors=Sel['col'])



    range[1].reverse()  #flip the Absolute magnitude axes direction
    axcolmag.set(xlabel=r'$M_g - M_r$', ylabel=r'$M_r -5 \log h$',xlim=range[0],ylim=range[1])
    Sel=selection('N')
    colN=Sel['col']
    Sel=selection('S')
    colS=Sel['col']
    axcolmag.legend(['North','South'],loc='upper left',labelcolor=[colN,colS])
    
    
    del mask,smask,regmask # tidy up
    del axcolmag,axcolmag_histx,axcolmag_histy
    return


# Colour-Magnitude Scatter plot with marginal histograms with objects weighted by 1/Vmax
def plot_col_mag_withvmax(dat,regions):
    """ colour magnitude scatter plot weighted by 1/Vmax"""
    def flatten(l):        # limits of data to use in histogram()
        return [item for sublist in l for item in sublist]

    range=[[-0.1,1.3],[-23.99,-14]] # range to use for colour and absolute magnitude limits (both selection and plotting limits)
    nbin=100                       # number of bins per dimension
    sigma=1                        # gaussian smoothing in units of bin width
    levels= [16000,32000,64000,128000,256000,512000,1024000,2048000] # contour levels in points per bin
    ABSMAG_BRIGHT=-23.0
    ABSMAG_FAINT=-22.0

    # Start with a square Figure.
    fig = plt.figure(figsize=(6, 6))
    # Add a gridspec with two rows and two columns and a ratio of 1 to 4 between
    # the size of the marginal axes and the main axes in both directions.
    # Also adjust the subplot parameters for a square plot.
    gs = fig.add_gridspec(2, 2,  width_ratios=(4, 1), height_ratios=(1, 4),
                      left=0.1, right=0.9, bottom=0.1, top=0.9,
                      wspace=0.0, hspace=0.0)
    # Create the Axes.
    axcolmag = fig.add_subplot(gs[1, 0])
    axcolmag_histx = fig.add_subplot(gs[0, 0], sharex=axcolmag)
    axcolmag_histy = fig.add_subplot(gs[1, 1], sharey=axcolmag)

    axcolmag_histx.tick_params(axis="x", labelbottom=False) #suppress default axis labels
    axcolmag_histy.tick_params(axis="y", labelleft=False)

    

    #Marginal Colour distribution
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        #Object selection mask
        smask=(dat['Z'] > Sel['zmin']) & (dat['REST_GMR_0P1']>-0.1)  & (dat['REST_GMR_0P1']<1.4) & (dat['rmag']>Sel['bright']) & (dat['rmag'] < Sel['faint'])
        regmask = (dat['reg']==reg)
        #sample selection
        mask = (regmask) & (smask) & (dat['ABSMAG_RP1']<ABSMAG_FAINT) & (dat['ABSMAG_RP1']>ABSMAG_BRIGHT)
        hist,x=np.histogram(dat['REST_GMR_0P1'][mask],bins=nbin,range=range[0],weights=1.0/dat['vmax'][mask])
        bin_centres= 0.5*(x[1:]+x[:-1])
        axcolmag_histx.plot(bin_centres,hist,color=Sel['col'])
        ymax=1.1*hist.max()
        axcolmag_histx.set(ylim=[0,ymax])

    #Marginal absolute magnitude distribution
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        #Object selection mask
        smask=(dat['Z'] > Sel['zmin']) & (dat['REST_GMR_0P1']>-0.1)  & (dat['REST_GMR_0P1']<1.4) & (dat['rmag']>Sel['bright']) & (dat['rmag'] < Sel['faint'])
        regmask = (dat['reg']==reg)
        #sample selection
        mask = (regmask) & (smask) & (dat['ABSMAG_RP1']<ABSMAG_FAINT) & (dat['ABSMAG_RP1']>ABSMAG_BRIGHT)
        hist,x=np.histogram(dat['ABSMAG_RP1'][mask],bins=nbin,range=range[1],weights=1.0/dat['vmax'][mask])
        bin_centres= 0.5*(x[1:]+x[:-1])
        axcolmag_histy.plot(hist,bin_centres,color=Sel['col'])
        xmax=1.1*hist.max()
        axcolmag_histy.set(xlim=[0,xmax])
        
    #2D scatter plots
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        #Object selection mask
        smask=(dat['Z'] > Sel['zmin']) & (dat['REST_GMR_0P1']>-0.1)  & (dat['REST_GMR_0P1']<1.4) & (dat['rmag']>Sel['bright']) & (dat['rmag'] < Sel['faint'])
        regmask = (dat['reg']==reg)
        #sample selection
        mask = (regmask) & (smask) & (dat['ABSMAG_RP1']<ABSMAG_FAINT) & (dat['ABSMAG_RP1']>ABSMAG_BRIGHT)
        axcolmag.scatter(dat[mask]['REST_GMR_0P1'],dat[mask]['ABSMAG_RP1'], marker='.', linewidths=0,s=0.25,color=Sel['col'],alpha=0.1,label='South')
        #Contours of the point distribution in the scatter plots
        extent=flatten(range)  # flattened version to use in contour()
        counts,x,y=np.histogram2d(dat['REST_GMR_0P1'][mask],dat['ABSMAG_RP1'][mask],bins=nbin,range=range,weights=1.0/dat['vmax'][mask])
        counts=gaussian_filter(counts,sigma)
        axcolmag.contour(counts.transpose(),extent=extent,levels=levels, colors=Sel['col'])



    range[1].reverse()  #flip the Absolute magnitude axes direction
    axcolmag.set(xlabel=r'$M_g - M_r$', ylabel=r'$M_r -5 \log h$',xlim=range[0],ylim=range[1])
    Sel=selection('N')
    colN=Sel['col']
    Sel=selection('S')
    colS=Sel['col']
    axcolmag.legend(['North','South'],loc='upper left',labelcolor=[colN,colS])
    
    del mask,smask,regmask # tidy up
    del axcolmag,axcolmag_histx,axcolmag_histy
    return


# All-sky maps 
#  see https://notebook.community/desihub/desiutil/doc/nb/SkyMapExamples for examples of how to make plots like these
def sky_plot(dat,regions):
    """All-sky scatter plot with galactic plane and ecliptic marked"""
    # All-sky scatter plot with galactic plane and ecliptic marked
    ax= init_sky()
    if "reg" in dat.colnames:
        for reg in regions:
            regmask = (dat['reg']==reg)
            Sel=selection(reg) # define selection parameters for this region
            p = ax.scatter(ax.projection_ra(dat['RA'][regmask]),ax.projection_dec(dat['DEC'][regmask]),color=Sel['col'],s=0.25, marker='.', linewidths=0)
    else:
        p = ax.scatter(ax.projection_ra(dat['RA']),ax.projection_dec(dat['DEC']),color='green',s=0.25, marker='.', linewidths=0)


    # healpix source density map in healpix's of less than max_bin_area sq degrees
    ax= plot_sky_binned(dat['RA'] ,dat['DEC'], plot_type='healpix', max_bin_area=4.0, verbose=True)
    return

def skydensity_plot(dat):
    # healpix source density map in healpix's of less than max_bin_area sq degrees
    ax= plot_sky_binned(dat['RA'] ,dat['DEC'], plot_type='healpix', max_bin_area=4.0, verbose=True)
    return

    

def sky_plot_jack(dat):
    """All-sky scatter plot with galactic plane and ecliptic marked with object jackknide regions in different colours"""
    colour = ['blue', 'green', 'red', 'cyan', 'magenta', 'yellow', 'black', 'gray', 'purple', 'orange', 'brown', 'pink', 'lime', 'teal', 'lavender', \
    'turquoise', 'gold', 'darkblue', 'darkgreen', 'darkred', 'darkcyan', 'darkmagenta', 'forestgreen', 'lightblue', 'lightgreen', 'lightcoral',  'lightpink', 'lightskyblue', 'lightgray']
    ncol = len(colour)

    # All-sky scatter plot with galactic plane and ecliptic marked
    mask=(dat['ijack']!=-999) #exclude those set to -999 which means unassigned
    njack=1+np.max(dat["ijack"][mask])-np.min(dat["ijack"][mask]) #number of jackknife samp
    ax= init_sky()
    for ijack in range(0, njack ):  
        mask = (dat['ijack']==ijack)
        p = ax.scatter(ax.projection_ra(dat['RA'][mask]),ax.projection_dec(dat['DEC'][mask]),color=colour[(ijack%ncol)],s=0.25, marker='.', linewidths=0)  
    # PLot the problematic points that have not been assigned to a jackkife region
    mask=(dat['ijack']==-999)
    p = ax.scatter(ax.projection_ra(dat['RA'][mask]),ax.projection_dec(dat['DEC'][mask]),color='black',s=20.0, marker='X', linewidths=0)  
    return
    
#Cone plot
def cone_plot(dat,regions):
    """This is hardwired to produce two particular cone plots but could be adapted"""
    for reg in regions:
        if "reg" in dat.colnames:
            regmask = (dat['reg']==reg)
        else:
            regmask = (dat['rmag']<100) #always true 
        Sel=selection(reg) # define selection parameters for this region
        # Selection to remove stars and impose chosen magnitude limit
        if (reg=='S'):
            mask = (regmask) & (dat['Z'] > Sel['zmin']) & (dat['rmag'] < Sel['faint']) &  (dat['DEC'] > -5)  &  (dat['DEC'] < 0)  &  (dat['RA'] > 180.0) &  (dat['RA'] < 280.0)
        else:
            mask = (regmask) & (dat['Z'] > Sel['zmin']) & (dat['rmag'] < Sel['faint']) &  (dat['DEC'] > 30.0)  &  (dat['DEC'] < 35.0)  &  (dat['RA'] > 180.0) &  (dat['RA'] < 280.0)
        
        print(np.count_nonzero(mask),' points in the cone plot')
        offset=+1.5*np.pi/2.0
        x=dat[mask]['Z']*np.sin(np.radians(dat[mask]['RA'])+offset)
        y=dat[mask]['Z']*np.cos(np.radians(dat[mask]['RA'])+offset)
        plt.axis('equal')
        plt.axis('off')
        plt.scatter(x,y,color=Sel['col'],s=0.25, marker='.', linewidths=0)
        ra_min=dat[mask]['RA'].min()
        ra_max=dat[mask]['RA'].max()
        ra=np.linspace(ra_min,ra_max,100)
        z_max=dat[mask]['Z'].max()
        frame_x=np.concatenate((np.array([0]),z_max*np.sin(np.radians(ra)+offset),np.array([0])))
        frame_y=np.concatenate((np.array([0]),z_max*np.cos(np.radians(ra)+offset),np.array([0])))
        plt.plot(frame_x,frame_y,color='black')
        plt.show()
    del x,y,ra # tidy up
    return


#Estimate and plot a 2D (colour and magnitude) 1/Vmax Luminosity function
def lumfun2D_vmax(dat,regions, bandmag='ABSMAG_RP1', colour="REST_GMR_0P1", band='R', plot=True, saveplot=False, binwidth=0.25, colbinwidth=0.02, Veff=False, Vollim=False, OverdensityCorrection=False):
    """1/Vmax 2F LF estimator"""
    eps=1.0e-10 #used to avoid divide by zero
    mag_bins = np.arange(-24.5, -12.1, binwidth)
    mag_cen = (mag_bins[:-1] + mag_bins[1:]) / 2.0
    colbins= np.arange(0.0,1.5,colbinwidth)
    col_cen =(colbins[:-1] + colbins[1:]) / 2.0
    bins=(mag_bins,colbins)
    
    
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        mask = (dat['reg']==reg)
        dat_col=dat[colour][mask] #np.clip(dat[colour][mask],a_min=colbins[0],a_max=colbins[-1]) # clip the data values so none fall outside the binned range
        # A weighted 2D histogram using the combined systematics and completeness weight and 1/Vmax
        weight=np.copy(dat['WEIGHT'])# just to intialize 
        if Veff:
            print('Using Veff_max rather than Vmax in LF estimate.')
            weight[mask]=dat['WEIGHT'][mask]/(colbinwidth*binwidth*dat['veff_max'][mask]*Sel['f_ran'])
            phi,_,_=np.histogram2d(dat[bandmag][mask], dat_col, bins=bins,  weights=weight[mask])
        else:
            if (Vollim==0): #not a volume limited sample
                weight[mask]=dat['WEIGHT'][mask]/(colbinwidth*binwidth*dat['vmax'][mask]*Sel['f_ran'])
                if(OverdensityCorrection): weight[mask]=weight[mask]/dat['overdensity'][mask]  # overdensity correction if selected
                phi,_,_=np.histogram2d(dat[bandmag][mask], dat_col, bins=bins,  weights=weight[mask])
            else: #if this sample is volume limited with volume Vollim
                weight[mask]=dat['WEIGHT'][mask]/(colbinwidth*binwidth*dat['vollim'][mask]*Sel['f_ran'])
                if(OverdensityCorrection): weight[mask]=weight[mask]/dat['overdensity'][mask]  # overdensity correction if selected
                phi,_,_=np.histogram2d(dat[bandmag][mask], dat_col, bins=bins,  weights=weight[mask])
        
        



        # compute jackknife errors if jackknife indices exist

        njack=1+np.max(dat["ijack"][mask])-np.min(dat["ijack"][mask]) #number of jackknife samples
        print('number of jackknife samples:',njack,' for region:',reg," in range:",np.min(dat["ijack"][mask]),np.max(dat["ijack"][mask]))
        phi_jack=np.zeros((njack,mag_cen.size,col_cen.size),dtype=float)# array in which to store all the jackknife estimates
        if (njack>1):  #Only do jackknife errors if we have jackknife indices otherwise default to Poisson errors
           for ijack in range(np.min(dat["ijack"][mask]), np.max(dat["ijack"][mask]) + 1):
               jjack=ijack-np.min(dat["ijack"][mask]) #offset index so this region starts at zero
               jkmask= (dat["ijack"]!=ijack) & mask  # exlcude one region
               phi_jack[jjack,:,:],_,_=np.histogram2d(dat[bandmag][jkmask], dat[colour][jkmask], bins=bins,  weights=weight[jkmask])
               phi_jack[jjack,:,:]=phi_jack[jjack,:,:]*njack/(njack-1)  # rescale to account for the missing region
           phi_mean=np.mean(phi_jack,axis=0) #compute the mean over the jackknife samples
           phi_err=np.std(phi_jack,axis=0)*np.sqrt(njack-1)  # jackknife rescaling factor as np.std()'s default is ddof=0
           phi_jack=phi_mean,
           phi_low=phi-phi_err
           phi_hi=phi+phi_err
           
            
        else:
           print("Estimating Poisson Errors as Jackknife indices not set")
           weight=weight**2 # For Poisson error= sqrt(Sum w^2)
           phi_err,_=np.histogram2d(dat[bandmag][mask], dat[colour][mask], bins=bins,  weights=weight[mask])
           phi_err=np.sqrt(phi_err)
           phi_low= phi-phi_err
           phi_hi=phi+phi_err

    
    if plot:
        plt.imshow(np.log10(phi), interpolation='none',vmin=-6.0,aspect='auto',extent=(colbins[0],colbins[-1],mag_bins[-1],mag_bins[0]))
        plt.ylabel('$M_r - 5 log h$')
        plt.xlabel('rest frame $G-R$')
        plt.colorbar(orientation='vertical')
        plt.show()

    del weight,phi_err #tidy up
    return phi,phi_low,phi_hi,mag_cen,col_cen   # return the LF and error band of the estimate from the last region
            

#Estimate and plot (with different plotting options) 1/vmax Luminosity function
def lumfun_vmax(dat,regions, bandmag='ABSMAG_RP1', band='r', plot=True, saveplot=False, binwidth=0.25, ratio=False, Vchoice="vmax", Vollim=False, OverdensityCorrection=False, Mstar=-20.97, Logphistar=-2.06, Alpha=-1.28, limits=[]):
    """1/Vmax LF estimator"""
    eps=1.0e-10 #used to avoid divide by zero
    bins = np.arange(-25.0, -10.0, binwidth)
    bin_cen = (bins[:-1] + bins[1:]) / 2.0
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        regmask = (dat['reg']==reg)
        # Selection to remove stars and impose chosen magnitude limit
        mask = (regmask) & (dat['Z'] > Sel['zmin']) & (dat['Z'] < Sel['zmax']) \
        & (dat['rmag'] < Sel['faint'])  & (dat['rmag'] > Sel['bright']) 
        # A weighted histogram using the combined systematics and completeness weight and 1/Vmax
        weight=np.copy(dat['WEIGHT'])# just to intialize 

        
        match Vchoice:
         case 'Veff':
            print('Using Veff_max rather than Vmax in LF estimate.')
            weight[mask]=dat['WEIGHT'][mask]/(binwidth*dat['veff_max'][mask]*Sel['f_ran'])
            phi,binr=np.histogram(dat[bandmag][mask], bins=bins,  weights=weight[mask])
         case 'Vswml':
            print('Using Vswml rather than Vmax in LF estimate.')
            weight[mask]=dat['WEIGHT'][mask]/(binwidth*dat['vswml'][mask]*Sel['f_ran'])
            phi,binr=np.histogram(dat[bandmag][mask], bins=bins,  weights=weight[mask])
         case _: #default case
            if (Vollim==0): #not a volume limited sample
                weight[mask]=dat['WEIGHT'][mask]/(binwidth*dat['vmax'][mask]*Sel['f_ran'])
                if(OverdensityCorrection): weight[mask]=weight[mask]/dat['overdensity'][mask]  # overdensity correction if selected
                phi,binr=np.histogram(dat[bandmag][mask], bins=bins,  weights=weight[mask])
            else: #if this sample is volume limited with volume Vollim
                weight[mask]=dat['WEIGHT'][mask]/(binwidth*dat['vollim'][mask]*Sel['f_ran'])
                if(OverdensityCorrection): weight[mask]=weight[mask]/dat['overdensity'][mask]  # overdensity correction if selected
                phi,binr=np.histogram(dat[bandmag][mask], bins=bins,  weights=weight[mask])
        
        log_phi=np.log10(np.maximum(phi,eps))
        lumden=np.sum((10.0**(-0.4*bin_cen)*phi))*binwidth #luminosity density

        # compute jackknife errors if jackknife indices exist

        njack=1+np.max(dat["ijack"][mask])-np.min(dat["ijack"][mask]) #number of jackknife samples
        if plot: print('number of jackknife samples:',njack,' for region:',reg," in range:",np.min(dat["ijack"][mask]),np.max(dat["ijack"][mask]))
        phi_jack=np.zeros((njack,log_phi.size),dtype=float)# array in which to store all the jackknife estimates
        lumden_jack=np.zeros((njack),dtype=float)# array to store jacknife estimates of the luminosity density
        if (njack>1):  #Only do jackknife errors if we have jackknife indices otherwise default to Poisson errors
           for ijack in range(np.min(dat["ijack"][mask]), np.max(dat["ijack"][mask]) + 1):
               jjack=ijack-np.min(dat["ijack"][mask]) #offset index so this region starts at zero
               #print("ijack",ijack,'jjack',jjack)
               jkmask= (dat["ijack"]!=ijack) & mask  # exlcude one region
               phi_jack[jjack,:],binr=np.histogram(dat[bandmag][jkmask], bins=bins,  weights=weight[jkmask])
               phi_jack[jjack,:]=phi_jack[jjack,:]*njack/(njack-1)  # rescale to account for the missing region 
               log_phi_jack=np.log10(np.maximum(phi_jack[jjack,:],eps))
               lumden_jack[jjack]=np.sum((10.0**(-0.4*bin_cen)*phi_jack[jjack,:]))*binwidth  #luminosity density for jackknife sample
               #plt.plot(bin_cen,log_phi_jack) # plot each jackknife estimate in turn
           phi_mean=np.mean(phi_jack,axis=0) #compute the mean over the jackknife samples
           phi_err=np.std(phi_jack,axis=0)*np.sqrt(njack-1)  # jackknife rescaling factor as np.std()'s default is ddof=0
           lumden_mean= np.mean(lumden_jack) #compute the mean over the jackknife samples
           lumden_err=np.std(lumden_jack)*np.sqrt(njack-1)  # jackknife rescaling factor as np.std()'s default is ddof=0
           log_phi_jack=np.log10(np.maximum(phi_mean,eps))
           #plt.plot(bin_cen,log_phi_jack,linewidth=3) # plot mean of jackknife estimates
           log_phi_low=np.log10(np.maximum(phi-phi_err,eps))
           log_phi_hi=np.log10(np.maximum(phi+phi_err,eps))
           print('luminosity density =', lumden,' +/-', lumden_err, 'in native units of the integral 10^-0.4Mag Phi(Mag) dMag')
           # The following converts to conventional units
           lsol=3.828E+26 # Bolometric luminosity of the sun in Watts 
           flux_nanomaggie = 3.631E-32 # Watts/m^2/Hz
           tenpc = 3.084E+17 # m     10pc in metres (This comes in as absolute magnitude is defined at 10pc)
           match band:
                # from https://svo2.cab.inta-csic.es/theory/fps/index.php?mode=browse&gname=SLOAN&asttyp
                case 'g':
                    lambda_eff=467.178 #nm  Effective wavelength of SDSS g-band filter at z=0
                    msol=5.45   #absolute magnitude of the sun in the zref=0.1 SDSS g-band filter (see https://iopscience.iop.org/article/10.1086/375776/pdf)
                    lsol_nu= 10.0**(-0.4*msol) *1.0E+09 * 4.0*np.pi * tenpc**2  * flux_nanomaggie  #L_nu in W/Hz for the sun in this band
                case 'r':
                    lambda_eff=614.112 #nm  Effective wavelength of SDSS r-band filter at z=0
                    msol=4.76 #absolute magnitude of the sun in the zref=0.1 SDSS r-band filter (see https://iopscience.iop.org/article/10.1086/375776/pdf)
                    lsol_nu= 10.0**(-0.4*msol)*1.0E+09  * 4.0*np.pi * tenpc**2  * flux_nanomaggie  #L_nu in W/Hz for the sun in this band
                    print('r-band lsol_nu=',lsol_nu/1.0E+11,' 10^11 W Hz^-1')
                case 'z':   
                    lambda_eff=892.278 #nm  Effective wavelength of SDSS z-band filter at z=0
                    msol=4.51 #absolute magnitude of the sun in the zref=0.1 SDSS z-band filter (see https://iopscience.iop.org/article/10.1086/375776/pdf)
                    lsol_nu= 10.0**(-0.4*msol)*1.0E+09  * 4.0*np.pi * tenpc**2  * flux_nanomaggie  #L_nu in W/Hz for the sun in this band
                case 'w1':
                    lambda_eff=3400.0 # These w1 band figures are approximately correct but if used we need to find a published reference
                    msol=5.94 
                    lsol_nu= 10.0**(-0.4*msol)*1.0E+09  * 4.0*np.pi * tenpc**2  * flux_nanomaggie  #L_nu in W/Hz for the sun in this band 
           lsol=3.828E+26 # Bolometric luminosity of the sun in Watts      
           freq_nu = (1.1*299792458*10.0**9/lambda_eff) #frequency in Hz in rest frame at z_ref=0.1
           print('effective frequency (at zref=0.1) =',freq_nu/10**14,'10^14 Hz') 
           j_nu=lumden*10**(0.4*msol)
           j_nu_err=lumden_err*10**(0.4*msol)
           nuj_nu=freq_nu*j_nu*lsol_nu/lsol  #compute nu*j_nu and re-express in solar units
           nuj_nu_err=freq_nu*j_nu_err*lsol_nu/lsol
           print('luminosity density  j_nu=', j_nu/10**8, '+/-', j_nu_err/10**8,'10^8 h Lsol,nu/(cMpc)^3') 
           print('luminosity density nu j_nu=',  nuj_nu/10**8, '+/-', nuj_nu_err/10**8,'10^8 h Lsol/(cMpc)^3')
           
            
        else:
           print("Estimating Poisson Errors as Jackknife indices not set")
           weight=weight**2 # For Poisson error= sqrt(Sum w^2)
           phi_err,binr=np.histogram(dat[bandmag][mask], bins=bins,  weights=weight[mask])
           phi_err=np.sqrt(phi_err)
           log_phi_low=np.log10(np.maximum(phi-phi_err,eps))
           log_phi_hi=np.log10(np.maximum(phi+phi_err,eps))
        
        
        # Reference Schechter function from Sam's draft paper Table 1
        Fid=fiducial(band)
        phi_star=Fid["phi_star"]
        alpha=Fid["alpha"]
        mstar=Fid["mstar"]
        l_lstar= 10.0**(0.4*(-bin_cen+mstar))
        phi_sch= phi_star * l_lstar**(1.0+alpha) * np.exp(-l_lstar) *(np.log(10.0)/2.5)
        log_phi_sch = np.log10(phi_sch)
        
        # plot and later superpose the reference
        if plot and not ratio:
            plt.fill_between(bin_cen,log_phi_low,log_phi_hi,color=Sel['col'],alpha=0.5)

        # plot relative to the reference    
        if plot and ratio:
            plt.fill_between(bin_cen,log_phi_low-log_phi_sch,log_phi_hi-log_phi_sch,color=Sel['col'],alpha=0.5)
    

    
    if plot and not ratio:
        plt.plot(bin_cen,log_phi_sch, label='Reference Schechter Function')
        plt.xlabel(r'$M_r - 5 log h$')
        plt.ylabel(r'$log_{10} \phi(M_r)\quad  [mag^{-1} (Mpc/h)^{-3}]$')
        plt.xlim([-26,-7.5])
        plt.ylim([-7,1.0])
        # place some vertical lines on the plot at the positions passed in as limits
        if (len(limits)>0):
            for i in range(0,len(limits)):
                plt.plot(([limits[i],limits[i]]),([-7.0,1.0]))
        #Add label to the legend to indicate what sort of error estimate was used
        handles, labels = plt.gca().get_legend_handles_labels()
        handles.append(plt.Line2D([], [], color='black', linestyle='None'))
        if (njack>1):labels.append("Jackknife errors")
        else: labels.append("Poisson errors")
       
        
        plt.legend(handles, labels)
        plt.show()
        if saveplot:
            spath = './graphs/global_LF.pdf'
            plt.savefig(spath)

    if plot and ratio:
        plt.xlabel(r'$M_r - 5 log h$')
        plt.ylabel(r'$log_{10} \phi(M_r)/\phi_{ref}(M_r) \quad  [mag^{-1} (Mpc/h)^{-3}]$')
        plt.xlim([-25,-9])
        plt.ylim([-0.3,+0.5])
        plt.show()
        

    del weight,log_phi_sch,l_lstar,phi_sch,phi,phi_err #tidy up
    return log_phi,log_phi_low,log_phi_hi,bin_cen   # return the LF and error band of the estimate from the last region
    



#Plot SWML Luminosity function   (Uses method from Eftathiou, Ellis and Petersen 1988 MNRAS 232,431 [EEP])
def lumfun_swml(dat,regions,log_phi_guess,magbins,band='r'):
    """SWML LF estimator"""
    #
    extra_plots=False
    
    # Compute luminosity density of the input LF which will be used for the normalization
    lumden=np.sum((10.0**(-0.4*magbins)*(10.0**log_phi_guess)))

    
    if "vswml" not in dat.colnames:
        dat.add_column(Column(name='vswml', data=np.zeros(dat['Z'].size)))#place holder into which to load vswml for each galaxy
    # Array for denominator in EEP expression Eqn(2.12), which is a kind of effective volume
    vswml=np.zeros(magbins.size)
    # Array for the faint and bright absolute magnitude limits at each galaxy redshift
    absmag_faint=np.zeros(dat['Z'].size) 
    absmag_bright=np.zeros(dat['Z'].size) 
    # Array for the cumulative LF brighter than the faint limit at each galaxy redshift
    phi_cuml_gal=np.zeros(dat['Z'].size)   
    log_phi_cuml_gal=np.zeros(dat['Z'].size)   # and for the log version
    hramp=np.zeros(dat['Z'].size) #array for the ramp function h(L_min<L<L_max)
    
    # Various bin definitions: We need the bin edges that correspond to specified bin centres
    n=magbins.size-1 #index of last element in magbins[]
    first_edge=np.array(1.5*magbins[0]-0.5*magbins[1],ndmin=1)
    last_edge=np.array(1.5*magbins[n]-0.5*magbins[n-1],ndmin=1)
    magbins_faint_edge=np.concatenate(((0.5*(magbins[1:]+magbins[:-1])),last_edge),axis=None) #faint edge of bins used in cumulative LF
    bin_edges=np.concatenate((first_edge,(0.5*(magbins[1:]+magbins[:-1])),last_edge),axis=None) #bin_edges used by np.histogram()
    bin_width=magbins[1]-magbins[0]
    halfbin=0.5*bin_width
    print('bin width',bin_width)
    
    plt.plot(magbins,log_phi_guess,linewidth=0.75,color='black',label='$1/V_{max}$') # plot the starting LF for comparison
    #Loop over regions making separate estimates
    for reg in regions:
        Sel=selection(reg) #load selection parameters and k-corrections for this region
        kcorr_r  = DESI_KCorrection(band='R', file='jmext', photsys=reg)
        
        regmask=(dat['reg']==reg) #select objects in this region
        mask = (regmask) & (dat['Z'] > Sel['zmin']) & (dat['Z'] < Sel['zmax']) \
        & (dat['rmag'] < Sel['faint'])  & (dat['rmag'] > Sel['bright']) #satisfying the selection cuts
        print('number in full sample:',np.count_nonzero(mask))
  
        # Compute the count of galaxies in each absolute magnitude bin -- remains fixed in each iteration
        count,bins = np.histogram(dat['ABSMAG_RP1'][mask], bins=bin_edges, weights=dat['WEIGHT'][mask])
        bin_indx=np.digitize(dat['ABSMAG_RP1'][mask],bin_edges,right=False)-1   # index of the bin each object is counted in
        bin_indx = np.clip(bin_indx, 0, len(bin_edges) - 2) # avoid rounding error edge cases generating an out of bounds index

      
        # Compute the absolute faint magnitude limit at the redshift of the galaxy using its k-correction
        absmag_faint[mask] = k.ABSMAG(Sel['faint'],dat['Z'][mask],dat['REST_GMR_0P1'][mask],kcorr_r,Sel['Qevol'],zcos=dat['Zcos'][mask])  
        # Compute the absolute bright magnitude limit at the redshift of the galaxy using its k-correction
        absmag_bright[mask] = k.ABSMAG(Sel['bright'],dat['Z'][mask],dat['REST_GMR_0P1'][mask],kcorr_r,Sel['Qevol'],zcos=dat['Zcos'][mask])  
        if extra_plots:
            plt.scatter(dat['Z'][mask],absmag_faint[mask], marker='.', linewidths=0, s=0.25, alpha=0.5,label='faint') # quick look to see if reasonable
            plt.scatter(dat['Z'][mask],absmag_bright[mask], marker='.', linewidths=0, s=0.25, alpha=0.5,label='bright') # quick look to see if reasonable
            plt.xlabel('z')
            plt.ylabel('Absmag (faint/bright limit)')
            plt.legend()
            plt.show()
    
        # Start iteration begining with the guess that was supplied 
        phi1=10.0**log_phi_guess   # first guess
        phi0=np.zeros(phi1.size)   # array for previous iteration
        eps=0.1*bin_width # a value smaller than the magnitude bin width. Used to select individual bins and avoid rounding error problems
        tol=0.01 # fractional tolerance allowed in LF estimate
        tolabs=1.0e-09 #additional absolute tolerance allowed in LF estimate
        i=-1 # iteration counter
        imax=12
        while  ( (np.any(np.abs(phi1-phi0)>tol*phi1+tolabs)) & (i<imax)):   #iterate until all bins have converged to tolerance tol
            i+=1
            phi0[:]=phi1 #update last iteration to current estimate by copying values 
            phi_cuml= np.cumsum(phi1)*bin_width #cumulative luminosity above faintest bin edge
            log_phi_cuml=np.log10(np.maximum(phi_cuml,1.0e-10))
            # now need to interoplate to the faint & bright absmag limit at the redshift of each selected galaxy
            #linear interpolation
            phi_cuml_gal[mask]=np.interp(absmag_faint[mask], magbins_faint_edge,phi_cuml) \
                              -np.interp(absmag_bright[mask],magbins_faint_edge,phi_cuml)     
           
            
            log_phi_cuml_gal[mask]=np.log10(phi_cuml_gal[mask]) 

            for absmag in magbins: # loop over the LF bins
                magmask= (np.abs(absmag-magbins)<eps) #mask to select the single LF absmag bin we are going to update
                
                #mask to select galaxies in each range of the H-function!!!
                hramp=np.zeros(dat['Z'].size) # default value
                halfbin=0.5*bin_width
                galmask= (mask) & (absmag<absmag_faint+halfbin) & (absmag>absmag_faint-halfbin) 
                hramp[galmask]= (absmag_faint[galmask]-absmag)/bin_width+0.5 #faint ramp from 0 to 1
                galmask= (mask) & (absmag<absmag_faint-halfbin) & (absmag>absmag_bright+halfbin) 
                hramp[galmask]= 1.0 #plateau at 1
                galmask= (mask) & (absmag<absmag_bright+halfbin) & (absmag>absmag_bright-halfbin) 
                hramp[galmask]= (absmag-absmag_bright[galmask])/bin_width+0.5 #bright ramp from 1 to 0
                galmask= (mask) & (absmag<absmag_faint+halfbin)# & (absmag>absmag_bright-halfbin) #mask to select all galaxies to sum over
                        #i.e. all those at redshifts for which the bright/faint limit is brighter/fainter than the bin value
                vswml[magmask]=np.sum((dat['WEIGHT'][galmask]*hramp[galmask]/phi_cuml_gal[galmask])) #denominator of EEP Eqn(2.12)
                if ((count[magmask]>0) & (vswml[magmask]>0) ):
                    phi1[magmask]=count[magmask]/(bin_width*vswml[magmask]) # EEP Eqn(2.12) for bins that have data
                    
            fac=lumden/np.sum((10.0**(-0.4*magbins)*phi1)) # luminosity density ratio
            print('region:',reg,': luminosity density correction factor:',fac)
            phi1=phi1*fac
            vswml=vswml/(fac*Sel['f_ran']) 
            log_phi=np.log10(np.maximum(phi0,1.0e-10))

        # Once converged store the Vswml for each galaxy and plot the LF
        dat['vswml'][mask]=vswml[bin_indx]
    
        log_phi=np.log10(np.maximum(phi1,1.0e-10))
        print('converged after',i,' iterations or reached maximum',imax)
        plt.plot(magbins,log_phi,label='SWML i={} ({})'.format(i, reg),color=Sel['col'])

      
    # Reference Schehcter function from Sam's draft paper Table 1
    Fid=fiducial(band)
    phi_star=Fid['phi_star']
    alpha=Fid['alpha']
    mstar=Fid['mstar']
    l_lstar= 10.0**(0.4*(-magbins+mstar))
    phi_sch= phi_star * l_lstar**(1.0+alpha) * np.exp(-l_lstar) *(np.log(10.0)/2.5)
    log_phi_sch = np.log10(phi_sch)
    plt.plot(magbins,log_phi_sch, label='Reference Schechter Function')

    plt.xlabel(r'$M_r - 5 log h$')
    plt.ylabel(r'$\phi(M_r)\quad  [mag^{-1} (Mpc/h)^{-3}]$')
    plt.xlim([-26,-7.5])
    plt.ylim([-7.0,1.0])
    plt.legend()
    
    spath = './graphs/SWML_LF.pdf'
    plt.savefig(spath)
    plt.show()

    del phi0,phi1,count,absmag_faint,phi_cuml,vswml,mask,regmask,magmask,galmask,bin_indx
    return log_phi,magbins





#  Generate a random catalogue with no clustering and specified LF
#  **Haven't checked that it get things right to within one bin width**
def makefake(reg,nran):
    """ make a random catalogue.  **Needs to be checked**"""
    Sel=selection(reg) 
    #Generate points in spherical shell with chosen [zmin,zmax] 
    rmin=cosmo.comoving_distance(Sel['zmin']).value
    rmax=cosmo.comoving_distance(Sel['zmax']).value
    Qevol=Sel['Qevol']
    print('Generating Randoms')
    # start by generating in a cube
    x=2.0*rmax*(np.random.rand(nran)-0.5)
    y=2.0*rmax*(np.random.rand(nran)-0.5)
    z=2.0*rmax*(np.random.rand(nran)-0.5)
    r=np.sqrt(x**2+y**2+z**2)
    mask = (r<rmax) & (r>rmin)  #keep if within the shell

    #find redshift for each retained position
    def distance(z,aux):
        distance=cosmo.comoving_distance(z).value
        return distance


    zmins=Sel['zmin']*np.ones(r.size)
    zmaxs=Sel['zmax']*np.ones(r.size)
    aux=np.zeros(r.size)
    zred=np.zeros(r.size)
    eps=0.00001
    zred[mask]=root_itp(distance,aux[mask],r[mask],eps,zmins[mask],zmaxs[mask])

    #Generate absolute magnitudes from a Schechter function
    bin_cen=np.linspace(-24.0,-10.0,4000)
    bin_width=bin_cen[1]-bin_cen[0]
    # McNaught-Roberts reference Schechter function from Section 3.1
    phi_star=10.0**(-2.01)
    alpha=-1.25
    mstar=-20.89
    l_lstar= 10.0**(0.4*(-bin_cen+mstar))
    phi_sch= phi_star * l_lstar**(1.0+alpha) * np.exp(-l_lstar) *(np.log(10.0)/2.5)
    #phi_sch=np.exp(-32.0*(np.log10(l_lstar*10.0))**2)  # Gaussian LF
    phi_cuml= np.cumsum(phi_sch)*bin_width # cumulative luminosity above faintest bin edge
    print('phi cumulative range',phi_cuml[0],phi_cuml[-1])
    log_phi_cuml=np.log10(np.maximum(phi_cuml,1.0e-10))


    
    def phi_cumulative(absmag,aux):
         log_phi_cumulative=np.interp(absmag,bin_cen,log_phi_cuml)#1/2 bin shift?  but bins tiny :) 
         phi_cumulative=10.0**log_phi_cumulative        
         return phi_cumulative
 



    # target cumulative phi uniformly distributed over the full range
    phi_cuml_target=np.random.rand(nran)*(phi_cuml[-1]-phi_cuml[0]) + phi_cuml[0]
    phi_cuml0=-24.0*np.ones(r.size) # bounds on roots
    phi_cumlf=-10.0*np.ones(r.size)
    eps=eps*phi_cuml[-1]
    absmag=root_itp(phi_cumulative,aux,phi_cuml_target,eps,phi_cuml0,phi_cumlf)



    #Compute apparent magnitudes assuming fixed colour k-corretion
    kcorr_r  = DESI_KCorrection(band='R', file='jmext', photsys='N')
    kcorr_g  = DESI_KCorrection(band='G', file='jmext', photsys='N')
    #rest_GMR=1.0*np.ones(r.size) #assign rest frame colour
    rest_GMR=0.5+0.25*np.random.normal(size=r.size) #assign rest frame colour
    rmag=np.zeros(r.size)
    gmr=rest_GMR-kcorr_r.k(zred,rest_GMR)+kcorr_g.k(zred,rest_GMR)
    # ABSMAG_R= appmag -DMOD  -kcorr_r.k(z, rest_GMR) +Qevol*(z-0.1) 
    def APPMAG(absmag,z,rest_GMR,kcorr_r,Qevol):
        DMOD=25.0+5.0*np.log10(cosmo.luminosity_distance(z).value) 
        APPMAG =  absmag +DMOD  +kcorr_r.k(z, rest_GMR) -Qevol*(z-0.1)
        return APPMAG
    
    rmag[mask]=APPMAG(absmag[mask],zred[mask],rest_GMR[mask],kcorr_r,Sel['Qevol'])    

    #Reject objects outside apparent magnitude range and save/return remaining catalogue
    fmask= (mask) & (rmag<Sel['faint']) & (rmag>Sel['bright'])

    plt.hist(absmag[fmask],bins=20)
    plt.xlabel('absmag')
    plt.show()
    plt.hist(zred[fmask],bins=20)
    plt.xlabel('z')
    plt.show()

    plt.scatter(zred[fmask],rmag[fmask])
    plt.ylabel('absmag')
    plt.xlabel('z')
    plt.show()

    #

    reg=np.full(zred.size,'N')
    weight=np.full(zred.size,1.0)
    dat = Table([absmag[fmask], zred[fmask], rest_GMR[fmask], rmag[fmask], gmr[fmask], reg[fmask], weight[fmask]], names=('ABSMAG_RP1', 'Z', 'REST_GMR_0P1', 'rmag', 'gmr_obs', 'reg', 'WEIGHT'), meta={'name': 'mock data'})
    dat.info('stats')
    return dat

#Computes a V_eff for each galaxiy that can be used in place V_max in LF and other weighted estimates.

# The basic idea is V_eff= integral  Delta(z) dV/dz  dz  where the overdensity Delta(z) is estimated 
# by making clones of galaxies and redistributing them within their V_max volume to define a smooth dN/dz
# from which can be compared with the actual dN/dz to define the run overdensity with redshift.
#





#Computes a V_eff for each galaxiy that can be used in place V_max in LF and other weighted estimates.

# The basic idea is V_eff= integral  Delta(z) dV/dz  dz  where the overdensity Delta(z) is estimated 
# by making clones of galaxies and redistributing them withing their V_max volume to define a smooth dN/dz
# from which can be compared with the actual dN/dz to define the run of overdensity with redshift.
# This version uses bins uniformly spaced in log(vol(<z)).

def compute_veff_logspacing(dat,regions):
    """Compute Veff using log-spaced distance bins (preferred)"""
    #Seemed to work better (larger p-values) before the weigths dat['WEIGHT'] were inserted.
    #But actually that should happen as it is the weigthed Veff/Veff,max that should be uniform
    #not the unweighted one we are testing.

    # To Do:
    #    i) A rebinned density versus redshift plot to monitor convergence 
    #   ii) A measure of convergence
    #

    #We are using V as the radial coordinate with V=0 corresponding to vmin_sample.
    #But the dat['v'] value of each galaxies is relative to its own dat['vmin'] which for some of the bright galaxies
    #can be greater than vmin_sample.
    #So for our V coordinate we have add back on dat['vmin'] and subtract vmin_sample
    # Then we also have to take account dat['vmin'] >vmin_sample when placing their clones and computing their final v_eff,max.

    # Set up arrays into which we will put the values per galaxy
    veff=np.zeros(dat['Z'].size)
    veff_max=np.zeros(dat['Z'].size)
    ratio=np.zeros(dat['Z'].size)
    dat.add_column(Column(name='Delta', data=np.ones(dat['Z'].size) )) #Overdensity for each galaxy initialised to uniform density 
    #dat.add_column(Column(name='veff', data=veff))
    #dat.add_column(Column(name='veff_max', data=veff_max))

    nsamp=4.0 #over sampling factor
    nbins=2000 #number of volume bins
    nzbins=20 #number of redshift bins (just for plots)
    logvmin=np.log10(1.0e-08) # For the logarithmic binning scheme this is the minimum of the range of Log10(Volume). Volume in (Gpc/h)^3

    for reg in regions:           #Do regions separately (Would have to define volume bins differently to merge)
      print('starting region ',reg)
      regmask=(dat['reg']==reg)#mask to select objects in specified region

      Sel=selection(reg)
      #minimum vmin for the whole selected sample. We just consider volume above this vmin and work in bins of that covering 0 to vmax-vmin
      vmin_sample=Sel['area']*(4.0*np.pi/3.0)*(cosmo.comoving_distance(Sel['zmin']).value)**3 
      vmax_sample=Sel['area']*(4.0*np.pi/3.0)*(cosmo.comoving_distance(Sel['zmax']).value)**3 - vmin_sample
      logvbins=np.linspace(logvmin,np.log10(vmax_sample),nbins) # log volume bin edges
      vbins=10.0**logvbins #edges of bins in the volume coordinate 
      vbins[0]=0.0  # but make very first bin edge exactly zero  
      vbin_width= vbins[1:]  - vbins[:-1] # bin volumes
      vbin_cen=(vbins[:-1]+vbins[1:])/2.0 #volume bin centres
      Delta_vbin=np.ones(vbin_cen.size)  #Overdensity in each volume bin initialised to uniform density
            
      v=np.zeros(dat['Z'].size)          #initialise array for random volume values for each galaxy 
      zbins=np.linspace(Sel['zmin'],Sel['zmax'],nzbins) # zbin edges (used for plots)
      zbin_cen=(zbins[:-1]+zbins[1:])/2.0 #zbin centres

      # For top axis of some plots we set up a grid of redshift tick marks and compute their volume coordinate
      zgrid=np.linspace(0.002,Sel['zmax'],6)
      zgrid_strings = ["%.1f" % number for number in zgrid] #convert to strings rounded to 1 decimal place
      vgrid=Sel['area']*(4.0*np.pi/3.0)*(cosmo.comoving_distance(zgrid).value)**3 - vmin_sample

      #Check that data values are all in expected ranges
      vcheck=  vmax_sample-dat['v'][regmask]
      if (np.min(vcheck)<0): print('ERROR: object with V>V_max')
      vcheck=  vbins[nbins-1]- (dat['v'][regmask]+dat['vmin'][regmask]-vmin_sample)
      if (np.min(vcheck)<0): print('ERROR: object with V+vmin-vmin_sample> largest vbin edge')
      vcheck=  (dat['v'][regmask]+dat['vmin'][regmask]-vmin_sample)
      if (np.min(vcheck)<0): print('ERROR: object with V+vmin<vmin_sample')
      vcheck=  (dat['vmin'][regmask]-vmin_sample)
      if (np.min(vcheck)<0): print('ERROR: object with vmin<vmin_sample')
      zcheck=  (dat['zmin'][regmask]-Sel['zmin'])
      if (np.min(zcheck)<0): print('ERROR: object with zmin<zmin_sample')

      # Plot the number of galaxies per  bin 
      vhist_dat,vbinss=np.histogram((dat['v'][regmask]+dat['vmin'][regmask]-vmin_sample),bins=vbins,weights=dat['WEIGHT'][regmask]) #data histogram in volume coordinate bins
      zhist_dat,zbinss=np.histogram(dat['Z'][regmask],bins=zbins,weights=dat['WEIGHT'][regmask])



      # Set up redshift labels for the top axis
      ax = host_subplot(211)
      ax2 = ax.twin()
      ax2.set_xlabel('$z$')    
      ax2.xaxis.set_label_position('top') 
      ax2.set_xticks(vgrid,labels=zgrid_strings)   
      ax.plot(vbin_cen,np.log10(np.maximum(vhist_dat,1.0e-10)))
      plt.xlim([0,vmax_sample])  
      plt.ylim([0,6.0])
      plt.xlabel('$V /(Mpc/h)^3$')
      plt.ylabel('$log_{10}$ N(V)')
      ax3 = host_subplot(212)
      ax3.plot(zbin_cen,np.log10(np.maximum(zhist_dat,1.0e-10)))
      plt.xlabel('$z$')
      plt.ylabel('$log_{10}$ N(z)')
      plt.show()

      n=np.zeros(dat['Z'].size, dtype=int)        #initialise number of clones of each galaxy to zero
      iv=np.zeros(dat['Z'].size, dtype=int)       
      iv[regmask]=np.digitize(dat['v'][regmask]+dat['vmin'][regmask]-vmin_sample,vbins)-1 #find the volume bin index for each galaxy  

      # Set up redshift labels for the top axis
      ax = host_subplot(111)
      ax2 = ax.twin()
      ax2.set_xlabel('$z$')    
      ax2.xaxis.set_label_position('top') 
      ax2.set_xticks(vgrid,labels=zgrid_strings)  


      for j in range(10): #loop until Deltas converge within Poisson Errors???? -- just loops 6 times for now
        nmean=nsamp*dat['WEIGHT']/dat['Delta'] #mean number of times to redistribute each galaxy

        n[regmask]=np.floor(nmean[regmask]).astype(int) #Round down to the nearest integer
        mask= (np.random.uniform(size=dat['Delta'].size) < nmean-n) #Choose with probability equal to how much nmean exceeds n those for which n is to be increased by 1
        cmask=mask&regmask #combined mask for region and those needing extra increment 
        n[cmask] += 1 # increment if nmean>n with probability such that <n>=nmean for those in the region
        nmax=n.max() #  the maximum number of times any galaxy will be cloned
        vhist=np.zeros(vhist_dat.size) # initialize vhist histogram of the number of clones in each volume bin
        for i in range(nmax): #loop over the maximum number of times we need to clone any galaxy
            mask= (i<n) #add a clone of all the galaxies that need i or more clones (remember i starts from 0)
            cmask=mask&regmask #combined region and those needing incrementing mask
            nclones=np.count_nonzero(cmask) #this is the total number of galaxies we are cloning on this pass
            # print('pass:',i+1,'of',nmax,' extra clones added:',nclones)
            v[cmask]=dat[cmask]['vmax']*np.random.uniform(size=nclones)# distribute each clone uniformly within its vmax
            hist,vbinss=np.histogram(v[cmask]+dat[cmask]['vmin']-vmin_sample,bins=vbins) #bin the clones in volume coordinate bins
            vhist += hist  # increment the histogram with the clones from this pass
        # Now we have cloned and binned all the galaxies we can compute the overdensity Delta in each volume coordinate bin    
        binmask = (vhist>0)  #mask to avoid divide by zero in any bin with no clones 
        Delta_vbin[binmask]=nsamp*vhist_dat[binmask]/vhist[binmask] #overdensity relative to clones
        print('Volume weight Mean Delta_vbin:',np.sum(Delta_vbin*vbin_width)/np.sum(vbin_width))
        Delta_vbin=Delta_vbin/(np.sum(Delta_vbin*vbin_width)/np.sum(vbin_width)) #Renormalize the mean which is necessary as <nmean>.ne.nsamp as <1/Delta>.ne.1
        print('Normalized Volume weight Mean Delta_vbin:',np.sum(Delta_vbin*vbin_width)/np.sum(vbin_width))
        print('RMS Delta:',np.sqrt(np.mean(((Delta_vbin-np.mean(Delta_vbin))**2))))
        plt.plot(vbin_cen,Delta_vbin,label=str(j))# plot overdensity at this iteration  
        dat['Delta'][regmask]=Delta_vbin[iv[regmask]] # update each galaxy's overdensity (for galaxies in the region)

        #Form the cumulative sum of V_eff up to the bin edges vbin. This is exactly what we need for interpolation.
        veff_bin=np.concatenate((np.array([0.0]),np.cumsum(Delta_vbin*vbin_width)))# cumulative distribution including 0 at first bin edge

        # The first two expressions below would be right if dat['vmin']= vmin_sample but for those with dat['vmin']>vmin_sample we have to make a correction
        veff[regmask]    =np.interp(dat['v'][regmask]   +dat['vmin'][regmask]-vmin_sample, vbins,veff_bin) #For each galaxy interpolate veff from the cumulative binned values
        veff_max[regmask]=np.interp(dat['vmax'][regmask]+dat['vmin'][regmask]-vmin_sample, vbins,veff_bin) #The same for each galaxies Vmax value
        mask=(dat['vmin']>vmin_sample)
        cmask=mask & regmask  #combined mask for those in the region needing their v_eff correcting as dat['vmin']>vmin_sample
        veff[cmask]    =veff[cmask]    - np.interp(dat['vmin'][cmask]-vmin_sample, vbins,veff_bin)
        veff_max[cmask]=veff_max[cmask]- np.interp(dat['vmin'][cmask]-vmin_sample, vbins,veff_bin)  
        #
        plt.scatter(dat['v'][regmask],veff[regmask]-dat['v'][regmask], s=0.25)
        # Go back and do next iteration    
      #
      #Finish off the plot to see how well convergence has worked
      plt.xlim([0,vmax_sample])
      plt.ylabel('$V_{eff} -V$')
      plt.xlabel('$V$')
      ax.legend(loc='upper left')
      plt.show()
    
      # Plot of Delta versus absolute magnitude and Delta versus redshift which should enable understanding of how this LF estimate differs from 1/Vmax
      plt.scatter(dat['ABSMAG_RP1'][regmask],dat['Delta'][regmask],marker='.', linewidths=0, s=0.25, alpha=0.5, label=reg, color=Sel['col'])
      plt.xlabel(r'$M_r-5 \log h$')
      plt.ylabel(r'$\Delta$')
      plt.ylim([0.0,6.0])
      plt.legend()
      plt.show()
    
      plt.scatter(dat['Z'][regmask],dat['Delta'][regmask],marker='.', linewidths=0, s=0.25, alpha=0.5, label=reg, color=Sel['col'])
      plt.xlabel(r'z')
      plt.ylabel(r'$\Delta$')
      plt.ylim([0.0,6.0])
      plt.legend()
      plt.show()

    # Store the veff and veff_max values that are returned and look at their stats
    dat['veff']=veff
    dat['veff_max']=veff_max
    dat.info('stats')  

    # This was meant to be test of V_eff/V_eff,max is more uniform than V/V_max but to do that it needs to take account the weights but currently does not.
    ratio[regmask]=dat['v'][regmask]/dat['vmax'][regmask]
    plt.hist(ratio[regmask], bins=nbins, label='$V/V_{max}$',histtype='step')
    print('V/V_max uniformity',stats.kstest(ratio[regmask],'uniform'))
    ratio[regmask]=dat['veff'][regmask]/dat['veff_max'][regmask]
    plt.hist(ratio[regmask], bins=nbins, label='$V_{eff}/V_{eff,max}$',histtype='step')
    print('V_eff/V_eff,max uniformity',stats.kstest(ratio[regmask],'uniform'))
    plt.xlabel('$V_{eff}/V_{eff,max}$')
    plt.xlim([0,1.0])
    plt.legend()
    plt.show()
    
    # Plot of Delta versus absolute magnitude and Delta versus redshift which should enable understanding of how this LF estimate differs from 1/Vmax
    plt.scatter(dat['ABSMAG_RP1'][regmask],dat['Delta'][regmask],marker='.', linewidths=0, s=0.25, alpha=0.5, label=reg, color=Sel['col'])
    plt.xlabel(r'$M_r-5 \log h$')
    plt.ylabel(r'$\Delta$')
    plt.ylim([0.0,6.0])
    plt.legend()
    plt.show()
    
    plt.scatter(dat['Z'][regmask],dat['Delta'][regmask],marker='.', linewidths=0, s=0.25, alpha=0.5, label=reg, color=Sel['col'])
    plt.xlabel(r'z')
    plt.ylabel(r'$\Delta$')
    plt.ylim([0.0,6.0])
    plt.legend()
    plt.show()
    
    
    return 



# Read John Moustakas's Fast Spec Catalogue
def read_fsf(fpath):
    """Read John Moustakas' FastSpecFit catalogue"""
    print('Reading John Moustakas FSF catalogue {}...'.format(fpath))
    fsf = Table.read(fpath)

    mask = (fsf['FLUX_R']>0.0) & (fsf['FLUX_G']>0.0) # remove objects with non-positive flux
    fsf = fsf[mask]    
    #define magnitudes and colours with names compatible with colour_lookup.py
    fsf['REST_GMR_0P1']=fsf['ABSMAG01_SDSS_G']-fsf['ABSMAG01_SDSS_R']
    fsf['RMAG_DRED']  = 22.5 - 2.5*np.log10(fsf['FLUX_R'])
    fsf['GMAG_DRED']  = 22.5 - 2.5*np.log10(fsf['FLUX_G'])
    fsf['gmr_obs']    = fsf['GMAG_DRED'] - fsf['RMAG_DRED']
    #limit redshifts and extreme colours
    mask =  (fsf['Z']>0.01) &  (fsf['Z']<0.6) & (fsf['REST_GMR_0P1']>-0.25) & (fsf['REST_GMR_0P1']<1.5)
    fsf=fsf[mask]
    #define distance modulus and the k-corrections we will fit
    fsf['DISTMOD']    = 25.0+5.0*np.log10(cosmo.luminosity_distance(fsf['Z']).value) 
    fsf['KR_DERIVED']  = fsf['RMAG_DRED'] - fsf['DISTMOD'] - fsf['ABSMAG01_SDSS_R'] 
    fsf['KG_DERIVED']  = fsf['GMAG_DRED'] - fsf['DISTMOD'] - fsf['ABSMAG01_SDSS_G'] 

    return fsf

def remap_rmags(dat,colcut=0.8,plot=True):
    """Remove bias between N and S bright red galaxy magnitudes"""
    # Compare the N/S distributions of absolute magnitude for red galaxies
    smask=(dat['PHOTSYS']=='S') & (dat['REST_GMR_0P1']>colcut)
    shist,bins=np.histogram(dat['ABSMAG_RP1'][smask], bins=1000)
    binwidth=bins[1]-bins[0]
    binc=bins[1:]-0.5*binwidth
    shist=shist/(binwidth*smask.sum()) # normalize
    nmask=(dat['PHOTSYS']=='N') & (dat['REST_GMR_0P1']>colcut)
    nhist,bins=np.histogram(dat['ABSMAG_RP1'][nmask], bins=bins)
    nhist=nhist/(binwidth*nmask.sum()) # normalize

    plt.plot(binc,shist,label='S red galaxies',color='red')
    plt.plot(binc,nhist,label='N red galaxies',color='blue')
    plt.legend()
    plt.ylim([0.0,1.0])
    plt.xlim([-25,-10])
    plt.xlabel('M_R')
    plt.ylabel('P(M_R)')
    plt.show()
    
    # Form cumulative probability distributions 
    scum=np.cumsum(shist)*binwidth
    ncum=np.cumsum(nhist)*binwidth
    plt.plot(binc,scum,label='S red galaxies',color='red')
    plt.plot(binc,ncum,label='N red galaxies',color='blue')
    plt.legend()
    plt.ylim([0.0,1.0])
    plt.xlim([-25,-10])
    plt.xlabel('M_R')
    plt.ylabel('P(<(M_R))')
    plt.show()
        
    # For a given S G-R find the N G-R that has the same cumulative probability
    cprob=np.interp(dat['ABSMAG_RP1'][smask],binc,scum) # find cumulative probability from the N distribution
    newabsmag=np.interp(cprob,ncum,binc) # find absmag corresponding to the N cumulative probability
    
    # Use this absmag to define a new r-band absolute magnitude that will produce the required absolute magnitude
    magdiff=dat['ABSMAG_RP1'][smask]-newabsmag 
    magdiff_max=np.amax(magdiff)
    magdiff_min=np.amin(magdiff)
    print('Maximum and minimum magnitude difference substracted from S to debias photometry:',magdiff_max,magdiff_min)
    if (plot):
        print('Show mag shifts including those that are capped.')
        plt.scatter(magdiff,newabsmag+magdiff,color='black',marker=',',lw=0,s=1,alpha=0.01,label=r'-0.35<$\Delta M_r>0.0$')
        # Extreme positive values
        emask=(magdiff>0.0)
        plt.scatter(magdiff[emask],newabsmag[emask]+magdiff[emask],marker=',',lw=0,s=1,alpha=0.01,color='blue',label=r'$\Delta M_r>0$')
        #print('extreme positive(magdiff,newabsmag):',magdiff[emask],newabsmag[emask])
         # Extreme negative values
        emask=(magdiff<-0.35)
        #print('extreme negative(magdiff,newabsmag):',magdiff[emask],newabsmag[emask])
        plt.scatter(magdiff[emask],newabsmag[emask]+magdiff[emask],marker=',',lw=0,s=1,alpha=0.01,color='red',label=r'$\Delta M_r<-0.35$')
        plt.ylabel(r'Original $M_r$')
        plt.xlabel(r'$\Delta M_r$')
        plt.legend()
        plt.show()
    #
    #Cap the extreme values
    #Capping at -0.35 has no effect as there aren't any that extreme
    #Capping at 0 is essentially the same as not correcting galaxies fainter than -19.5 (it is better than an explicit magnitude cut as it avoids any offset at the join)
    magdiff=np.clip(magdiff,-0.35,0.0) #avoid bizzare extreme values
    magdiff_max=np.amax(magdiff)
    magdiff_min=np.amin(magdiff)
    print('After clipping: Maximum and minimum magnitude difference substracted from S to debias photometry:',magdiff_max,magdiff_min)
    plt.hist(magdiff,bins=100)
    plt.xlabel(r'$\Delta M_r$')
    plt.show()
    #Update the absolute magnitude and the corresponding apparent magntudes to keep the colours unchanged
    dat['ABSMAG_RP1'][smask]=newabsmag
    dat['rmag'][smask]=dat['rmag'][smask]-magdiff
    dat['gmag'][smask]=dat['gmag'][smask]-magdiff
    print('**Should also update apparent magnitudes and fluxes in other bands if they are to be used')
   
    
    # Replot overall
    shist,bins=np.histogram(dat['ABSMAG_RP1'][smask], bins=500)
    binwidth=bins[1]-bins[0]
    binc=bins[1:]-0.5*binwidth
    shist=shist/(binwidth*smask.sum()) # normalize
    nhist,bins=np.histogram(dat['ABSMAG_RP1'][nmask], bins=bins)
    nhist=nhist/(binwidth*nmask.sum()) # normalize

    plt.plot(binc,shist,label='S red galaxies',color='red')
    plt.plot(binc,nhist,label='N red galaxies',color='blue')
    plt.legend()
    plt.ylim([0.0,1.0])
    plt.xlim([-25,-10])
    plt.xlabel('G-R')
    plt.ylabel('P(G-R)')
    plt.show()

    if (plot):
      print('Plots for individual redshift slices')
      for zbin in np.linspace(0.0,0.5,5):
        
        # Compare the revised N/S distributions of rest frame colour
        mask=smask & (dat['Z']>zbin) &  (dat['Z']<zbin+0.1)
        shist,bins=np.histogram(dat['ABSMAG_RP1'][mask], bins=500)
        binwidth=bins[1]-bins[0]
        binc=bins[1:]-0.5*binwidth
        shist=shist/(binwidth*mask.sum()) # normalize
        mask=nmask & (dat['Z']>zbin) &  (dat['Z']<zbin+0.1)
        nhist,bins=np.histogram(dat['ABSMAG_RP1'][mask], bins=bins)
        nhist=nhist/(binwidth*mask.sum()) # normalize

        plt.plot(binc,shist,label='S z='+str(zbin),color='red')
        plt.plot(binc,nhist,label='N z='+str(zbin),color='blue')
        plt.legend()
        plt.ylim([0.0,3.5])
        plt.xlim([-25,-10])
        plt.xlabel('G-R')
        plt.ylabel('P(G-R)')
        plt.show()
    
    return dat

def remapfsf_rmags(fsf,plot=True):
  
    """Remap FSF resframe colour and absolute magnitude to remove the bias between the N and S restframe colour distribution"""
    #For the North map the R magnitudes (absolute and apparent) to change the absolute magnitude distribution to agree with he South
    # Rationale:  The rest frame colour distributions in N and S ought to agree. The fact that thye don't could be due not knowing one 
    # of the filter curves sufficiently acuurately this then causes the fitted SED to be biased to compensate and hence the inferred rest
    # frame colour to be wrong. Here we assume the filters for the S (DECaLS) to be correct and attempt to debias the N restfame colours and r-band
    # absolute magnitudedso as to match the S colour dsitribuion. We could do it the other way round as we don't know which is right but either way removes the bias.
    #
    # If we use these resulting colours to construct the lookup table to convert observed g-r and redshift to rest frame G-R then these will be debiased.
    # There is no need appply any magnitude shifts to the observed quanitites.
    # We should then compute k-corrections using data binned by this restframe colour and using the debiased FSF absolute ma

    if (plot):
      print('Plots for individual redshift slices')
      for zbin in np.linspace(0.0,0.5,5):
        
        # Compare the revised N/S distributions of rest frame colour
        mask=(fsf['PHOTSYS']=='N') & (fsf['Z']>zbin) &  (fsf['Z']<zbin+0.1)
        nhist,bins=np.histogram(fsf['REST_GMR_0P1'][mask], bins=500)
        binwidth=bins[1]-bins[0]
        binc=bins[1:]-0.5*binwidth
        nhist=nhist/(binwidth*mask.sum()) # normalize
        mask=(fsf['PHOTSYS']=='S') & (fsf['Z']>zbin) &  (fsf['Z']<zbin+0.1)
        shist,bins=np.histogram(fsf['REST_GMR_0P1'][mask], bins=bins)
        shist=shist/(binwidth*mask.sum()) # normalize
        

        plt.plot(binc,shist,label='S z='+str(zbin)+' to '+str(zbin+0.1),color='red')
        plt.plot(binc,nhist,label='N z='+str(zbin)+' to '+str(zbin+0.1),color='blue')
        plt.legend()
        plt.ylim([0.0,3.5])
        plt.xlim([-0.25,1.25])
        plt.xlabel('G-R')
        plt.ylabel('P(G-R)')
        plt.show()
    

    
    # Compare the N/S distributions of rest frame colour
    mask=(fsf['PHOTSYS']=='N')
    nhist,bins=np.histogram(fsf['REST_GMR_0P1'][mask], bins=5000)
    binwidth=bins[1]-bins[0]
    binc=bins[1:]-0.5*binwidth
    nhist=nhist/(binwidth*mask.sum()) # normalize
    mask=(fsf['PHOTSYS']=='S')
    shist,bins=np.histogram(fsf['REST_GMR_0P1'][mask], bins=bins)
    shist=shist/(binwidth*mask.sum()) # normalize

    plt.plot(binc,shist,label='S')
    plt.plot(binc,nhist,label='N')
    plt.legend()
    plt.ylim([0.0,2.8])
    plt.xlim([-0.25,1.25])
    plt.xlabel('G-R')
    plt.ylabel('P(G-R)')
    plt.show()
    
    # Form cumulative probability distributions 
    scum=np.cumsum(shist)*binwidth
    ncum=np.cumsum(nhist)*binwidth
    plt.plot(binc,scum,label='S')
    plt.plot(binc,ncum,label='N')
    plt.legend()
    plt.ylim([0.0,1.0])
    plt.xlim([-0.25,1.25])
    plt.xlabel('G-R')
    plt.ylabel('P(<(G-R))')
    plt.show()
        
    # For a given N G-R find the S G-R that has the same cumulative probability
    mask=(fsf['PHOTSYS']=='N')
    cprob=np.interp(fsf['REST_GMR_0P1'][mask],binc,ncum) # find cumulative probability from the N distribution
    newcol=np.interp(cprob,scum,binc) # find colour corresponding to the N cumulative probability
    
    # Use this colour to define a new r-band magnitude that will produce the required colour
    # and update both the colour and derived k correction to match
    magdiff=fsf['ABSMAG01_SDSS_G'][mask]-newcol -fsf['ABSMAG01_SDSS_R'][mask]
    plt.hist(magdiff,bins=100)
    plt.xlabel(r'$\Delta M_r$')
    plt.show()
    fsf['ABSMAG01_SDSS_R'][mask]=fsf['ABSMAG01_SDSS_G'][mask]-newcol 
    fsf['REST_GMR_0P1'][mask]=fsf['ABSMAG01_SDSS_G'][mask]-fsf['ABSMAG01_SDSS_R'][mask]
    fsf['KR_DERIVED'][mask]  = fsf['RMAG_DRED'][mask] - fsf['DISTMOD'][mask] - fsf['ABSMAG01_SDSS_R'][mask] 
    
    # Replot overall 
    mask=(fsf['PHOTSYS']=='N')
    nhist,bins=np.histogram(fsf['REST_GMR_0P1'][mask], bins=500)
    binwidth=bins[1]-bins[0]
    binc=bins[1:]-0.5*binwidth
    nhist=nhist/(binwidth*mask.sum()) # normalize
    mask=(fsf['PHOTSYS']=='S')
    shist,bins=np.histogram(fsf['REST_GMR_0P1'][mask], bins=bins)
    shist=shist/(binwidth*mask.sum()) # normalize

    plt.plot(binc,shist,label='S')
    plt.plot(binc,nhist,label='N')
    plt.legend()
    plt.ylim([0.0,3.5])
    plt.xlim([-0.25,1.25])
    plt.xlabel('G-R')
    plt.ylabel('P(G-R)')
    plt.show()


    if (plot):
      print('Plots for individual redshift slices after debiasing')
      for zbin in np.linspace(0.0,0.5,5):
        
        # Compare the revised N/S distributions of rest frame colour
        mask=(fsf['PHOTSYS']=='N') & (fsf['Z']>zbin) &  (fsf['Z']<zbin+0.1)
        nhist,bins=np.histogram(fsf['REST_GMR_0P1'][mask], bins=500)
        binwidth=bins[1]-bins[0]
        binc=bins[1:]-0.5*binwidth
        nhist=nhist/(binwidth*mask.sum()) # normalize
        mask=(fsf['PHOTSYS']=='S') & (fsf['Z']>zbin) &  (fsf['Z']<zbin+0.1)
        shist,bins=np.histogram(fsf['REST_GMR_0P1'][mask], bins=bins)
        shist=shist/(binwidth*mask.sum()) # normalize

        plt.plot(binc,shist,label='S z='+str(zbin)+' to '+str(zbin+0.1),color='red')
        plt.plot(binc,nhist,label='N z='+str(zbin)+' to '+str(zbin+0.1),color='blue')
        plt.legend()
        plt.ylim([0.0,3.5])
        plt.xlim([-0.25,1.25])
        plt.xlabel('G-R')
        plt.ylabel('P(G-R)')
        plt.show()
    
    return fsf


def redhsift_slice(dat,zmin_sub,zmax_sub):
    """Extract a subset of the data based on redshift limits and update the zmin,zmax and vmax accordingly"""  
    submask= (dat['Z']>zmin_sub) & (dat['Z']<zmax_sub)
    datsub=dat[submask]
    datsub['zmax'][datsub['zmax']>zmax_sub]=zmax_sub #limit zmax to that of the subsample
    datsub['zmin'][datsub['zmin']<zmin_sub]=zmin_sub #limit zmin to that of the subsample
    # Scale vmax to account for changes to zmin and zmax
    datsub['vmax']=dat['vmax'][submask]*    ( (cosmo.comoving_distance(datsub['zmax']).value)**3 -(cosmo.comoving_distance(datsub['zmin']).value)**3 ) \
                      /    ( (cosmo.comoving_distance(dat['zmax'][submask]).value)**3 -(cosmo.comoving_distance(dat['zmin'][submask]).value)**3 )
    return datsub




def plot_sizes(dat,regions):
    """Plot the distribution of gakaxies sizes"""  
    bins = np.arange(0, 40.0, 1.0)
    bin_cen=(bins[:-1] + bins[1:]) / 2.0
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        mask=(dat['reg']==reg)#mask to select objects in specified region        
        count,binz=np.histogram(dat[mask]['SHAPE_R'], bins=bins,  density=True)
        plt.plot(bin_cen, count, label=reg, linewidth=1.0, color=Sel['col'], linestyle=Sel['style'])  
    
    plt.xlabel('SHAPE R')
    plt.ylabel('N')
    plt.xlim([0,20.0])
    plt.ylim([0,0.2])
    plt.legend()
    plt.show()
    return




def plot_depths(dat,regions):
    """Plot the distribution of photometric depth"""  
    eps=1.0e-10
    psfmagdepth=22.5-2.5*np.log10(5.0/(eps+np.sqrt(dat['PSFDEPTH_R'])))
    galmagdepth=22.5-2.5*np.log10(5.0/(eps+np.sqrt(dat['GALDEPTH_R'])))
    bins = np.arange(21, 27.0, 0.01)
    bin_cen=(bins[:-1] + bins[1:]) / 2.0
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        mask=(dat['reg']==reg)#mask to select objects in specified region        
        count,binz=np.histogram(psfmagdepth[mask], bins=bins,  density=True)
        plt.plot(bin_cen, count, label='PSF '+reg, linewidth=1.0, color=Sel['col'], linestyle=Sel['style'])  
        count,binz=np.histogram(galmagdepth[mask], bins=bins,  density=True)
        plt.plot(bin_cen, count, label='GAL '+reg, linewidth=1.0, color=Sel['col'], linestyle='dotted') 
    plt.xlabel('r-band PSF DEPTH')
    plt.ylabel('N')
    plt.xlim([22.0,26.0])
    plt.ylim([0,4.0])
    plt.legend()
    plt.show()
    return


def plot_dndz(dat,regions):
    """Plot dn/dz with jackknife errors"""
    for reg in regions:
        Sel=selection(reg) # define selection parameters for this region
        regmask = (dat['reg']==reg)
        weights=dat['WEIGHT']/Sel['f_ran']
        # A weighted histogram using the combined systematics and completeness weight  
        dndz,binz=np.histogram(dat['Z'][regmask], bins=100,  weights=weights[regmask])
        dz=binz[1]-binz[0] #redshift bin width
        dndz= (dndz/dz)/(Sel['area']*(4*np.pi*(180.0/np.pi)**2))   # rescale by area in sq deg and bin width 
        # compute jackknife errors if jackknife indices exist
        njack=1+np.max(dat["ijack"][regmask])-np.min(dat["ijack"][regmask]) #number of jackknife samples
        print('number of jackknife samples:',njack,' for region:',reg," in range:",np.min(dat["ijack"][regmask]),np.max(dat["ijack"][regmask]))
        dndz_jack=np.zeros((njack,dndz.size),dtype=float)# array in which to store all the jackknife estimates
        if (njack>1):  #Only do jackknife errors if we have jackknife indices otherwise default to Poisson errors
           for ijack in range(np.min(dat["ijack"][regmask]), np.max(dat["ijack"][regmask]) + 1):
               jjack=ijack-np.min(dat["ijack"][regmask]) #offset index so this region starts at zero
               jkmask= (dat["ijack"]!=ijack) & regmask  # exlcude one region
               dndz_jack[jjack,:],binz=np.histogram(dat['Z'][jkmask], bins=binz,  weights=weights[jkmask])
               dndz_jack[jjack,:]=(dndz_jack[jjack,:]/dz)*(njack/(njack-1))/(Sel['area']*(4*np.pi*(180.0/np.pi)**2))   # rescale to account for the missing region and area in sq deg and bin width          
           dndz_mean=np.mean(dndz_jack,axis=0) #compute the mean over the jackknife samples
           dndz_err=np.std(dndz_jack,axis=0)*np.sqrt(njack-1) # jackknife rescaling factor as np.std()'s default is ddof=0
        else:
           dndz_err=0.0
        dndz_low=dndz-dndz_err
        dndz_hi =dndz+dndz_err
        bin_cen= (binz[1:]+binz[:-1])/2.0
        plt.fill_between(bin_cen,dndz_low,dndz_hi,color=Sel['col'],alpha=0.5,label=reg)
    plt.ylabel('$dN_{sq deg}/dz$')        
    plt.xlabel('$z$')        
    plt.xlim(0.0,0.6) 
    plt.ylim(0.0,3600.0)
    plt.legend()
    plt.show()        
    return dndz,dndz_err,bin_cen

def link_indices_by_key(table1, table2, key='TARGETID', assume_unique=True):
    """
    Create an index mapping from rows in table1 to rows in table2 based on a key column.

    Parameters
    ----------
    table1 : astropy.table.Table
        First table. We will create an index mapping for each of its rows.
    table2 : astropy.table.Table
        Second table, where we look up matches by `key`.
    key : str, optional
        Column name to match on. Default is 'TARGETID'.
    assume_unique : bool, optional
        If True (default), assumes `table2[key]` has unique values. This is faster and
        returns a single index per row in table1 (or -1 if no match).
        If False, supports duplicates in `table2[key]`. Returns a Python list of indices
        per row in table1 (empty list if no match).

    Returns
    -------
    mapped_indices : np.ndarray or list
        If assume_unique=True:
            A 1D NumPy array of length len(table1) with indices into table2,
            or -1 if no match for that row.
        If assume_unique=False:
            A list of length len(table1), where each element is a list of indices
            into table2 that match the key (possibly empty).
    match_mask : np.ndarray (bool)
        Boolean array of length len(table1) indicating whether there is (at least one) match.
        For assume_unique=False, True means the corresponding list is non-empty.

    Notes
    -----
    - This function works entirely in a vectorized manner for the unique-ID case using
      argsort + searchsorted (O(n log n)).
    - For non-unique IDs in table2, it builds ranges for duplicate blocks in the sorted
      array, still efficient compared to naive per-row searches.

    Examples
    --------
    >>> from astropy.table import Table
    >>> t1 = Table({'TARGETID': [10, 20, 30, 40]})
    >>> t2 = Table({'TARGETID': [20, 40, 50]})
    >>> idx, mask = link_indices_by_key(t1, t2, key='TARGETID', assume_unique=True)
    >>> idx
    array([-1,  0, -1,  1])
    >>> mask
    array([False,  True, False,  True])

    # Handling duplicates in table2:
    >>> t2 = Table({'TARGETID': [20, 20, 40, 40, 50]})
    >>> idx_lists, mask = link_indices_by_key(t1, t2, key='TARGETID', assume_unique=False)
    >>> idx_lists
    [[ ], [0, 1], [ ], [2, 3]]
    >>> mask
    array([False,  True, False,  True])
    """
    # Extract key columns as plain numpy arrays (avoids Column-specific edge cases)
    ids1 = np.asarray(table1[key])
    ids2 = np.asarray(table2[key])

    # Sort table2's key to enable binary search
    sort_idx = np.argsort(ids2)
    sorted_ids2 = ids2[sort_idx]

    # For every id in table1, find insertion position in sorted ids2
    pos = np.searchsorted(sorted_ids2, ids1)

    # Build boolean mask of exact matches
    # Need to guard pos==len(sorted_ids2) to avoid index error
    in_bounds = pos < len(sorted_ids2)
    matches = np.zeros(len(ids1), dtype=bool)
    matches[in_bounds] = sorted_ids2[pos[in_bounds]] == ids1[in_bounds]

    if assume_unique:
        # Map to original indices in table2; non-matches get -1
        mapped_indices = np.full(len(ids1), -1, dtype=int)
        mapped_indices[matches] = sort_idx[pos[matches]]
        return mapped_indices, matches
    else:
        # Find full ranges for duplicates in table2 for each matched id
        # For a matched id at position p, duplicates span:
        # left = searchsorted(sorted_ids2, id, side='left')
        # right = searchsorted(sorted_ids2, id, side='right')
        left_pos = np.searchsorted(sorted_ids2, ids1[matches], side='left')
        right_pos = np.searchsorted(sorted_ids2, ids1[matches], side='right')

        # Prepare list of lists aligned to table1
        mapped_lists = [[] for _ in range(len(ids1))]
        # Fill only for matched rows
        for i_row, (l, r) in zip(np.nonzero(matches)[0], zip(left_pos, right_pos)):
            # Convert sorted positions back to original table2 indices
            mapped_lists[i_row] = list(sort_idx[l:r])

        return mapped_lists, matches

