import warnings
warnings.filterwarnings("ignore", category=UserWarning)



import numpy as np

import matplotlib.pyplot as plt
from scipy.fft import fft, ifft
from PIL import Image
from scipy.optimize import curve_fit
from scipy.signal import convolve
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d
from vorbin.voronoi_2d_binning import voronoi_2d_binning
from scipy.ndimage import convolve1d
import math
from astropy.wcs import WCS
import matplotlib.animation as animation
from scipy.optimize import root_scalar
import pandas as pd
import sep
from matplotlib.patches import Ellipse
from scipy.stats import median_abs_deviation

#from astroquery.gaia import Gaia
from photutils.detection import DAOStarFinder
from astropy.stats import sigma_clipped_stats
from astropy.coordinates import Angle
import astropy.io.fits as fits
import astropy.units as u
from astropy.visualization import simple_norm
from astropy.utils.data import get_pkg_data_filename
from astropy.utils.data import clear_download_cache
from astropy.coordinates import SkyCoord

"""from hostphot.utils import plot_fits
from hostphot.utils import plot_image
from hostphot.cutouts import download_images
from hostphot.processing import coadd_images
from hostphot.processing import masking
from hostphot.photometry import global_photometry as gp
"""
import time



from species import SpeciesInit
from species.data.database import Database
from species.read.read_model import ReadModel
from species.plot.plot_spectrum import plot_spectrum


from photutils.isophote import EllipseGeometry
from photutils.aperture import EllipticalAperture
from photutils.isophote import Ellipse as IsoEllipse
from photutils.isophote import build_ellipse_model
from astropy.modeling.models import Gaussian2D
from photutils.datasets import make_noise_image

"""def best_continuum_old(wave, spec, wavelength,vel,continuum_bound_w_min,continuum_bound_w_max,plots=False,save=""):

    #KSs=np.arange(20,200,10)
    v_seps = np.arange(500,1400,50)
    KSs=get_kernel_size(v_seps, wavelength, continuum_bound_w_min, continuum_bound_w_max)
    
    KSs = KSs.astype(int)

    EWs=[]
    SNR_lines=[]
    EWs_err=[]
    
    for ks in KSs:
        out=EW_voronoi_bins(np.array([spec]),wave,wavelength,v=vel,KS=ks,plots=False)

        SNR_lines.append(out[0][0]/out[1][0])
        EWs.append(out[0][0])
        EWs_err.append(out[1][0])
        

    
    if plots==True:
        #delta_x = np.average(np.diff(wave))
        #v_seps = get_velocity_separation(KSs, wavelength, continuum_bound_w_min, continuum_bound_w_max)

        fig, ax = plt.subplots(1, 3, figsize=(20, 8))
        fig.suptitle("EW measurement for different continuum estimates", fontsize=17)
v,EWs,color="bl

        ax[0].scatter(v_seps,EWs,color="black")
        ax[0].plot(v_seps,EWs,color="black",alpha=0.5)
        ax[0].set_ylabel("EW",fontsize=15)
        ax[0].set_xlabel("Node Separation (km/s)",fontsize=16)

        ax[1].scatter(v_seps,EWs_err,color="black")
        ax[1].plot(v_seps,EWs_err,color="black",alpha=0.5)
        ax[1].set_ylabel(r"$\sigma_{\mathrm{EW}}$",fontsize=15)
        ax[1].set_xlabel("Node Separation (km/s)",fontsize=16)#used to be Continuum kernel size

        ax[2].scatter(v_seps,SNR_lines,color="black")
        ax[2].plot(v_seps,SNR_lines,color="black",alpha=0.5)
        ax[2].set_ylabel(r"EW/$\sigma_{\mathrm{EW}}$",fontsize=15)
        ax[2].set_xlabel("Node Separation (km/s)",fontsize=16)

        
        print("## Saving image with name ", save)
        plt.savefig(save, bbox_inches='tight')
        plt.close()


    print("best continuum kernel size is ", KSs[np.argmax(SNR_lines)])


    return KSs[np.argmax(SNR_lines)]"""


def best_continuum(wave, spec, wavelength,vel, kernel_widths_A=np.arange(20, 200, 10),plots=False,save=""):

    
    EWs, SNR_lines, EWs_err=[],[],[]
    
    v_sep = 3e5 * np.asarray(kernel_widths_A) / wavelength   # kernel width in km/s
    
    for w in kernel_widths_A:
        #print("Kernel width (A): ", w, "Velocity separation (km/s): ", 3e5 * w / wavelength)
        out=EW_voronoi_bins(np.array([spec]),wave,wavelength,v=vel,kernel_width_A=w,plots=True)
    
        EWs.append(out[0][0]); EWs_err.append(out[1][0]); SNR_lines.append(np.abs(out[0][0]/out[1][0]))
    
        

    
    if plots==True:
        
        fig, ax = plt.subplots(1, 3, figsize=(20, 8))
        fig.suptitle("EW measurement for different continuum estimates", fontsize=17)


        ax[0].scatter(v_sep,EWs,color="black")
        ax[0].plot(v_sep,EWs,color="black",alpha=0.5)
        ax[0].set_ylabel("EW",fontsize=15)
        ax[0].set_xlabel("Node Separation (km/s)",fontsize=16)

        ax[1].scatter(v_sep,EWs_err,color="black")
        ax[1].plot(v_sep,EWs_err,color="black",alpha=0.5)
        ax[1].set_ylabel(r"$\sigma_{\mathrm{EW}}$",fontsize=15)
        ax[1].set_xlabel("Node Separation (km/s)",fontsize=16)#used to be Continuum kernel size

        ax[2].scatter(v_sep,SNR_lines,color="black")
        ax[2].plot(v_sep,SNR_lines,color="black",alpha=0.5)
        ax[2].set_ylabel(r"EW/$\sigma_{\mathrm{EW}}$",fontsize=15)
        ax[2].set_xlabel("Node Separation (km/s)",fontsize=16)

        
        print("## Saving image with name ", save)
        plt.savefig(save, bbox_inches='tight')
        plt.show()
        plt.close()


    print("The best continuum kernel size is ", kernel_widths_A[np.argmax(SNR_lines)], "with velocity separation (km/s): ", v_sep[np.argmax(SNR_lines)])


    return kernel_widths_A[np.argmax(SNR_lines)]

# convert kernel size (in pixels) to velocity separation (km/s).
def get_velocity_separation(kernel_size, lambda_center, continuum_bound_w_min, continuum_bound_w_max):
    
    #kernel_size is the number of pixels in the kernel
    #delta_x is the wavelength spacing
    #lambda_center is the wavelenght of the line
    #continuum_bound_w_min and continuum_bound_w_max are the min and max wavelengths used in the continuum estimates
    
    c = 299792.458
    
    """delta_lambda = kernel_size * delta_x
    
    # doppler
    v_sep = (delta_lambda / lambda_center) * c"""

    delta_size=(np.pi - (-np.pi))/kernel_size * (lambda_center+100 - (lambda_center-100))
    delta_vel = (delta_size/lambda_center)*c
    
    return delta_vel#v_sep


# convert velocity separation (km/s) into kernel size (in pixels).
def get_kernel_size(delta_vel, lambda_center, continuum_bound_w_min, continuum_bound_w_max):
    
    
    c = 299792.458
    delta_size = delta_vel*lambda_center/c


    kernel_size=(np.pi - (-np.pi)) * (lambda_center+100 - (lambda_center-100)) / delta_size
    
    
    return kernel_size



def best_integration_window(wave, spec, wavelength,best_kernel,plots=False,save=""):

    vels=np.arange(200,800,10)

    EWs=[]
    SNR_lines=[]
    EWs_err=[]
    
    for vv in vels:
        out=EW_voronoi_bins(np.array([spec]),wave,wavelength,v=vv, kernel_width_A=best_kernel, plots=False)

        SNR_lines.append(np.abs(out[0][0]/out[1][0]))
        EWs.append(out[0][0])
        EWs_err.append(out[1][0])
        


    if plots==True:
        fig, ax = plt.subplots(1, 3, figsize=(20, 8))
        fig.suptitle("EW measurement for different continuum estimates", fontsize=17)


        ax[0].scatter(vels,EWs,color="black")
        ax[0].plot(vels,EWs,alpha=0.5,color="black")
        ax[0].set_ylabel("EW",fontsize=15)
        ax[0].set_xlabel("Integration window (km/s)",fontsize=16)

        ax[1].scatter(vels,EWs_err,color="black")
        ax[1].plot(vels,EWs_err,alpha=0.5,color="black")
        ax[1].set_ylabel(r"$\sigma_{\mathrm{EW}}$",fontsize=15)
        ax[1].set_xlabel("Integration window (km/s)",fontsize=16)

        ax[2].scatter(vels,SNR_lines,color="black")
        ax[2].plot(vels,SNR_lines,color="black",alpha=0.5)
        ax[2].set_ylabel(r"EW/$\sigma_{\mathrm{EW}}$",fontsize=15)
        ax[2].set_xlabel("Integration window (km/s)",fontsize=16)

        
        print("## Saving image with name ", save)
        #plt.show()
        plt.savefig(save, bbox_inches='tight')
        plt.close()


    print("The best integration window is ", vels[np.argmax(SNR_lines)], " km/s.")


    return vels[np.argmax(SNR_lines)]




def weighted_average(values, errors):

    values = np.array(values, dtype=float)
    errors = np.array(errors, dtype=float)

    weights = 1 / errors**2
    mean = np.sum(weights * values) / np.sum(weights)
    #unc = 1 / np.sqrt(np.sum(weights))
    variance = np.sum(weights * (values - mean)**2) / np.sum(weights)
    stddev = np.sqrt(variance)
    unc = np.sqrt( np.average(errors)**2 + stddev**2)

    """print(stddev)
    print(unc)
    print(np.average(errors))"""
    
    return mean, unc


## visualization ##

def plot_image(image, wavelengths, index, colormap,title=''):
    if np.ndim(image)==2:
        lo,up = np.nanpercentile(image,2),np.nanpercentile(image,98)
        plt.figure(figsize=(10, 8))
        plt.imshow(image,cmap=colormap,origin='lower',clim=(lo,up))
        plt.colorbar(orientation="horizontal")
        if title=='':
            #plt.title("$\lambda = $"+str(round(wavelengths,2))+" $\AA$",fontsize=18)
            plt.title(r"$\lambda = $" + str(round(wavelengths, 2)) + r" $\AA$", fontsize=18)

        else:
            plt.title(title,fontsize=18)
        plt.xlabel('xpix')
        plt.ylabel('ypix')
        plt.tight_layout()
        plt.show()
        
    elif np.ndim(image)==3:
        N = len(image)
        rows = (N+1) // 2
        
        fig, axes = plt.subplots(rows, 2, figsize=(12,10))
        axes = axes.flatten()
        
        for i in range(N):
            lo,up = np.nanpercentile(image[i],2),np.nanpercentile(image[i],98)
            im=axes[i].imshow(image[i], cmap=colormap,origin='lower',clim=(lo,up))
            axes[i].axis('off')
            axes[i].set_title(r"$\lambda = $"+str(round(wavelengths[i],2))+r" $\AA$",fontsize=18)
            
            axes[i].set_xlabel('xpix')
            axes[i].set_ylabel('ypix')
            fig.colorbar(im,orientation="horizontal")

        for j in range(N, len(axes)):
            axes[j].axis('off')

        
        
        plt.tight_layout()
        plt.show()


def plot_images(images, wavelengths, colormap='viridis', titles=None):
    
    N = len(images)  # Number of images
    rows = int(np.ceil(np.sqrt(N)))  # Number of rows
    cols = int(np.ceil(N / rows))  # Number of columns
    
    fig, axes = plt.subplots(rows, cols, figsize=(12, 10))
    axes = np.array(axes).reshape(-1)  # Flatten to easily iterate
    
    for i in range(N):
        lo, up = np.nanpercentile(images[i], 2), np.nanpercentile(images[i], 98)
        im = axes[i].imshow(images[i], cmap=colormap, origin='lower', clim=(lo, up))
        axes[i].axis('off')

        # Set title (either custom or wavelength-based)
        if titles and i < len(titles):
            axes[i].set_title(titles[i], fontsize=14)
        else:
            axes[i].set_title(r"$\lambda = {round(wavelengths[i],2)} \AA$", fontsize=14)

        # Add colorbar
        fig.colorbar(im, ax=axes[i], orientation="horizontal", fraction=0.046, pad=0.04)

    # Hide unused subplots if grid has extra slots
    for j in range(N, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()


## visualization ##

def findWavelengths(arr, targets):
    
    def findWavelength(target):
        closest_index = min(range(len(arr)), key=lambda i: abs(arr[i] - target))
        return arr[closest_index], int(closest_index)

    if np.ndim(targets)==0:
        return findWavelength(targets)
    else:
        return [findWavelength(target) for target in targets]


## stacking ##

def stack_all(data,mask=[]):
    
    if len(mask) == 0:
        #image_stack = np.array(data)
        #median_spec=np.nanmedian(image_stack, axis=0)#return np.sum(image_stack, axis=0)/len(image_stack)
        
        n_wave, ny, nx = data.shape
        cube_flat = data.reshape(n_wave, -1)  # shape = (n_wave, n_spaxels)

        # median across all spaxels for each wavelength
        median_spec = np.nanmedian(cube_flat, axis=1)
    else:
        valid_spaxels = []
        n_wave, ny, nx = data.shape

        for iy in range(ny):
            for ix in range(nx):
                if mask[iy, ix]:
                    continue  # skip masked
                spaxel = data[:, iy, ix]
                valid_spaxels.append(spaxel)

        
        valid_spaxels = np.array(valid_spaxels)  # shape = (n_valid_spaxels, n_wave)

        median_spec = np.nanmedian(valid_spaxels, axis=0)

    
    return median_spec

def stack(data,wave,number_images,central_wavelength):
    
    closest_indices = np.argsort(np.abs(wave - central_wavelength))[:number_images]
    
    selected_images = data[closest_indices]
    
    return stack_all(selected_images)


## image with median fluxes within certain wavelength bounds ##

def median(data,wave,bounds):
    
    min=bounds[0]
    max=bounds[1]
    
    x_len=len(data[0])
    y_len=len(data[0][0])
    
    res=np.zeros((x_len,y_len))
    
    N=len(data)
    
    
    #find bounds as indices
    i_min=int(findWavelengths(wave, min)[1])
    i_max=int(findWavelengths(wave, max)[1])
    
    print(i_min,i_max)
    print(wave[i_min:i_max+1])
    
    #print(data[i_min:i_max+1,:,:])
    
    for xx in range(0,x_len):
        for yy in range(0,y_len):    
            
            res[xx,yy]=np.median(data[i_min:i_max+1,xx,yy])
            
    return res

## image with average fluxes within certain wavelength bounds ##

def average(data,wave,bounds):
    
    min=bounds[0]
    max=bounds[1]
    
    x_len=len(data[0])
    y_len=len(data[0][0])
    
    res=np.zeros((x_len,y_len))
    
    N=len(data)
    
    
    #find bounds as indices
    i_min=int(findWavelengths(wave, min)[1])
    i_max=int(findWavelengths(wave, max)[1])
    
    print(i_min,i_max)
    print(wave[i_min:i_max+1])
    
    #print(data[i_min:i_max+1,:,:])
    
    for xx in range(0,x_len):
        for yy in range(0,y_len):    
            
            res[xx,yy]=np.average(data[i_min:i_max+1,xx,yy])
            
    return res


## median absolute deviation ##

def mad(data):
    median = np.nanmedian(data)
    
    return np.nanmedian(np.abs(data - median))


## staking spectra ##

def avg_spectra_of_region(data,z=0):
    wavelengths=len(data)
    region_area=len(data[0])*len(data[0][0])
    """spec_avg=np.zeros(wavelengths)
    for i in range(0,wavelengths):
        spec_avg[i]=np.sum(data[i,:,:])/(region_area)"""
    # sum along the first two axes (rows and columns of the region) and then average
    spec_avg = np.sum(data, axis=(1, 2)) / region_area
    
    return spec_avg

def median_spectra_of_region(data, z=0):
    spec_median = np.nanmedian(data, axis=(1, 2))
    return spec_median


## image signal to noise ##

def signaltonoise(image,noise): #this uses the error from MUSE as noise estimation
    image=np.array(image)
    noise=np.array(noise)
    result = np.where(
    (noise != 0) & (~np.isnan(image)) & (~np.isnan(noise)),  # Avoid division by zero & NaNs
    image / noise,
    np.nan  # Set problematic divisions to NaN
    )
    
    return result

## spectra signal to noise ##

def signaltonoise_spec(spec, uncertainty):
    
    with np.errstate(divide='ignore', invalid='ignore'):
        snr = np.asarray(spec) / np.asarray(uncertainty)
    
    return snr


## circurlar aperture ##

def circular_aperture_median(cube, star_coords, radius):

    
    x_center, y_center = star_coords
    r = int(np.ceil(radius))
    spectra_list = []
    pixels = []
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if dx**2 + dy**2 <= radius**2:
                x = int(x_center + dx)
                y = int(y_center + dy)

                # Check bounds
                if 0 <= x < cube.shape[2] and 0 <= y < cube.shape[1]:
                    spectrum = cube[:, y, x]
                    if not np.any(np.isnan(spectrum)):
                        spectra_list.append(spectrum)
                        pixels.append((x, y))

    if len(spectra_list) == 0:
        raise ValueError("No valid (non-NaN) pixels found within the aperture")

    spectra_stack = np.stack(spectra_list, axis=0)  # shape: (n_valid_pixels, n_wavelengths)
    median_spectrum = np.median(spectra_stack, axis=0)

        
    return median_spectrum, pixels
    



def circular_aperture_sum(cube, x_center, y_center, radius):
    r = int(np.ceil(radius))
    pixels = []

    spectra = []
    #stacked_spectrum = np.zeros(cube.shape[0])
    #valid_pixel_count = 0

    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if dx**2 + dy**2 <= radius**2:
                x = int(x_center + dx)
                y = int(y_center + dy)

                # Check bounds
                if 0 <= x < cube.shape[2] and 0 <= y < cube.shape[1]:
                    spectrum = cube[:, y, x]
                    
                    #if not np.any(np.isnan(spectrum)):
                    spectra.append(spectrum)
                    #valid_pixel_count += 1
                    pixels.append((x, y))

    """if valid_pixel_count > 0:
        stacked_spectrum = stacked_spectrum
    else:
        stacked_spectrum[:] = np.nan"""

    valid_pixel_count = len(spectra)   

    if valid_pixel_count > 0:
        stacked_spectrum = np.nansum(spectra, axis=0)
    else:
        stacked_spectrum = np.full(cube.shape[0], np.nan)

    print("Valid pixels count: ", valid_pixel_count)

    return stacked_spectrum, pixels

def circular_aperture_unc(ecube, x_center, y_center, radius):

    r = int(np.ceil(radius))
    uncertainties = []

    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):

            if dx**2 + dy**2 <= radius**2:

                x = int(x_center + dx)
                y = int(y_center + dy)

                # Check bounds
                if 0 <= x < ecube.shape[2] and 0 <= y < ecube.shape[1]:

                    uncertainty = ecube[:, y, x]
                    uncertainties.append(uncertainty)

    if len(uncertainties) > 0:
        aperture_unc = np.sqrt(
            np.nansum(np.asarray(uncertainties)**2, axis=0)
        )
    else:
        aperture_unc = np.full(ecube.shape[0], np.nan)

    return aperture_unc
## binning ##

def sum_submatrix(matrix,row_i,col_i,row_width,col_width): #row_i,col_i,number of rows, number of cols
    row_width-=1
    #print(matrix[row_i:row_i+row_width+1, col_i:col_i+col_width])
    return np.nansum(matrix[row_i:row_i+row_width+1, col_i:col_i+col_width])

def binning(image, pix_width): #this handles the existence of NaNs
    
    
    x_len=len(image[0])
    y_len=len(image)
    
    
    matrix=[]
    for j in range(0,y_len):
        
        if j%pix_width==0: #and j!=0:
            row=[]
            for i in range(0,x_len):
                if i%pix_width==0: #and i!=0:
                    
                    sum=sum_submatrix(image,j,i,pix_width,pix_width)
                    
                    row.append(sum/(pix_width*pix_width))
                    
            
            matrix.append(row)
                    
                
    return matrix

# bin in all wavelengths

def bin_cube(cube, pix_width):
    nz, ny, nx = cube.shape
    pix=pix_width
    
    ny_trim = (ny // pix) * pix
    nx_trim = (nx // pix) * pix

    cube = cube[:, :ny_trim, :nx_trim]

    return cube.reshape(
        nz,
        ny_trim // pix, pix,
        nx_trim // pix, pix
    ).sum(axis=(2, 4))

def bin_mask(mask, pix_width):
    ny, nx = mask.shape
    pix = pix_width

    ny_trim = (ny // pix) * pix
    nx_trim = (nx // pix) * pix

    mask = mask[:ny_trim, :nx_trim]

    return mask.reshape(
        ny_trim // pix, pix,
        nx_trim // pix, pix
    ).any(axis=(1, 3))
    
# masking out stars


def create_star_mask(cube, star_coords, radius):
    
    n_lambda, ny, nx = cube.shape
    y, x = np.ogrid[:ny, :nx]

    mask_inside = np.zeros((ny, nx), dtype=bool)
    for x_c, y_c in star_coords:
        mask_inside |= (x - x_c)**2 + (y - y_c)**2 <= radius**2

    mask = ~mask_inside
    
    masked_cube = cube.copy()
    masked_cube[:, ~mask] = np.nan  # fill with NaNs in unwanted spaxels

    return masked_cube, mask


# select random subset of pixels in a cube

def random_spaxel_subset(masked_cube, mask, n_spaxels, seed=None):
    
    rng = np.random.default_rng(seed)
    valid_pixels = np.argwhere(mask)  # all valid spaxels
    selected = valid_pixels[rng.choice(len(valid_pixels), size=n_spaxels, replace=False)]
    coords = list(map(tuple, selected))
    subset_cube = masked_cube[:, selected[:, 0], selected[:, 1]]  # (n_lambda, n_spaxels)
    return subset_cube, coords


## voronoi binning ##


def voronoi(data,noise,pixel_size=0.2,target_snr=20,plots=False,text=False):

    #flux = stack_all(np.array(data))

    noise_values=noise.ravel()

    ny, nx = data.shape
    x_coords, y_coords = np.meshgrid(np.arange(nx), np.arange(ny))
    x_coords = x_coords.ravel()
    y_coords = y_coords.ravel()
    flux_values = data.ravel()

    print(len(x_coords),len(y_coords),len(flux_values),len(noise_values))


    # mask NaNs
    good_mask = np.isfinite(flux_values) & np.isfinite(noise_values)
    x_good = x_coords[good_mask]
    y_good = y_coords[good_mask]
    flux_good = flux_values[good_mask]
    noise_good = noise_values[good_mask]

    # run Voronoi binning only on valid points
    print(len(x_good),len(y_good),len(flux_good),len(noise_good))

    print("Lengths:", len(x_good), len(y_good), len(flux_good), len(noise_good))
    print("Any NaN flux?", np.isnan(flux_good).any())
    print("Any NaN noise?", np.isnan(noise_good).any())
    print("Any zero or negative noise?", (noise_good <= 0).any())

    sn_per_spaxel = flux_good/noise_good
    print("Median SNR per spaxel:", np.nanmedian(sn_per_spaxel))
    print("Max achievable SNR:", np.sqrt(np.sum(sn_per_spaxel**2)))


    out = voronoi_2d_binning(x_good, y_good, flux_good, noise_good, target_snr, pixelsize=pixel_size, plot=plots, quiet=text,wvt=True)

    #out = voronoi_2d_binning(x_coords, y_coords, flux_values, noise_values, target_snr, pixelsize=pixel_size, plot=plots, quiet=text)

    bin_num = out[0]
    x_bin = out[1]
    y_bin = out[2]
    sn_bin = out[3]
    n_pixels = out[4]

    if plots==True:
        plt.figure(figsize=(8, 6))
        plt.scatter(x_coords, y_coords, c=bin_num, cmap='Blues_r', s=5)
        plt.colorbar(label="Bin ##index")
        plt.title(f"Voronoi Binning using target SNR={target_snr}")
        plt.show()

    binned_data = np.zeros_like(flux_values)
    bin_index_map = np.full(flux_values.shape, -1)

    #fill valid pixels with voronoi bin number
    bin_index_map[good_mask] = bin_num
    for i in np.unique(bin_num):
        bin_mask = (bin_index_map == i)
        binned_data[bin_mask] = np.nansum(flux_values[bin_mask])

    """for i in range(0,len(n_pixels)):
        bin_mask = bin_num == i
        binned_data[bin_mask] = np.nansum(flux_values[bin_mask])"""
        
    binned_data = binned_data.reshape(ny,nx)
    #bin_index_map = bin_num.reshape(ny, nx)

    bin_index_map[good_mask] = bin_num
    bin_index_map = bin_index_map.reshape(ny, nx)

    return binned_data, bin_index_map, sn_bin



def apply_voronoi_to_cube(muse_cube, muse_cube_err, voronoi_bins):
    n_wave, ny, nx = muse_cube.shape
    n_bins = int(np.nanmax(voronoi_bins)) + 1  # Bin indices go from 0 to n_bins-1

    # Prepare output array: one spectrum per bin
    binned_spectra = np.zeros((n_bins, n_wave))
    binned_error = np.zeros((n_bins, n_wave))

    for bin_idx in range(n_bins):
        # Create mask for current bin
        bin_mask = voronoi_bins == bin_idx  # Shape: [ny, nx]
        
        # Apply mask to each wavelength slice
        # bin_pixels will have shape (n_wave, N_pixels_in_bin)
        bin_pixels = muse_cube[:, bin_mask]
        bin_pixels_err = muse_cube_err[:, bin_mask]

        # Take the median (or mean) across the spatial pixels for each wavelength
        binned_spectra[bin_idx] = np.nansum(bin_pixels, axis=1)#np.nanmedian(bin_pixels, axis=1)
        binned_error[bin_idx] = np.nansum(bin_pixels, axis=1)#np.nanmedian(bin_pixels_err, axis=1)

    return binned_spectra,binned_error  # Shape: [n_bins, n_wave]


## fitting ##

def gaussian(x, A, mu, sigma):
    return A * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))


def gaussian_error(params, cov_matrix): #returns flux error (sigma_f)

    A, mu, sigma = params

    #df_dA = np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))
    df_dA = lambda x:  np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))
    #df_dmu = A * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) * (x - mu) / sigma**2
    df_dmu = lambda x: A * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) * (x - mu) / sigma**2
    
    #df_dsigma = A * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) * (x - mu)**2 / sigma**3
    df_dsigma = lambda x: A * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) * (x - mu)**2 / sigma**3
    
    sigma_A = np.sqrt(cov_matrix[0,0])
    sigma_mu = np.sqrt(cov_matrix[1,1])
    sigma_sigma = np.sqrt(cov_matrix[2,2])

    err = lambda x: np.sqrt((df_dA(x) * sigma_A)**2 + (df_dmu(x) * sigma_mu)**2 + (df_dsigma(x) * sigma_sigma)**2)

    return err #np.sqrt((df_dA * sigma_A)**2 + (df_dmu * sigma_mu)**2 + (df_dsigma * sigma_sigma)**2)


def polynomial(x, c1, c2, c3, c4, c5):
    return  c1 + c2 * x + c3 * x**2 + c4 * x**3 + c5 * x**4

def polynomial_line(x, c1, c2):
    return  c1 + c2 * x

def polynomial_error(x, params, cov_matrix): #returns flux error (sigma_c)

    c1, c2, c3, c4, c5 = params

    df_dc1 = 1
    df_dc2 = x
    df_dc3 = x**2
    df_dc4 = x**3
    df_dc5 = x**4
    
    sigma_c1 = np.sqrt(cov_matrix[0,0])
    sigma_c2 = np.sqrt(cov_matrix[1,1])
    sigma_c3 = np.sqrt(cov_matrix[2,2])
    sigma_c4 = np.sqrt(cov_matrix[3,3])
    sigma_c5 = np.sqrt(cov_matrix[4,4])
    
    return np.sqrt((df_dc1 * sigma_c1)**2 + (df_dc2 * sigma_c2)**2 + (df_dc3 * sigma_c3)**2 + (df_dc4 * sigma_c4)**2 + (df_dc5 * sigma_c5)**2)

"""def gaussian_polynomial(x, A, mu, sigma, c1, c2, c3):
    return A * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) + c1 + c2 * x + c3 * x**2"""

def background(x,c0,c1):
    return c0 + c1*x

def three_gaussian_poly(x, c0, c1, A1, sigma1, A2, mu2, sigma2, A3, sigma3,shift1=14.8,shift2=20.6):
    bg =  background(x,c0,c1)#+ c2*x**2
    mu1=mu2-shift1
    mu3=mu2+3
    peak1 = A1 * np.exp(-((x - mu1)**2) / (2 * sigma1**2))
    peak2 = A2 * np.exp(-((x - mu2)**2) / (2 * sigma2**2))
    peak3 = A3 * np.exp(-((x - mu3)**2) / (2 * sigma3**2))
    return bg + peak1 + peak2 + peak3

"""def two_gaussian_poly(x, c0, c1, A1, mu1, sigma1, A2,sigma2,shift):
    bg =  background(x,c0,c1)
    
    mu2=mu1+shift
    peak1 = A1 * np.exp(-((x - mu1)**2) / (2 * sigma1**2))
    peak2 = A2 * np.exp(-((x - mu2)**2) / (2 * sigma2**2))

    return bg + peak1 + peak2

def two_gaussian_poly_nobg(x, A1, mu1, sigma1, A2, mu2,sigma2,shift=4.5):
 
    mu2=mu1+shift
    peak1 = A1 * np.exp(-((x - mu1)**2) / (2 * sigma1**2))
    peak2 = A2 * np.exp(-((x - mu2)**2) / (2 * sigma2**2))

    return peak1 + peak2"""

## fitting Na i Doublet assuming emission at the same wavelength

# ── Model A: most free — shift & sigma2=sigma1 tied, mu3 fixed ──────────────
def modelA(x, A1, mu1, sigma1, A2,shift,A3,sigma3):
     
    mu2=mu1+shift
    sigma2=sigma1
    peak1 = gaussian(x,A1,mu1,sigma1) #A1 * np.exp(-((x - mu1)**2) / (2 * sigma1**2)) 
    peak2 = gaussian(x,A2,mu2,sigma2) #A2 * np.exp(-((x - mu2)**2) / (2 * sigma2**2))
    emissionpeak = gaussian(x,abs(A3),5893,sigma3) #A3 * np.exp(-((x - mu3)**2) / (2 * sigma3**2))
    return peak1 + peak2 + emissionpeak

# ── Model B: all 9 params free except mu3 fixed ─────────────────────────────
def modelB(x, A1, mu1, sigma1, A2, mu2, sigma2, A3, sigma3):
    """8 params: mu3 fixed at 5893, everything else free"""
    return gaussian(x, A1, mu1, sigma1) + gaussian(x, A2, mu2, sigma2) + gaussian(x, abs(A3), 5893, sigma3)

FWHM_FIXED = 4.120935078804162   # <-- FWHM measured from Halpha
SIGMA_FIXED = FWHM_FIXED / (2 * np.sqrt(2 * np.log(2)))
# ── Model C: sigma fixed to MUSE FWHM, mu3 fixed ───────
def modelC(x, A1, mu1, A2, A3, sigma3):
    """5 params: sigma1=sigma2=sigma_fixed, mu2 free via shift implicit in mu1, mu3 fixed"""
    

    shift = 5.97  # Na doublet separation — fix to known value
    mu2 = mu1 + shift
    return gaussian(x, A1, mu1, SIGMA_FIXED) + gaussian(x, A2, mu2, SIGMA_FIXED) + gaussian(x, abs(A3), 5893, sigma3)

# ── Model D: mu1 also fixed (both doublet centres fixed) ────────────────────
def modelD(x, A1, sigma1, A2, sigma2, A3, sigma3):
    """6 params: mu1 & mu2 fixed to Na doublet rest wavelengths, mu3 fixed"""
    mu1 = 5889.95
    mu2 = 5895.92
    mu3 = (mu1+mu2)/2
    return gaussian(x, A1, mu1, sigma1) + gaussian(x, A2, mu2, sigma2) + gaussian(x, abs(A3), mu3, sigma3)

# Model E: like C but let mu3 free
def modelE(x, A1, mu1, A2, A3, mu3, sigma3):
    """6 params: absorption sigmas fixed to MUSE, emission centre free"""
    mu2 = mu1 + 5.97
    return (gaussian(x, A1, mu1, SIGMA_FIXED)
          + gaussian(x, A2, mu2, SIGMA_FIXED)
          + gaussian(x, abs(A3), mu3, sigma3))

# Model F: like C but emission also fixed to MUSE resolution (no broad component)
def modelF(x, A1, mu1, A2, A3):
    """4 params: everything fixed to MUSE sigma, emission at 5893"""
    mu2 = mu1 + 5.97
    return (gaussian(x, A1, mu1, SIGMA_FIXED)
          + gaussian(x, A2, mu2, SIGMA_FIXED)
          + gaussian(x, abs(A3), 5893, SIGMA_FIXED))

# Model G: no emission, mu1 free, mu2 tied
def modelG(x, A1, mu1, A2):
    """3 params: everything fixed to MUSE sigma, NO EMISSION"""
    mu2 = mu1 + 5.97
    return (gaussian(x, A1, mu1, SIGMA_FIXED)
          + gaussian(x, A2, mu2, SIGMA_FIXED))

# Model H: mu1,2 fixed, no emission
def modelH(x, A1, A2):
    """2 params: all mu fixed to MW, NO EMISSION"""
    mu1 = 5889.95
    mu2 = 5895.92
    return (gaussian(x, A1, mu1, SIGMA_FIXED)
          + gaussian(x, A2, mu2, SIGMA_FIXED))

# Model I: mu1,2 fixed,sigmas free, no emission
def modelI(x, A1, A2,sigma1,sigma2):
    """4 params: all mu fixed to MW, NO EMISSION,sigmas free"""
    mu1 = 5889.95
    mu2 = 5895.92
    return (gaussian(x, A1, mu1, sigma1)
          + gaussian(x, A2, mu2, sigma2))


# Model J: mu1,2 fixed, with emission
def modelJ(x, A1, A2, A3):
    """3 params: all mu fixed to MW,  with EMISSION"""
    mu1 = 5889.95
    mu2 = 5895.92
    mu3 = (mu1+mu2)/2
    return (gaussian(x, A1, mu1, SIGMA_FIXED)
          + gaussian(x, A2, mu2, SIGMA_FIXED)
          + gaussian(x, abs(A3), 5893, SIGMA_FIXED))

     
def compute_bic(flux_fit, model_flux, n_params):
    
    n = len(flux_fit)
    residuals = flux_fit - model_flux
    sigma2 = np.var(residuals, ddof=n_params)
    
    log_likelihood = -0.5 * n * np.log(2 * np.pi * sigma2) \
                     - np.sum(residuals**2) / (2 * sigma2) #assuming Gaussian noise
    
    bic = n_params * np.log(n) - 2 * log_likelihood
    return bic

def compute_reduced_chi2(flux_fit, model_flux, n_params):
    n = len(flux_fit)
    dof = n - n_params # degrees of freedom
    sigma2 = np.var(flux_fit - model_flux)
    chi2 = np.sum((flux_fit - model_flux)**2 / sigma2)
    return chi2 / dof

## chopping data to window view ##

def chop_data(x,y,x_min,x_max,err=[]):
    
    mask = (x >= x_min) & (x <= x_max)
    
    
    if len(err)<1: #if no errors are inputted
        x_chopped, y_chopped = x[mask], y[mask]
        return x_chopped, y_chopped

    else:
        x_chopped, y_chopped, err_chopped = x[mask], y[mask], err[mask]
        return x_chopped, y_chopped, err_chopped


def chop_data_cube(cube, wavelengths, x_min, x_max):
    """
    Chop a MUSE data cube along the wavelength axis.

    """
    mask = (wavelengths >= x_min) & (wavelengths <= x_max)
    cube_chopped = cube[mask, :, :]
    wavelengths_chopped = wavelengths[mask]
    return cube_chopped, wavelengths_chopped



## remove duplicate points from theoretical spectra

def average_duplicate_wavelengths(wavelength, flux):
    
    df = pd.DataFrame({'wavelength': wavelength, 'flux': flux})
    df_unique = df.groupby('wavelength', as_index=False).mean()
    return df_unique['wavelength'].values, df_unique['flux'].values


## cosine kernel ##

def cosine_kernel(size): #argumento espaço velocidade e não lambda
    x = np.linspace(-np.pi, np.pi, size)
    kernel = (1 + np.cos(x))/2 #np.cos(x)
    return kernel / np.sum(kernel)

"""def cosine_kernel(nodeseparation):
    #nodeseparation=2*np.pi/size
    x = np.arange(-np.pi, np.pi, nodeseparation)
    kernel = (1 + np.cos(x))/2
    return kernel / np.sum(kernel)"""
## smoothing the spectra ##

#

def continuum(N,x_cont,y_cont,central_wavelength):

    #nodesep=round((np.max(x_cont)-np.min(x_cont))/N,0) # in Angstroms
    #nodes = np.arange(np.min(x_cont), np.max(x_cont)+nodesep, nodesep)

    nnodes = N+1
    nodes=np.linspace(np.min(x_cont),np.max(x_cont),nnodes)
    nodesep = (np.max(x_cont)-np.min(x_cont)) / N
    
    fluxnodes=np.full(nnodes, np.nan)
    weightnodes= np.full(nnodes, 1)


    for n in range(0,nnodes):
        node_center = nodes[n]
        mask = np.abs(x_cont - node_center) < (nodesep / 2)
            
        nearby_x = x_cont[mask]
        nearby_y = y_cont[mask]
            
        if len(nearby_x)>1:
            d_wave = (nearby_x - node_center)
            weight=np.cos(d_wave*np.pi/(2*nodesep))
            weight = np.clip(weight, 0, None)
                
            fluxnodes[n]=np.sum(nearby_y*weight)/np.sum(weight)

    for i in [0, -1]:  # First and last nodes
        if np.isnan(fluxnodes[i]):
            node_center = nodes[i]
            mask = np.abs(x_cont - node_center) < nodesep
            nearby_x = x_cont[mask]
            nearby_y = y_cont[mask]
            if len(nearby_x) > 1:
                d_wave = nearby_x - node_center
                weight = np.cos(d_wave * np.pi / (2 * nodesep))
                weight = np.clip(weight, 0, None)
                fluxnodes[i] = np.sum(nearby_y * weight) / np.sum(weight)
        
    valid = ~np.isnan(fluxnodes)

    if len(nodes[valid]) >= 4:
        interp = interp1d(nodes[valid], fluxnodes[valid], kind='cubic', fill_value="extrapolate", bounds_error=False)
    elif len(valid_nodes) >= 2:
        interp = interp1d(nodes[valid], fluxnodes[valid], kind='linear', fill_value="extrapolate", bounds_error=False)

    
    

    print("The separation between gridpoints of continuum is ",nodesep, " Angstrom")
    print("which corresponds to a spacing of ", (3*10**5)*nodesep/central_wavelength, " in km/s")
    print("The continuum uses ",len(nodes)," nodes")

    return interp,nodes,fluxnodes

def smooth_spectra(y,kernel_size):

    kernel = cosine_kernel(kernel_size)
    y_smooth = convolve1d(y, kernel, mode='nearest')
    return y_smooth

def continuum_old(x,y,mode="both"):

    ## selecting points for continuum
    x_continuum,y_continuum=filterout_peaks(x,y,mode)
    
    k = np.mean(x_continuum)
    x_continuum -= k

    if len(y_continuum)==0:
        plt.plot(x,y)
        plt.show()
        print("Couldn't find continuum")
        return
        
    ## fitting the selected points
    y_err=np.full(len(y_continuum), mad(y_continuum))#np.sqrt(np.median(ebulge, axis=(1, 2)));
    
    initial_guess = [100,1,1,1,1]
    params, covariance = curve_fit(polynomial, x_continuum, y_continuum, p0=initial_guess, sigma=y_err, absolute_sigma=True)
    fit = lambda x: polynomial(x-k,*params)

    err_cont = lambda x: polynomial_error(x-k, params, covariance)
    return fit, x_continuum+k, y_continuum, err_cont

def sigma_clip(arr, nsigma=2):
    arr  = np.array(arr)
    med  = np.median(arr)
    std  = np.std(arr)
    mask = np.abs(arr - med) < nsigma * std
    n_clipped = np.sum(~mask)
    if n_clipped:
        print(f"  Clipped {n_clipped} outliers beyond {nsigma}σ")
    return arr[mask]

def continuum_line(x,y,mode="both"):

    ## selecting points for continuum
    x_continuum,y_continuum=filterout_peaks(x,y,mode)
    
    k = np.mean(x_continuum)
    x_continuum -= k

    if len(y_continuum)==0:
        plt.plot(x,y)
        plt.show()
        print("Couldn't find continuum")
        return
        
    ## fitting the selected points
    y_err=np.full(len(y_continuum), mad(y_continuum))
    
    initial_guess = [100,1]
    params, covariance = curve_fit(polynomial_line, x_continuum, y_continuum, p0=initial_guess, sigma=y_err, absolute_sigma=True)
    fit = lambda x: polynomial_line(x-k,*params)

    err_cont = lambda x: polynomial_error(x-k, params, covariance)
    return fit, x_continuum+k, y_continuum, err_cont

## filtering out peaks ##

"""def filterout_peaks(x,y,low=30,high=70):
    Q1 = np.percentile(y, low)
    Q3 = np.percentile(y, high)
    IQR = Q3 - Q1
    threshold = Q3 + 1.5 * IQR

    mask= y<threshold
    filtered_x=(x)[mask]
    filtered_y=(y)[mask]
    #filtered_y = y[y < threshold]  # Remove peaks
    
    return filtered_x, filtered_y"""


"""def filterout_peaks(x, y, mode="peaks", low=30, high=70):
    
    Q1 = np.percentile(y, low)
    Q3 = np.percentile(y, high)
    IQR = Q3 - Q1
    upper_threshold = Q3 + 1.5 * IQR  # Threshold for peaks
    lower_threshold = Q1 - 1.5 * IQR  # Threshold for dips

    if mode == "peaks":
        mask = y < upper_threshold  # Remove peaks
    elif mode == "dips":
        mask = y > lower_threshold  # Remove dips
    else:  # mode == "both"
        mask = (y > lower_threshold) & (y < upper_threshold)  # Remove both peaks and dips

    filtered_x = x[mask]
    filtered_y = y[mask]

    return filtered_x, filtered_y"""

def filterout_peaks(x, y, mode="peaks", low=30, high=70, errors=None):
    Q1 = np.percentile(y, low)
    Q3 = np.percentile(y, high)
    IQR = Q3 - Q1
    upper_threshold = Q3 + 1.5 * IQR  # Threshold for peaks
    lower_threshold = Q1 - 1.5 * IQR  # Threshold for dips

    if mode == "peaks":
        mask = y < upper_threshold  # Remove peaks
    elif mode == "dips":
        mask = y > lower_threshold  # Remove dips
    else:  # mode == "both"
        mask = (y > lower_threshold) & (y < upper_threshold)  # Remove both peaks and dips

    filtered_x = x[mask]
    filtered_y = y[mask]

    if errors is not None:
        filtered_errors = errors[mask]
        return filtered_x, filtered_y, filtered_errors

    return filtered_x, filtered_y


## EW ##

def EW_parametric(x,y,MUSE_err,cont,cont_error,method,plots,fit="Halpha",central_wavelength=6623.2630764): #
    
    if fit=="Halpha":
        max=np.argmax(y)
        bound1,bound2=x[max]-10,x[max]+10
    else:
        bound1,bound2=central_wavelength-50,central_wavelength+50

    err=0

    if plots==True:
        plt.figure(figsize=(8, 5))
    
    if method==0: # computing the EW from a fit to (flux-continuum)
        x,y=chop_data(x,y,bound1,bound2)
        # removing the continuum from the flux data
        flux_reduced = cont(x)-y
        
        y_err=np.full(len(flux_reduced), mad(flux_reduced))#np.sqrt(np.median(ebulge, axis=(1, 2)));

        if plots==True:
            plt.fill_between(x,flux_reduced - y_err, flux_reduced + y_err, color='blue', alpha=0.1, label="Uncertainty")
        
        x_fit = np.linspace(np.min(x), np.max(x), 100)

        if fit=="Halpha":
            initial_guess = [np.max(flux_reduced), np.mean(x), np.std(x)]
            params, covariance = curve_fit(gaussian, x, flux_reduced, p0=initial_guess, sigma=y_err, absolute_sigma=True)
            A_fit, mu_fit, sigma_fit = params
            
            y_fit = gaussian(x_fit, params[0], params[1], params[2])
            flux_reduced_gaussian = lambda x: gaussian(x,*params)
            gaussian_err=gaussian_error(params, covariance)
        elif fit=="Na":
            height=np.max(flux_reduced)
            initial_guess = [height,central_wavelength,1,height*0.7,2,0.5,4.5]
            params, covariance = curve_fit(two_gaussian_poly_nobg, x, flux_reduced, p0=initial_guess,maxfev = 8000)#input errors!
            
            y_fit = two_gaussian_poly_nobg(x_fit, *params)
            flux_reduced_gaussian = lambda x: two_gaussian_poly_nobg(x,*params)
            gaussian_err=0#??????
            
        

        
        

        xx=np.linspace(bound1,bound2, 100)  # Generate 100 new points
        
        delta=xx[2]-xx[1]
        
        val=0
        err=0
        MUSE_err=y_err[1]
        for xi in xx:
            val+=delta*(flux_reduced_gaussian(xi))/cont(xi)
            #err+=delta*(np.sqrt( (-1/cont(xi))**2 * MUSE_err**2 + ((cont(xi)-flux_reduced_gaussian(xi))/cont(xi)**2)**2 * cont_error(xi)**2 + (1/cont(xi))**2 * gaussian_err(xi)**2 ))
            

        
    elif method==1: # computing the EW from a fit to flux (continuum+gaussian)

        
        y_err=np.full(len(y), mad(y))#np.sqrt(np.median(ebulge, axis=(1, 2)));
        if plots==True:
            plt.fill_between(x,y - y_err, y + y_err, color='blue', alpha=0.4, label="Uncertainty",zorder=4)

        if fit=="Halpha":
            #c0, c1, A1, sigma1, A2, mu2, sigma2, A3, sigma3
            initial_guess = [1, 1, np.max(y)/3, 3, np.max(y), central_wavelength, 5, np.max(y)/2, 3]
            params, covariance = curve_fit(three_gaussian_poly, x, y, p0=initial_guess, maxfev=8000, sigma=y_err, absolute_sigma=True)
            c0_fit, c1_fit, A1_fit, sigma1_fit, A2_fit, mu2_fit, sigma2_fit, A3_fit, sigma3_fit = params
                    
            x_fit = np.linspace(np.min(x), np.max(x), 500)
            y_fit = three_gaussian_poly(x_fit, *params)

            
            # flux_reduced_gaussian is (-1)*gaussian of the main peak
            flux_reduced_gaussian = lambda xi: -1*gaussian(xi, A2_fit, mu2_fit,sigma2_fit)
            
            flux_reduced = flux_reduced_gaussian(x)

            cont = lambda xi: background(xi,c0_fit,c1_fit)#three_gaussian_poly(x,*params) + flux_reduced_gaussian(x)
        elif fit=="Na":
            height=np.max(y)-np.min(y)
            initial_guess = [2,0.5,height,central_wavelength,1,height,2,1,4.5]
            params, covariance = curve_fit(two_gaussian_poly, x, y, p0=initial_guess)#input errors!
            
            fit_exp = lambda xi: two_gaussian_poly(xi,*params)
            #print("!!!! lenx",len(x))
            x_fit = np.linspace(np.min(x), np.max(x), 500)
            y_fit = two_gaussian_poly(x_fit, *params)

            c0_fit, c1_fit = params[0],params[1]
            cont = lambda xi: background(xi,c0_fit,c1_fit)
            
            flux_reduced_gaussian = lambda xi: cont(xi) - fit_exp(xi)

            flux_reduced = flux_reduced_gaussian(x)
            


        
        xx=np.linspace(bound1,bound2, 100)  # Generate 100 new points
        
        delta=xx[2]-xx[1]
        
        val=0
    
        for xi in xx:
            
            val+=delta*(flux_reduced_gaussian(xi))/cont(xi)
            #err+=delta*(np.sqrt( (1/cont(xi))**2 * err_flux_reduced **2 + ((flux_reduced_gaussian(xi))/cont(xi)**2)**2 * cont_error(xi)**2 + )

    
    if plots==True:
    
        #plot of error propagated to f
        #plt.fill_between(x, cont(x)-y-gaussian_error(x, params, covariance),cont(x)-y+gaussian_error(x, params, covariance), alpha=0.3, color='red', label="propagated error of f")
        
        
        plt.scatter(x, y, label="Original data", color="black",s=10)
        plt.plot(x,cont(x), label="Continuuum")
        
        plt.scatter(x, flux_reduced, label="Continuum-Flux", color="red",s=3)
        plt.plot(x,flux_reduced_gaussian(x),color="yellow",label="cont-fit",linewidth=0.5)
        plt.plot(x_fit, y_fit, label="fit")
        if fit=="Halpha":
            plt.fill_between(x_fit, y_fit, alpha=0.3, color='gray', label="Integral")
        if fit=="Na":
            plt.fill_between(x, flux_reduced_gaussian(x), alpha=0.3, color='gray', label="Integral")
        plt.xlabel("Wavelength")
        plt.ylabel("Flux")
        plt.legend()
        plt.title("Finding EW")
        plt.show()


    return val,err
    
    

def error_non_parametric(Delta,cont,sigma_c,g,sigma_f,bootstrap=False):

    #g==(c-y)/c
    #computing sigma_g
    
    sigma_g=[]

    if bootstrap==False:
        for i in range(0,len(cont)):
            sigma_g.append(np.sqrt((sigma_f/cont[i])**2 + (g[i]* sigma_c[i] / cont[i])**2))
    else:
        for i in range(0,len(cont)):
            sigma_g.append(np.sqrt((sigma_f[i]/cont[i])**2 + (g[i]* sigma_c[i] / cont[i])**2))
        
    sum=0

    for i in range(0,len(sigma_g)-1):
        sum += (Delta/2)**2 * (sigma_g[i]**2 + sigma_g[i+1]**2)

    noise= mad(cont)
    err_integral = np.sqrt(sum)

    return err_integral

#old function that used one sigma_c value for all spectra point (interp(x)))
"""def error_non_parametric(Delta,cont,sigma_c,g,sigma_f):

    #g==(c-y)/c
    #computing sigma_g
    
    sigma_g=[]

    for i in range(0,len(cont)):
        sigma_g.append(np.sqrt((sigma_f[i]/cont[i])**2 + (g[i]* sigma_c / cont[i])**2))
        
    sum=0

    for i in range(0,len(sigma_g)-1):
        sum += (Delta/2)**2 * (sigma_g[i]**2 + sigma_g[i+1]**2)

    noise= mad(cont)
    err_integral = np.sqrt(sum)

    return err_integral"""

## Maps ##
#parametric#
def EW_map_parametric(cube_region,wave,MUSE_err,central_wavelength,mode="peaks",kernel_size=3,method=0, plots=False,fit="Halpha"):
        
    
    x_len=len(cube_region[0][0])
    y_len=len(cube_region[0])
    
    ew_map=np.zeros((x_len, y_len))
    error_map=np.zeros((x_len, y_len))
    
    x_min=central_wavelength-50
    x_max=central_wavelength+50
            
    for i in range(0,x_len):
        for j in range(0,y_len):
            
            spec=cube_region[:,j,i]
            
            # chop data
            x_chopped,y_chopped=chop_data(wave,spec,x_min,x_max)
            
            
            # smooth data
            y_smooth=smooth_spectra(y_chopped,kernel_size)
            
            # fit to continuum
            if fit=="Halpha":
                aux=continuum_old(x_chopped,y_smooth,mode)
            elif fit=="Na":
                aux=continuum_line(x_chopped,y_smooth,mode)

            if(aux==None): # skipping the i,j pixel in case we cannot find the continuum
                map[i,j]=np.nan
                continue 
            else:
                continuum_fit=aux[0]
                x_cont=aux[1]
                y_cont=aux[2]
                continuum_error=aux[3]
            
            y_continuum_fit = continuum_fit(x_chopped)          
            
            
            # measuring EW
            """if i==21 and j==15:
                plots=True"""
            ew,err=EW_parametric(x_chopped,y_smooth,MUSE_err,continuum_fit,continuum_error,method,plots,fit,central_wavelength=central_wavelength)
            print(np.min(x_chopped),np.max(x_chopped))
            print("EW = %.3f"%ew," +/- %.3f"%err," at (i,j)=",i,",",j)
            
            ew_map[i,j]=ew
            error_map[i,j]=err
            
    return ew_map, error_map

def EW_map_non_parametric(cube_region,wave,central_wavelength,mode,kernel_size=3,plots=False,velocity_window=1000):

    x_len=len(cube_region[0][0])
    y_len=len(cube_region[0])
    
    ew_map=np.zeros((x_len, y_len))
    err_map=np.zeros((x_len, y_len))
    
    
    for i in range(0,x_len):
        for j in range(0,y_len):
            
            spec=cube_region[:,j,i]
            
            x_chopped,y_chopped=chop_data(wave,spec,central_wavelength-50,central_wavelength+50)
            
            # smooth data
            y_smooth=smooth_spectra(y_chopped,6) # this is not doing anything


            # compute continuum with kernel
            x_cont,y_cont=filterout_peaks(x_chopped,y_smooth,mode)
            
            kernel = cosine_kernel(kernel_size)
            cont = convolve1d(y_cont, kernel, mode='nearest')
            interp=interp1d(x_cont, cont, kind='cubic')
            
            #max=np.argmax(y_smooth)
            #b1=x_chopped[max]-10
            #b2=x_chopped[max]+10
            #b1=central_wavelength-10
            #b2=central_wavelength+10
            b1=central_wavelength*(1-velocity_window/(3*10**5))
            b2=central_wavelength*(1+velocity_window/(3*10**5))

            x,y=chop_data(x_chopped,y_smooth,b1,b2)
            
            continuum = interp(x)

            
            # Compute the excess intensity above the continuum            
            excess_intensity = (continuum-y)/continuum

            # Integrate the excess intensity (area over the continuum)
            #area_over_continuum = trapezoid(excess_intensity, x)
            
            # Interpolating before integrating, so that we have more points
            
            g = interp1d(x, excess_intensity, kind='cubic')

            xx=np.linspace(np.min(x),np.max(x), 100)  # Generate 100 new points
            excess_intensity = g(xx)
            

            # Integrate the excess intensity (area over the continuum)
            area_over_continuum = trapezoid(excess_intensity, xx)


            # EW error computation
            err_cont=mad(interp(xx))
            err_f=mad(y)
            err=error_non_parametric(xx[2]-xx[1],interp(xx),err_cont,g(xx),err_f)

            """if i==21 and j==15:
                plots=True"""


            if plots==True:
                plt.scatter(x_cont,y_cont,color="yellow",label="points for continuum")
                plt.plot(x_chopped,y_smooth,label="smooth spectra")
                plt.plot(x, continuum-y, label="cont-spec", color="black")
                plt.plot(x, continuum, label="Continuum", linestyle="dashed", color="red")
                plt.fill_between(x, (continuum-y), 0, alpha=0.3, color="green", label="Excess area")
                plt.xlabel("Wavelength")
                plt.ylabel("Intensity")
                plt.legend()
                plt.show()

            
            ew=area_over_continuum
            print(f"Integral of area over continuum divided by continuum: {area_over_continuum:.3f} +/- {err:.3f} at (i,j)=",i,", ",j)
            
            ew_map[i,j]=ew
            err_map[i,j]=err
    return ew_map,err_map



def velocity(x,y,cont,lambda_rest):

   
    c = 3*10**5 # in km/s

    x,y=chop_data(x,y,lambda_rest-6,lambda_rest+6)


    num,denom=0,0
    for i in range(len(x)):
        denom += 1-y[i]/cont(x[i])
        num +=  (1-y[i]/cont(x[i])) * x[i]

    v = c/lambda_rest * (num/denom - lambda_rest)

    """if v>0:
        plt.plot(x,y)
        plt.axvline(x=num/denom)
        plt.show()"""

    return v

# computing the EW from a fit to flux (continuum+gaussian)

def velocity_parametric(x,y,MUSE_err,rest_wavelenght,i,j):


    max=np.argmax(y)
    bound1,bound2=x[max]-10,x[max]+10
    err=0    


    y_err=np.full(len(y), mad(y))#np.sqrt(np.median(ebulge, axis=(1, 2)));


    try:
        #c0, c1, A1, sigma1, A2, mu2, sigma2, A3, sigma3
        initial_guess = [1, 1, np.max(y)/3, 5, np.max(y), rest_wavelenght, 3, np.max(y)/3, 5]
        params, covariance = curve_fit(three_gaussian_poly, x, y, p0=initial_guess, maxfev=10000, sigma=y_err, absolute_sigma=True)
        c0_fit, c1_fit, A1_fit, sigma1_fit, A2_fit, mu2_fit, sigma2_fit, A3_fit, sigma3_fit = params
                
        x_fit = np.linspace(np.min(x), np.max(x), 500)
        y_fit = three_gaussian_poly(x_fit, *params)


        val = 3*10**5 * (mu2_fit-rest_wavelenght) / rest_wavelenght
        #c/lambda_rest * (num/denom - lambda_rest)
        err = 3*10**5 / rest_wavelenght * (np.sqrt(covariance[6,6]))
        
        return val,err

    except RuntimeError:
        print(f"Iteration {i}: Fit failed, skipping...")
        return np.nan,np.nan

    
    
# non parametric map
def velocity_map(cube_region,wave,lambda_rest,kernel_size=3,mode="both"):

    x_len=len(cube_region[0][0])
    y_len=len(cube_region[0])
    
    map=np.zeros((x_len, y_len))
    
    
    for i in range(0,x_len):
        for j in range(0,y_len):
            
            spec=cube_region[:,j,i]

            # chop data
            b1=lambda_rest-40
            b2=lambda_rest+40
            x_chopped,y_chopped=chop_data(wave,spec,b1,b2)
                        
            # smooth data
            y_smooth=smooth_spectra(y_chopped,kernel_size)
                        
            # fit to continuum
            #cont=continuum_old(x_chopped,y_smooth,mode="peaks")[0]

            # compute continuum with kernel
            x_cont,y_cont=filterout_peaks(x_chopped,y_smooth,mode)
            
            kernel = cosine_kernel(kernel_size)
            cont = convolve1d(y_cont, kernel, mode='nearest')
            interp=interp1d(x_cont, cont, kind='cubic')
            plt.axvline(x=lambda_rest,label="central wavelength")

            continuum = interp
            
            #novo
            plt.plot(x_chopped,y_chopped)
            aa,bb=chop_data(x_chopped,y_chopped,lambda_rest-4,lambda_rest+4)
            plt.plot(aa,bb,color="black")
            plt.show()
            
            map[i,j]=velocity(x_chopped,y_chopped,continuum,lambda_rest)

    return map

#parametric#
def velocity_map_parametric(cube_region,wave,MUSE_err,rest_wavelenght,kernel_size=3):
        
    
    x_len=len(cube_region[0][0])
    y_len=len(cube_region[0])
    
    v_map=np.zeros((x_len, y_len))
    error_map=np.zeros((x_len, y_len))
    
    x_min=rest_wavelenght-40
    x_max=rest_wavelenght+40
            
    for i in range(0,x_len):
        for j in range(0,y_len):
            
            spec=cube_region[:,j,i]
            
            # chop data
            x_chopped,y_chopped=chop_data(wave,spec,x_min,x_max)
            
            # smooth data
            y_smooth=smooth_spectra(y_chopped,kernel_size)
                   
            # measuring velocity
            vel,err=velocity_parametric(x_chopped,y_smooth,MUSE_err,rest_wavelenght,i,j)

            print("velocity = %.3f"%vel," +/- %.3f"%err," at (i,j)=",i,",",j)
            
            v_map[i,j]=vel
            error_map[i,j]=err
            
    return v_map, error_map


# matching MUSE stars to Gaia

def match_gaia(sources,header,ra,dec,width=0.2,height=0.2):
    

    Gaia.MAIN_GAIA_TABLE = "gaiaedr3.gaia_source"#edr3 or dr2
    Gaia.ROW_LIMIT = -1

    ## get ra,dec from WCS astrometry header
    wcs_header = WCS(header)
    coords = wcs_header.pixel_to_world(sources[:,0],sources[:,1], np.full(len(sources), 0))

    print(coords)
    ## get Gaia catalog around center ra/dec values
    cencoord = SkyCoord(ra=ra,dec=dec,unit=(u.deg,u.deg),frame='icrs')


    width,height = u.Quantity(width, u.deg),u.Quantity(height, u.deg)
    gaia_stars = Gaia.query_object_async(coordinate=cencoord, width=width, height=height)
    gaia_coords = SkyCoord(ra=gaia_stars['ra'],dec=gaia_stars['dec'])

    ## match catalogs
    gidx, gd2d, gd3d = coords[0].match_to_catalog_sky(gaia_coords)
    gbestidx=(gd2d.deg < 0.00027778)# 0.00027778 corresponds to 1 arcsec  0.008)                         #<0.00015deg=0.54''

    ## output variables
    star_ra,star_dec = np.zeros(len(sources),dtype=float),np.zeros(len(sources),dtype=float)
    star_ra[:],star_dec[:] = np.nan,np.nan
    star_ra[gbestidx] = gaia_stars['ra'][gidx[gbestidx]]
    star_dec[gbestidx] = gaia_stars['dec'][gidx[gbestidx]]
    star_par,star_parer = np.zeros(len(sources),dtype=float)*np.nan,np.zeros(len(sources),dtype=float)*np.nan
    star_par[gbestidx] = gaia_stars['parallax'][gidx[gbestidx]]
    star_parer[gbestidx] = gaia_stars['parallax_error'][gidx[gbestidx]]

    return star_ra,star_dec,star_par,star_parer

def gaia_parameters(matched_ras,matched_decs):
    star_ra=matched_ras
    star_dec=matched_decs
    
    parallax_array = np.full(len(star_ra), np.nan)
    parallax_err_array = np.full(len(star_ra), np.nan)
    eff_t_array = np.full(len(star_ra), np.nan)
    surface_g_array = np.full(len(star_ra), np.nan)
    metallicity_array = np.full(len(star_ra), np.nan)
    mean_mag = np.full(len(star_ra), np.nan)

    
    for i in range(len(star_ra)):
        
        ra = star_ra[i]
        dec = star_dec[i]

        if np.isnan(ra) or np.isnan(dec):
            continue  # skip if either value is NaN

        print(f"Searching for star with RA = {ra}, Dec = {dec}")

        coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame='icrs')
        radius_deg = (1 * u.arcsec).to(u.deg).value

        query = f"""
        SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.parallax, g.parallax_error,
           a.teff_gspphot, a.logg_gspphot, a.mh_gspphot
        FROM gaiadr3.gaia_source AS g
        LEFT JOIN gaiadr3.astrophysical_parameters AS a
          ON g.source_id = a.source_id
        WHERE 1=CONTAINS(
          POINT('ICRS', g.ra, g.dec),
          CIRCLE('ICRS', {coord.ra.deg}, {coord.dec.deg}, {radius_deg})
        )
        """



        try:
            job = Gaia.launch_job_async(query)
            result = job.get_results()
            print("warning")
            print(result.columns)

            if len(result) == 0:
                print("No match found.")
            else:
                parallax_array[i] = result[0]["parallax"]
                parallax_err_array[i] = result[0]["parallax_error"]
                eff_t_array[i] = result[0]["teff_gspphot"]
                surface_g_array[i] = result[0]["logg_gspphot"]
                metallicity_array[i] = result[0]["mh_gspphot"]
                mean_mag[i] = result[0]["phot_g_mean_mag"]
                
                """print(f"Parallax: {result[0]['parallax']} ± {result[0]['parallax_error']}")
                print(f"Effective temperature: ", result[0]['teff_gspphot'])
                print(f"Surface gravity log(g): ", result[0]['logg_gspphot'])
                print(f"Metalicity: ", result[0]['mh_gspphot'])#feh_gspspec
                print(f"Mean magnitude: ", result[0]['phot_g_mean_mag'])"""

        except Exception as e:
            print(f"Query failed for index {i}: {e}")

        #print(" ")
    return parallax_array,parallax_err_array,eff_t_array,surface_g_array,metallicity_array, mean_mag


"""def EW_point_sources(cube, sources, wave, na_rest,radius=0,v=600,plots=False):
    EW_array=[]
    EW_err_array=[]
    SNR_array=[]
    for i in range(0,len(sources)):
        
        y_pos=sources[i][1]
        x_pos=sources[i][0]

        data=circular_aperture(cube,x_pos, y_pos, radius)
        

        
        x_chopped,y_chopped=chop_data(wave,data,na_rest-80,na_rest+80)

        y_smooth=smooth_spectra(y_chopped,kernel_size=6)
        # continuum
        x,y=x_chopped,y_smooth
        x_cont,y_cont=filterout_peaks(x,y,mode="both")

        noise = mad(y_cont)

        kernel_size=60
        kernel = cosine_kernel(kernel_size)
        cont = convolve1d(y_cont, kernel, mode='nearest')
        interp=interp1d(x_cont, cont, kind='cubic')

        

        #v=600#
        bound1=na_rest*(1-v/(3*10**5))

        bound2=na_rest*(1+v/(3*10**5))
        x,y=chop_data(x,y,bound1,bound2)

        cont = interp(x)

        # Compute the excess intensity above the continuum
        excess_intensity = (cont-y)/cont
        err_f=mad(y)
        g = interp1d(x, excess_intensity, kind='cubic')

        if plots==True:
            plt.figure(figsize=(10, 8))
            plt.plot(x_chopped,y_smooth, label="Circular aperture spec.")

            plt.fill_between(x, (cont-y)/cont, 0, alpha=0.3, color="green", label="Excess area")
            #plt.plot(x,excess_intensity,label="integral")
            plt.plot(x,cont-y,label="cont-y")
            #plt.plot(x,cont,label="continuum")
            plt.plot(x_cont,interp(x_cont),label="continuum")
            plt.plot(x,y,color="red",label="flux")
            plt.legend()
            plt.show()
        # Integrate the excess intensity (area over the continuum)
        area_over_continuum = trapezoid(excess_intensity, x)
        #continuum_summed = simps(continuum_fit(x), x)

        # Compute uncertainty

        err_cont=mad(interp(x))
        err=error_non_parametric(x[2]-x[1],interp(x),err_cont,g(x),err_f)

        #err += (x[2]-x[1]) * noise  * np.sqrt(len(x)) # adding noise estimate to the error estimate
        #err=np.sqrt(noise)
        SNR=np.nanmedian(y/mad(y))
        print("WARNING: in line above I need to use MUSE errors")

        print(f"EW= {area_over_continuum:.2f}"," +/- ", err)
        print("SNR is ",SNR)

        EW_array.append(area_over_continuum)
        EW_err_array.append(err)
        #SNR_array.append(SNR)


    return EW_array, EW_err_array#, np.array(SNR_array)"""

# estimate flux error of just one spec

def estimate_spec_err(x_cont,y_cont,interp):

    yerr_wrong=0
    for k in range(len(y_cont)):
        yerr_wrong+=(y_cont[k]-interp(x_cont[k]))**2
        yerr_wrong=np.sqrt(yerr_wrong)
    #print("The wrong flux error was ", yerr_wrong)

    
    residuals = y_cont - interp(x_cont)
    yerr = np.sqrt(np.mean(residuals**2))

    #print("The corrected flux error now is ", yerr)
    return yerr



# estimate flux error of a cube

def estimate_flux_error(cube,wave,waveleconconngth,kernel_size): #this can be cleaned and optimized

    data, new_wave = cube, wave # I changed the function so that I already input the trimmed data
    #data, new_wave = chop_data_cube(cube, wave, wavelength-80, wavelength+80)
    start_time = time.time()

    errcube=[]
    for i in range(len(data[1])):
        region_err=[]
        print("i=",i)
        for j in range(len(data[1][1])):

            spectrum = data[:, i, j]
            x_chopped,y_chopped=new_wave,spectrum#chop_data(new_wave,spectrum,wavelength-80,wavelength+80)

            if np.isnan(np.sum(y_chopped))==True:
                
                err = [np.nan]*len(new_wave)
            else:

                # continuum
                x_cont,y_cont=filterout_peaks(x_chopped,y_chopped,low=33, high=60,mode="peaks")

                
                kernel = cosine_kernel(kernel_size)
                cont = convolve1d(y_cont, kernel, mode='nearest')

                interp=interp1d(x_cont, cont, kind='cubic')


                # estimating flux errors like in Santiago's paper
                yerr=estimate_spec_err(x_cont,y_cont,interp)
                err = [yerr]*len(new_wave)
                
                
                
            region_err.append(err)
        errcube.append(region_err)

        print("--- %s seconds ---" % (time.time() - start_time))
        
    return np.transpose(errcube, (2, 0, 1))


## bootstrap ##

def bootstrap_error_on_sum(flux, n_boot=1000, seed=None):
    """
    flux is shape (n_wavelengths, n_pixels)
    returns: error on summed spectrum, shape (n_wavelengths,)
    """
    if seed is not None:
        np.random.seed(seed)

    n_wave, n_pix = flux.shape
    print("bootstraping, n_wave, n_pix is", n_wave, n_pix)
    boot_sums = np.empty((n_boot, n_wave))

    for b in range(n_boot):
        idx = np.random.randint(0, n_pix, n_pix)
        boot_sums[b] = np.nansum(flux[:, idx], axis=1)

    return np.nanstd(boot_sums, axis=0, ddof=1)


def fit_continuum(x, y, wavelength, v, width_A=25, nsigma=3, n_iter=3):
    
    dx = np.median(np.diff(x))
    k = cosine_kernel(2 * int(round(width_A / dx / 2)) + 1)
    #old
    """
    good = (x < lo ) | (x > hi )        # everything outside the line integration window
    """

    #new
    # Mask ONLY the narrow line region (e.g., +-700 km/s)
    if v >=700:
        vv=0.7*v #masking only for SN data, not for galaxies because those have narrow lines
    else:
        vv=v
    bound1=wavelength*(1-vv/(3*10**5))
    bound2=wavelength*(1+vv/(3*10**5))
    
    good = (x < bound1) | (x > bound2)
    # end of new


    keep_window = good.copy()

    for _ in range(n_iter):
        
        yfill = np.interp(x, x[good], y[good])           # bridge masked pixels
        cont = convolve1d(yfill, k, mode='nearest')      # smooth
        r = y - cont
        #sigma = max(1.4826 * np.median(np.abs(r[good])), noise)
        #good = keep_window & (np.abs(r) < nsigma * sigma)
        good = keep_window & (np.abs(r) < nsigma * 1.4826 * np.median(np.abs(r[good])))

    yfill = np.interp(x, x[good], y[good])
    cont = convolve1d(yfill, k, mode='nearest')

    return cont, good


#new bestcontinuum func
def best_params(x, y, wavelength, v, Ws=np.arange(30, 206, 10), nsigs=(1.5, 2.0, 2.5, 3.0, 3.5, 4.0), fine_step=5):

    def snr(W, ns):
        try:
            ew, err, _ = EW_voronoi_bins(np.array([y]), x, wavelength, v=v, kernel_width_A=W,
                                      n_sigma=ns, plots=False, text=False)
            return abs(ew[0] / err[0])
        except Exception:
            return np.nan

    # coarse pass
    coarse = np.array([[snr(W, ns) for ns in nsigs] for W in Ws])
    i, j = np.unravel_index(np.nanargmax(coarse), coarse.shape)

    # fine pass: finer kernel steps centred on the coarse peak, same nsigma
    Wf = np.arange(max(Ws[i] - 15, 30), Ws[i] + 15 + fine_step, fine_step)
    fine = np.array([snr(W, nsigs[j]) for W in Wf])
    k = np.nanargmax(fine)
    return Wf[k], nsigs[j], fine[k]

# computes m_c (Å^-1) over a +-50 Å window around central_wavelength
def compute_continuum_slope(x_nodes, cont_nodes, central_wavelength):
  
    mask = (x_nodes >= central_wavelength - 50) & (x_nodes <= central_wavelength + 50)
    x_win = x_nodes[mask]
    c_win = cont_nodes[mask]

    if len(x_win) < 2:
        return 0.0

    c_mean = np.mean(c_win)
    if c_mean == 0:
        return 0.0

    slopes = np.abs(np.diff(c_win) / np.diff(x_win))
    m_c = np.mean(slopes) / c_mean
    return m_c


#kernel_widt=96.5
def EW_voronoi_bins(spectra_per_bin, wave, wavelength,spectra_err_per_bin=None,v=600,n_sigma=3,plots=True,kernel_width_A=130,titles=[],save="", text=True):#spectra_per_bin, wave, na_rest,v=600,plots=True,N=5):
    EW_array=[]
    EW_err_array=[]
    m_c_array = []
    for i in range(0,len(spectra_per_bin)):
        
        
        data=spectra_per_bin[i,:]

        # defining integration window
        bound1=wavelength*(1-v/(3*10**5))
        bound2=wavelength*(1+v/(3*10**5))

        x_chopped, y_chopped = chop_data(wave, data, wavelength-100, wavelength+100)
        ok = np.isfinite(x_chopped) & np.isfinite(y_chopped) #dropping NaN values
        x_all, y_all = x_chopped[ok], y_chopped[ok]

        if len(x_all) < 10:
            print("Skipping: only", len(x_all), "valid pixels in window")
            EW_array.append(np.nan); EW_err_array.append(np.nan); m_c_array.append(np.nan)
            continue

        #new oct 2026wavelength, v, width_A=25, nsigma=3, n_iter=3):
        
        cont_all, good = fit_continuum(x_all, y_all, wavelength, v, nsigma=n_sigma, width_A=kernel_width_A)
        interp = interp1d(x_all, cont_all, kind='cubic')
        x_cont, y_cont = x_all[good], y_all[good]
        
        # estimating continuum slope
        m_c = compute_continuum_slope(x_all, cont_all, wavelength)

        
        # estimating flux errors like in Santiago's paper
        if spectra_err_per_bin is None:

            """# select points outside the absorption line
            outside_line = (x_all < bound1) | (x_all > bound2)

            x_noise = x_all[outside_line]
            y_noise = y_all[outside_line]

            
            sigma_f = estimate_spec_err(x_noise, y_noise, interp)"""

            # Exclude the absorption line
            outside_line = (x_all < bound1) | (x_all > bound2)

            # Residuals outside the line
            residuals = y_all[outside_line] - cont_all[outside_line]

            # RMS (orMAD) flux uncertainty
            #sigma_f = np.sqrt(np.mean(residuals**2)) #this is what is done in snatiago's paper, but i want to do MAD instead so that any emission or absorption lines do not affect the estimate of the noise (they cancel out)
            sigma_f = median_abs_deviation(residuals,scale='normal')
            
        
            #sigma_f = estimate_spec_err(x_cont, y_cont, interp)
        else:
            print("Warning: using inputted errcube for spectra error")
            _, err_chopped = chop_data(wave, spectra_err_per_bin[i], wavelength-100, wavelength+100)
            sigma_f = err_chopped[ok]

        

        #################
        
        


        x_win, y_win = chop_data(x_all, y_all, bound1, bound2)
        cont = interp(x_win)
        
        
        if len(x_all)==0:
            print("Warning!! no points to interpolate")
        


        # estimating continuum error
        cont1, _ = fit_continuum(x_all, y_all, wavelength, v, nsigma=n_sigma, width_A=kernel_width_A*1.25)
        cont2, _ = fit_continuum(x_all, y_all, wavelength, v, nsigma=n_sigma, width_A=kernel_width_A*0.75)
        auxcont1 = interp1d(x_all, cont1, kind='cubic')
        auxcont2 = interp1d(x_all, cont2, kind='cubic')

        a1, a2 = auxcont1(x_win), auxcont2(x_win)
        #c_avg = (cont + a1 + a2) / 3
        #err_cont = np.sqrt((cont-c_avg)**2 + (a1-c_avg)**2 + (a2-c_avg)**2)
        
        ###new
        continuum_models = np.array([cont, a1, a2])
        err_cont = np.std(continuum_models,axis=0,ddof=0)
        
        ##new

        # Compute the excess intensity above the continuum
        excess_intensity = (cont-y_win)/cont
        
        err_f=sigma_f
        #print(err_f)

        
        g = interp1d(x_win, excess_intensity, kind='cubic')

        

        # Integrate the excess intensity (area over the continuum)
        area_over_continuum = trapezoid(excess_intensity, x_win)
        

        #### estimating window error
        x2,y2=chop_data(x_all,y_all,bound1-0.125*(bound2-bound1),bound2+0.125*(bound2-bound1))
        cont2 = interp(x2)
        excess_intensity2 = (cont2-y2)/cont2
        area_over_continuum2 = trapezoid(excess_intensity2, x2)

        x3,y3=chop_data(x_all,y_all,bound1+0.125*(bound2-bound1),bound2-0.125*(bound2-bound1))
        cont3 = interp(x3)
        excess_intensity3 = (cont3-y3)/cont3
        area_over_continuum3 = trapezoid(excess_intensity3, x3)

        # Compute uncertainty
        if spectra_err_per_bin is None:
            bootstrap=False
        else:
            bootstrap=True

        # sigma_sys: EW at 8 line-free positions in the same window (should be ~0)
        
        offsets = offsets = np.array([-70, -50, -30, 30, 50, 70])#np.array([-90, -70, -50, -30, 30, 50, 70, 90])
        centers = wavelength + offsets

        ews0 = []
        for c in centers:

            b1 = c * (1 - v / (3 * 10**5))
            b2 = c * (1 + v / (3 * 10**5))

            m = (x_all >= b1) & (x_all <= b2)
            
            
            if m.sum() < 4:
                continue
            
            ews0.append(trapezoid((cont_all[m] - y_all[m]) / cont_all[m], x_all[m]))
        #print("Control EWs:", ews0)
        #print("Mean:", np.mean(ews0))
        #print("Std:", np.std(ews0, ddof=1))
        sigma_sys = np.std(ews0, ddof=1)
        
        err=error_non_parametric(x_win[2]-x_win[1],interp(x_win),err_cont,g(x_win),err_f,bootstrap)
        
        #print("err without sigma_sys is ", np.sqrt(err**2+(area_over_continuum-area_over_continuum2)**2+(area_over_continuum-area_over_continuum3)**2), " and err with sigma_sys is ", np.sqrt(err**2+(area_over_continuum-area_over_continuum2)**2+(area_over_continuum-area_over_continuum3)**2 + sigma_sys**2))
        #print("   ")

        err=np.sqrt(err**2+(area_over_continuum-area_over_continuum2)**2+(area_over_continuum-area_over_continuum3)**2 + sigma_sys**2)

        ##temporary checks
        # Wavelength integration weights (trapezoidal rule)
        dx = np.diff(x_win)

        weights = np.empty(len(x_win))
        weights[0] = dx[0] / 2
        weights[-1] = dx[-1] / 2

        if len(x_win) > 2:
            weights[1:-1] = (dx[:-1] + dx[1:]) / 2

        # Flux uncertainty inside the line
        sf = np.broadcast_to(np.asarray(sigma_f), cont.shape)

        # Contribution from flux noise
        err_flux = np.sqrt(
            np.sum((weights * sf / cont)**2)
        )

        # Contribution from continuum uncertainty
        err_cont_EW = np.sqrt(
            np.sum((weights * (1-excess_intensity)
                    * err_cont / cont)**2)
        )

        # Combined propagated uncertainty
        err_prop = np.sqrt(err_flux**2 + err_cont_EW**2)

        # Integration window uncertainty
        err_window = np.sqrt(
            (area_over_continuum-area_over_continuum2)**2
            + (area_over_continuum-area_over_continuum3)**2
        )

        # Final uncertainty
        err_total = np.sqrt(
            err_prop**2 + err_window**2 + sigma_sys**2
        )

        """print("\n------ EW ERROR BUDGET ------")
        print("EW:", area_over_continuum)
        print("Flux contribution:", err_flux)
        print("Continuum contribution:", err_cont_EW)
        print("Window contribution:", err_window)
        print("Systematic contribution:", sigma_sys)
        print("Total EW uncertainty:", err_total)

        print("\n------ FRACTIONAL CONTRIBUTIONS ------")
        total_var = err_total**2

        print("Flux:", 100*err_flux**2/total_var, "%")
        print("Continuum:", 100*err_cont_EW**2/total_var, "%")
        print("Window:", 100*err_window**2/total_var, "%")
        print("Systematic:", 100*sigma_sys**2/total_var, "%")"""
        ##end of temporary checks
        ####
        if plots or save:
            
            plt.figure(figsize=(6, 4))#10,8  
            plt.fill_between(x_all,y_all- sigma_f,y_all + sigma_f,color='blue',alpha=0.15)
            if len(titles)!=0:
                plt.title("Aperture of "+str(titles[i])+" pixels")
            


            plt.plot(x_all,y_all, label="Flux",color="gray")

            plt.ylabel("Flux", fontsize=15)#30
            plt.xlabel(r"Rest wavelength  ($\AA$)", fontsize=15)#30)

            
            #plt.plot(x_cont,interp(x_cont),label="Continuum",color="Orange")
            plt.plot(x_all, cont_all, label="Continuum", color="Orange")
            plt.plot(x_cont, y_cont, '.', color='blue', ms=2)
            plt.plot(x_all[~good], y_all[~good], '.', color='red', ms=2)


            plt.plot(x_win,y_win,color="black")
            plt.axvline(x=wavelength,label="Na I D",color="Gray")
            
            
            plt.yticks(fontsize=10)#25)
            ticks = np.linspace(np.min(x_all), np.max(x_all), 5)
            plt.xticks(ticks,fontsize=10)#25
            plt.text(0.98, 0.02, f"EW={area_over_continuum:.2f} +/- {err:.2f}", ha='right', va='bottom', transform=plt.gca().transAxes,fontsize=15)
            for c in centers:
                plt.axvline(x=c, color='blue', linestyle='dotted', alpha=0.2)
            
            plt.legend(fontsize=10)#20

            if save:
            
                save = save.replace(".pdf", f"EW={area_over_continuum:.2f}.pdf")
            
                print("## Saving image with name ", save)
                plt.savefig(save, bbox_inches='tight')

                        
            if plots:
                plt.show()



            
            plt.close()

        ###

        
        if text:

            print(f"\nEW = {area_over_continuum:.2f}"," +/- ", err)
            

        EW_array.append(area_over_continuum)
        EW_err_array.append(err)
        m_c_array.append(m_c)


    
    return EW_array, EW_err_array, m_c_array


def EW_theoretical_spectra(wavelength,flux, na_rest,plots=False):
    EW_array=[]
    EW_err_array=[]


    x_chopped,y_chopped=chop_data(wavelength,flux,na_rest-80,na_rest+80)

    
    x_chopped,y_chopped=average_duplicate_wavelengths(x_chopped,y_chopped)
    # continuum
    x,y=x_chopped,y_chopped
    x_cont,y_cont=filterout_peaks(x,y,mode="both")

    kernel_size=60
    kernel = cosine_kernel(kernel_size)
    cont = convolve1d(y_cont, kernel, mode='nearest')

    interp=interp1d(x_cont, cont, kind='cubic')



    v=500
    bound1=na_rest*(1-v/(3*10**5))

    bound2=na_rest*(1+v/(3*10**5))
    x,y=chop_data(x,y,bound1,bound2)

    cont = interp(x)

    # Compute the excess intensity above the continuum
    excess_intensity = (cont-y)/cont
    err_f=mad(y)
    g = interp1d(x, excess_intensity, kind='cubic')

    if plots==True:
        plt.plot(x,excess_intensity)
        plt.show()
    # Integrate the excess intensity (area over the continuum)
    area_over_continuum = trapezoid(excess_intensity, x)
    #continuum_summed = simps(continuum_fit(x), x)

    # Compute uncertainty
    err_cont=mad(interp(x))
    err=error_non_parametric(x[2]-x[1],interp(x),err_cont,g(x),err_f)

    print(f"EW= {area_over_continuum:.2f}"," +/- ", err)
    EW_array.append(area_over_continuum)
    EW_err_array.append(err)
    return EW_array, EW_err_array


def Na_EW_to_AV(EWs, EWs_e, Rv):
    AVs=3.1*10**(np.multiply(1.17,EWs)-1.85)
    
    #error of Av
    dAV_dEW = Rv * np.log(10) * 1.17 * 10**(np.multiply(1.17 ,EWs) - 1.85)
    err_from_EW = dAV_dEW * EWs_e
    
    err_from_calib = AVs * np.log(10) * 0.08 #err from poznanski relation
    AVs_err = np.sqrt(err_from_EW**2 + err_from_calib**2)
    return AVs,AVs_err

def AV_to_Na_EW(AVs, AVs_e, Rv):
    
    AVs = np.asarray(AVs, dtype=float)
    AVs_e = np.asarray(AVs_e, dtype=float)

    EWs = (np.log10(AVs / Rv) + 1.85) / 1.17

    # Propagate uncertainty from Av
    dEW_dAV = 1 / (1.17 * np.log(10) * AVs)
    EWs_err = dEW_dAV * AVs_e

    return EWs, EWs_err

def generate_spectra(model,stars_data,figures=False):

    spectra=[]
    RES=20000
    for i in range(0,len(stars_data)):
        model_param = {'teff':stars_data.iloc[i]['teff'], 'logg':stars_data.iloc[i]['logg'], 'feh':stars_data.iloc[i]['met'], 'distance':1/stars_data.iloc[i]['parallax']}

        model_box = model.get_model(model_param=model_param, spec_res=RES)
        model_ext = model.get_model(model_param=model_param, spec_res=RES)

        if figures==True:
            print(model_box.open_box())

            fig = plot_spectrum(boxes=[model_box, model_ext],
                            filters=['MKO/NSFCam.J', 'MKO/NSFCam.H', 'MKO/NSFCam.K', 'MKO/NSFCam.Lp', 'MKO/NSFCam.Mp'],
                            legend={'loc': 'upper right', 'frameon': False, 'fontsize': 8.5},
                            figsize=(7., 3.),
                            output=None)

        b1,b2=(5890-30)*0.0001,(5896+30)*0.0001

        x=model_box.wavelength
        #x*=10000
        y=model_box.flux

        spectra.append([x,y])

    return spectra


def compute_ebv_gas(Ha_flux, Hb_flux, law='calzetti'):
    """
    Calculate E(B-V) for the ionized gas using the Balmer decrement.

    Parameters:
    - Ha_flux: Observed H-alpha flux
    - Hb_flux: Observed H-beta flux
    - law: 'calzetti' or 'cardelli'

    Returns:
    - E(B-V) value (float)
    """
    # Intrinsic ratio from case B recombination
    intrinsic_ratio = 2.86

    # Extinction coefficients
    if law == 'calzetti':
        k_Ha = 3.33
        k_Hb = 4.60
    elif law == 'cardelli':
        k_Ha = 2.535
        k_Hb = 3.609
    else:
        raise ValueError("Choose 'calzetti' or 'cardelli' for extinction law")

    # Observed ratio
    observed_ratio = Ha_flux / Hb_flux

    # Avoid log of negative or zero
    if observed_ratio <= intrinsic_ratio:
        return 0.0

    # Compute E(B-V)
    ebv = (2.5 / (k_Hb - k_Ha)) * np.log10(observed_ratio / intrinsic_ratio)
    return ebv

