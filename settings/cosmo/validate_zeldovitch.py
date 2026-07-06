import pyablo
import numpy as np
import matplotlib.pyplot as plt
import sys
from scipy.optimize import newton
from scipy import integrate
import scipy.constants as cst
import h5py
import os
from configparser import ConfigParser

xmf_filename = sys.argv[1] #"test_zeldovitch_main.xmf"
target_precision = float(sys.argv[2])
png_filename = sys.argv[3]
if( len(sys.argv) >= 5 ):
  ini_filename = sys.argv[4]
else:
  ini_filename="last.ini"

print("Validate Zeldovitch")
print(f'XMF filename : {xmf_filename}')
print(f'ini filename : {ini_filename}')
print(f'Target Precision : {target_precision}')
print(f'PNG output filename : {png_filename}')

# COSMO FUNCTIONS
def ddplus(a, om, ov):
    if (a==0.0):
        return 0
        
    eta = np.sqrt(om/a+ov*a*a+1.0-om-ov)
    return 2.5/(eta*eta*eta)

#=======================================================

def dplus(a,omegam,omegav):
    eta = np.sqrt(omegam/a+omegav*a*a+1.0-omegam-omegav)
    return eta/a*integrate.quad(lambda a : ddplus(a, omegam, omegav), 0., a)[0]

#=======================================================

def dladt(a,omegam,omegav):
    eta = np.sqrt(omegam/a+omegav*a*a+1.0-omegam-omegav)
    return a*eta

#=======================================================

def fomega(a,omegam,omegav) :                                                    
    if (omegam==1.0 and omegav==0.0):
        return 1.0
    
    omegak = 1.0-omegam-omegav
    eta = np.sqrt(omegam/a+omegav*a*a+omegak)
    return (2.5/dplus(a,omegam,omegav)-1.5*omegam/a-omegak)/(eta*eta)

class zeldovitch_analytical:
  '''
  Analytical formula is based on Semenov, Kravtsov and Diemer, 2022
  "Entropy-conserving Scheme for Modeling Nonthermal Energies in Fluid Dynamics Simulations"
  ApJ supplement series
  '''
  def __init__(self, across, asnap, astart, omegam, omegav, omegab, G, H0, Lbox, Ti=0.0 ):
    
    rhoc = 3 * H0**2 / (8 * np.pi * G)

    self.rho_fact = omegab * rhoc
    self.dplus_ratio = dplus(asnap ,omegam,omegav) / dplus(across ,omegam,omegav)
    self.vfact = (self.dplus_ratio * Lbox / (2*np.pi) * fomega(asnap ,omegam,omegav)*dladt(asnap ,omegam,omegav) * H0)

    self.qgrid = np.linspace(0,1,100000)
    self.xgrid = (self.qgrid + self.dplus_ratio/(2*np.pi) * np.sin(2*np.pi*self.qgrid))*Lbox

  def value( self, x ): 
    q = np.interp(x, self.xgrid, self.qgrid)

    rho = self.rho_fact/( 1 + self.dplus_ratio * np.cos(2*np.pi*q) )
    vx = self.vfact * np.sin(2*np.pi*q)
    if check_temp:
      Temp = Ti * ((astart/asnap)**3 * rho / self.rho_fact)**(gamma0-1)
    else:
      Temp = 0.0
    return (rho,vx,Temp,self.rho_fact)
  
## Reading config file
ini_file = ConfigParser(inline_comment_prefixes=('#',';'))
ini_file.read(ini_filename)

# Physics 
omegam=ini_file.getfloat("cosmology","omegam")
omegav=ini_file.getfloat("cosmology","omegav")
omegab=ini_file.getfloat("cosmology","omegab")
# G = cst.G
# H0 = 2.1753246753246754e-18 
# Lbox = 3.08e23
G = ini_file.getfloat("gravity","4_pi_G") / (4*np.pi)
H0 = ini_file.getfloat("cosmology","H0")
Lbox = ini_file.getfloat("mesh","xmax") - ini_file.getfloat("mesh","xmin")
across = ini_file.getfloat("zeldovitch_pancake","across", fallback=0.16666666) #crossing expansion factor
astart = ini_file.getfloat("cosmology","astart") #initial expansion factor
Ti = ini_file.getfloat("zeldovitch_pancake","Temperature",fallback=0.0) #initial temperature
gamma0 = ini_file.getfloat("hydro", "gamma0",fallback=5.0/3.0)

check_temp = (Ti > 0.0)

# Open output file
reader = pyablo.XdmfReader()
series = reader.readTimeSeries(xmf_filename)
snap = reader.readSnapshot(series[-1])

fields_xmf_filename = series[-1]
hdf5_filename = fields_xmf_filename[0:-3]+"h5"
particles_h5_filename = hdf5_filename[0:10] + "_particles_particles" + hdf5_filename[10:]

has_particles = os.path.exists(particles_h5_filename)

h5_fields = h5py.File(hdf5_filename, 'r')
asnap = h5_fields['scalar_data'].attrs['aexp']
h5_fields.close()

NCells = snap.getNCells()
ids = np.arange( 0, NCells )

gas_enabled = snap.hasAttribute('rho_vx')

# Load fields
px = np.array(snap.getCellsCenter( ids ))[:,0]
rho = np.asarray( snap.readAllFloat('rho') )

## Sorting is only needed for plot
sort_order = np.argsort( px )
px = px[sort_order]
rho = rho[sort_order]

if check_temp:
  rhoS = np.asarray( snap.readAllFloat('rho_S') )  
  rhoS = rhoS[sort_order]


if gas_enabled:
  etot = np.asarray( snap.readAllFloat('e_tot') )
  etot = etot[sort_order]
  rho_u = np.asarray( snap.readAllFloat('rho_vx') )
  rho_u = rho_u[sort_order]
  u = rho_u/rho  
  ek = 0.5 * (rho_u**2.0/rho)
  p_e = (gamma0 - 1) * (etot - ek)

  if check_temp:
    p_s = rhoS * rho**(gamma0-1)
    dual=ini_file.getfloat("hydro","dual_energy_threshold")
    w = np.where((etot - ek)/etot > dual)
    print('Number of cells using energy = ', np.size(w), ' / ', np.size(px))
    p = p_s
    p[w] = p_e[w]
    mp = cst.proton_mass
    kb = cst.Boltzmann
  else:
    p = p_e

if has_particles:
  fpart = h5py.File(particles_h5_filename, 'r')

  particle_px = np.array(fpart['coordinates'])[:,0]
  particle_vx = np.array(fpart['vx'])

  sort_order_part = np.argsort( particle_px )
  particle_px = particle_px[sort_order_part]
  particle_vx = particle_vx[sort_order_part]

if check_temp:
  rho_phys = rho / asnap**3
  p_phys = p / asnap**5
  print('asnap = ', asnap, 'astart = ', astart, 'across = ', across)
  print('proton mass = ', mp, 'Boltzmann = ', kb)
  T = p_phys * mp / (kb * rho_phys * (gamma0-1) * 1.5) # we assume mu = 1
  mean_T = np.mean(T)
  print(f'Mean temperature = {mean_T:.4} K')

formula = zeldovitch_analytical(across, asnap, astart, omegam, omegav, omegab, G, H0, Lbox, Ti)

analytical = np.asarray([ formula.value( x ) for x in px ])

expected_rho = analytical[:,0]
expected_u = analytical[:,1]
if check_temp:
  expected_T = analytical[:,2]
  expected_rho_fac = analytical[:,3]
  mean_expected_T = np.mean(expected_T)
  print(f'Mean expected temperature = {mean_expected_T:.4} K')

if has_particles:
  analytical_part = np.asarray([ formula.value( x ) for x in particle_px ])
  expected_upart = np.asarray(analytical_part[:,1])

# Computing L1 norm
if gas_enabled:
  L1_rho   = np.linalg.norm(rho - expected_rho, ord=1)   / np.linalg.norm(expected_rho, ord=1)
  L1_u   = np.linalg.norm(u - expected_u, ord=1)   / np.linalg.norm(expected_u, ord=1)
  print( f'Cells Velocity; L1 error = {L1_u:.4}' )

  if check_temp:
    L1_temp = np.linalg.norm(T - expected_T, ord=1) / np.linalg.norm(expected_T, ord=1)
else:
  L1_rho = np.linalg.norm(rho - expected_rho, ord=1)

if has_particles:
  L1_upart = np.linalg.norm(particle_vx - expected_upart, ord=1) / np.linalg.norm(expected_upart, ord=1)
  print( f'Particles Velocity; L1 error = {L1_upart:.4}' )

msize = 5
aval = 0.5
aval2 = 0.5
lwidth = 2.0

if check_temp:
  fig, ax = plt.subplots(3, 1, figsize=(9, 9), layout='constrained')
  ax[0].plot(px, expected_rho/expected_rho_fac, '-', label = "Expected",color='orange', linewidth=lwidth, alpha=aval2)
  ax[0].plot(px, rho/expected_rho_fac, '+', label = "Cells", alpha=aval, markersize=msize)
  ax[0].set_yscale('log')
  ax[0].set_xlabel(r'$x/L_\mathrm{box}$')
  ax[0].set_ylabel(r'$\rho/\rho_0$')
  ax[0].set_title(f'Density; L1 error = {L1_rho:.4}')

  ax[1].plot(px, expected_u/1e3, '-', label = "Expected", linewidth=lwidth, color='orange', alpha=aval2)
  ax[1].plot(px, u/1e3, '+', label = f'Cells', alpha=aval, markersize=msize)
  ax[1].set_xlabel(r'$x/L_\mathrm{box}$')
  ax[1].set_ylabel(r'$v_x$ [km/s]')
  ax[1].set_title(f'Velocity; L1 error = {L1_u:.4}')
  ax[1].legend()

  ax[2].plot(px, T, '+', label = f'Cells', alpha=aval, markersize=msize)
  ax[2].set_yscale('log')
  ax[2].set_xlabel(r'$x/L_\mathrm{box}$')
  ax[2].set_ylabel(r'$T$ [K]')
  ax[2].plot(px, expected_T, '-', label = "Expected", linewidth=lwidth, color='orange', alpha=aval2)
  ax[2].set_title(f'Temperature; L1 error = {L1_temp:.4}')
  ax[2].legend()

else:
  fig, ax = plt.subplots(2, 1, figsize=(7, 7), layout='constrained')
  ax[0].plot(px, expected_rho, '-', label = "Expected",color='orange', linewidth=lwidth, alpha=aval2)
  ax[0].plot(px, rho, '+', label = "Cells", alpha=aval, markersize=msize)
  ax[0].set_title(f'Density; L1 error = {L1_rho:.4}')
  ax[0].set_xlabel('x')
  ax[0].set_ylabel(r'$\rho$')
  if gas_enabled:
    ax[1].plot(px, u, '+', label = f'Cells (L1 error = {L1_u:.4})', alpha=aval, markersize=msize)
  if has_particles:
    ax[1].plot(particle_px, expected_upart, '-', label = "Expected", linewidth=lwidth, color='orange', alpha=aval2)
    ax[1].plot(particle_px, particle_vx, '+', label = f'Particles (L1 error = {L1_upart:.4})', alpha=aval, markersize=msize)
  ax[1].set_title(f'Velocity')
  ax[1].set_xlabel('x')
  ax[1].set_ylabel(r'$v_x$')
  ax[1].legend()
plt.suptitle(f'Zeldovitch')
plt.savefig(f'{png_filename}')
print( f'Exported {png_filename}' )

if gas_enabled and L1_u > target_precision:
  print( f'Precision target not met {L1_u:.4} > {target_precision:.4}'  )
  exit(1)

if has_particles and L1_upart > target_precision:
  print( f'Precision target not met {L1_upart:.4} > {target_precision:.4}'  )
  exit(1)

if check_temp and L1_temp > target_precision:
  print( f'Precision target not met {L1_temp:.4} > {target_precision:.4}')
  exit(1)