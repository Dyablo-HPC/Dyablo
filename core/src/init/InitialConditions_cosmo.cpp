#include "InitialConditions_analytical.h"
#include "AnalyticalFormula_tools.h"
#include "../shared/cosmo/PhysicsConstants.h"
#include "../shared/cosmo/grafic.h"

namespace dyablo{

struct AnalyticalFormula_cosmo : public AnalyticalFormula_base{

  const int levelMin;
  const real_t gamma0;
  const real_t smallr;
  const real_t smallc;
  const real_t smallp;
  const real_t error_max;

  const real_t xmin;
  const real_t ymin;
  const real_t zmin;
  const real_t xmax;
  const real_t ymax;
  const real_t zmax;

  const real_t cosmo_radius;
  const real_t cosmo_center_x;
  const real_t cosmo_center_y;
  const real_t cosmo_center_z;
  const real_t cosmo_density_in;
  const real_t cosmo_density_out;
  const real_t cosmo_pressure_in;
  const real_t cosmo_pressure_out;

  const std::string graficDir;
  grafic graficIC;


  /**
   * Constructor
  */
  AnalyticalFormula_cosmo( ConfigMap& configMap ) : 

    levelMin(configMap.getValue<int>("amr","level_min", 5)),
    gamma0(configMap.getValue<real_t>("hydro","gamma0", 1.4)), 
    smallr(configMap.getValue<real_t>("hydro","smallr", 1e-10)), 
    smallc(configMap.getValue<real_t>("hydro","smallc", 1e-10)),
    smallp(smallc*smallc / gamma0),
    error_max(configMap.getValue<real_t>("amr", "error_max", 0.8)), 
    xmin(configMap.getValue<real_t>("mesh", "xmin", 0.0)),
    ymin(configMap.getValue<real_t>("mesh", "ymin", 0.0)),
    zmin(configMap.getValue<real_t>("mesh", "zmin", 0.0)),
    xmax(configMap.getValue<real_t>("mesh", "xmax", 1.0)),
    ymax(configMap.getValue<real_t>("mesh", "ymax", 1.0)),
    zmax(configMap.getValue<real_t>("mesh", "zmax", 1.0)),
    
    cosmo_radius(configMap.getValue<real_t>("cosmo","radius", (xmin+xmax)/2.0/10)),
    cosmo_center_x(configMap.getValue<real_t>("cosmo","center_x", (xmin+xmax)/2)),
    cosmo_center_y(configMap.getValue<real_t>("cosmo","center_y", (ymin+ymax)/2)),
    cosmo_center_z(configMap.getValue<real_t>("cosmo","center_z", (zmin+zmax)/2)),
    cosmo_density_in(configMap.getValue<real_t>("cosmo","density_in", 1.0)),
    cosmo_density_out(configMap.getValue<real_t>("cosmo","density_out", 1.2)),
    cosmo_pressure_in(configMap.getValue<real_t>("cosmo","pressure_in", 10.0)),
    cosmo_pressure_out(configMap.getValue<real_t>("cosmo","pressure_out", 0.1)),

    graficDir(configMap.getValue<std::string>("grafic","inputDir", "data/IC/"))
  {
    //Reading the grafic initial conditions
    std::string graficPath = graficDir + std::to_string(levelMin);
    std::cout << "GRAFIC : reading initial Conditions from " + graficPath <<std::endl;
    graficIC.readdata(graficPath);
    graficIC.ob = OMEGAB; // ugly fix for the lack of omegab in grafic legacy format

    // Print grafic header
    graficIC.printHeader();

    std::cout<<"GRAFIC : setting up supercomoving units"<<std::endl;
    graficIC.compute_supercomoving();

    std::cout<<"GRAFIC : setting up cosmic time"<<std::endl;
    graficIC.setup_cosmotime();
  }


  KOKKOS_INLINE_FUNCTION
  bool need_refine( real_t x, real_t y, real_t z, real_t dx, real_t dy, real_t dz ) const 
  {
    // Need refine can be implemented using the auto_refine method that uses value() and the 
    // refinement criterion used in the rest of the code
    // You can also write your own refinement criterion, for example if you want to refine based on geometry
    real_t gamma0 = this->gamma0;
    real_t smallr = this->smallr;
    real_t smallp = this->smallp;
    real_t error_max = this->error_max;
    return AnalyticalFormula_tools::auto_refine( *this, gamma0, smallr, smallp, error_max,
                                                 x, y, z, dx, dy, dz );
  }


  KOKKOS_INLINE_FUNCTION
  ConsHydroState value( real_t x, real_t y, real_t z, real_t dx, real_t dy, real_t dz ) const
  {
    // Getting some info from the grafic header
    double cosmo_ob = graficIC.ob;
    double cosmo_om = graficIC.hdr.om;
    double cosmo_H0 = graficIC.hdr.H0 * 1e3 / (1e6*PARSEC); // Hubble constant (s-1)
    double cosmo_rhoc = 3.* cosmo_H0 * cosmo_H0 / (8.*M_PI * NEWTON_G); // comoving critical density (kg/m3)
    double cosmo_astart = graficIC.hdr.astart;

    // let's assign a temperature (Recfast Calibration for Planck(+18?)
    //double cosmo_z = 1./cosmo_astart-1.;
    //float cosmo_temp = 317.5 *(cosmo_z*cosmo_z)/ (151.0*151.0);

    // let's assign a very large temperature to prevent pressure issues in low dens regions
    float cosmo_temp = 1e4;

    int nlevelx = graficIC.hdr.nx;
    int nlevely = graficIC.hdr.ny;
    int nlevelz = graficIC.hdr.nz;
    int ix = x*nlevelx;
    int iy = y*nlevely;
    int iz = z*nlevelz;

    // Extract and convert data from the grafic cube
    int index = ix + iy*nlevely + iz*nlevelz*nlevelz;

    float cosmo_density = graficIC.kdens(index);
    float cosmo_velx    = graficIC.kvelx(index);
    float cosmo_vely    = graficIC.kvely(index);
    float cosmo_velz    = graficIC.kvelz(index);

    // Physical baryon density in kg/m3
    float cosmo_rhob = (cosmo_density + 1.0) * cosmo_ob * cosmo_rhoc / (cosmo_astart*cosmo_astart*cosmo_astart);  
    // Physical pressure
    double cosmo_pressure = (gamma0 - 1.0) * 1.5 * (cosmo_rhob * (1. - YHE) / PROTON_MASS * (1. + yHE)) * KBOLTZ * cosmo_temp;  

    real_t u = cosmo_velx * 1e3 * cosmo_astart/graficIC.cosmounits.vstar;
    real_t v = cosmo_vely * 1e3 * cosmo_astart/graficIC.cosmounits.vstar;
    real_t w = cosmo_velz * 1e3 * cosmo_astart/graficIC.cosmounits.vstar;
    real_t u2 = u*u + v*v + w*w;

    real_t p = cosmo_pressure/graficIC.cosmounits.pstar*(cosmo_astart*cosmo_astart*cosmo_astart*cosmo_astart*cosmo_astart)/(gamma0-1.);

    ConsHydroState res;
    res.rho = (cosmo_density+1.0)*cosmo_ob/cosmo_om;
    res.rho_u = u*res.rho; 
    res.rho_v = v*res.rho;
    res.rho_w = w*res.rho; 

    res.e_tot = res.rho*u2/2.0 + p/(gamma0-1.0);

    return res; 
  }
};
} // namespace dyablo


FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                 dyablo::InitialConditions_analytical<dyablo::AnalyticalFormula_cosmo>, 
                 "cosmo");
