#include "InitialConditions_analytical.h"
#include "AnalyticalFormula_tools.h"
#include "../cosmology/PhysicsConstants.h"
#include "../cosmology/grafic.h"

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

  const std::string graficDir;
  grafic graficIC;
  int bx;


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
    
    cosmo_radius(configMap.getValue<real_t>("cosmology","radius", (xmin+xmax)/2.0/10)),
    cosmo_center_x(configMap.getValue<real_t>("cosmology","center_x", (xmin+xmax)/2)),
    cosmo_center_y(configMap.getValue<real_t>("cosmology","center_y", (ymin+ymax)/2)),
    cosmo_center_z(configMap.getValue<real_t>("cosmology","center_z", (zmin+zmax)/2)),

    graficDir(configMap.getValue<std::string>("grafic","inputDir", "data/IC/")),
    bx(configMap.getValue<int>("amr", "bx", 1.0))

  {
    //Reading the grafic initial conditions
    std::string graficPath = graficDir + std::to_string(levelMin);
    std::cout << "GRAFIC : reading initial Conditions from " + graficPath <<std::endl;
    graficIC.readdata(graficPath);
    graficIC.ob = OMEGAB; // ugly fix for the lack of omegab in grafic legacy format
 
    // Print grafic header
    graficIC.printHeader();

    std::cout << "GRAFIC : setting up supercomoving units" << std::endl;
    graficIC.compute_supercomoving();

  }


  KOKKOS_INLINE_FUNCTION
  bool need_refine( real_t x, real_t y, real_t z, real_t dx, real_t dy, real_t dz ) const 
  {
    return false;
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
    double cosmo_z = 1./cosmo_astart-1.;
    float cosmo_temp = 317.5 *(cosmo_z*cosmo_z)/ (151.0*151.0);

    // let's assign a very large temperature to prevent pressure issues in low dens regions
    //float cosmo_temp = 1e4;  // 1e4

    int ix = x*graficIC.hdr.nx;
    int iy = y*graficIC.hdr.ny;
    int iz = z*graficIC.hdr.nz;

    // Extract and convert data from the grafic cube
    float cosmo_density = graficIC.kdens(ix,iy,iz);
    float cosmo_velx    = graficIC.kvelx(ix,iy,iz);
    float cosmo_vely    = graficIC.kvely(ix,iy,iz);
    float cosmo_velz    = graficIC.kvelz(ix,iy,iz);

    // Physical baryon density in kg/m3
    float cosmo_rhob = (cosmo_density + 1.0) * cosmo_ob * cosmo_rhoc / (cosmo_astart*cosmo_astart*cosmo_astart);  

    // Physical pressure
    double cosmo_pressure = (gamma0 - 1.0) * 1.5 * (cosmo_rhob * (1. - YHE) / PROTON_MASS * (1. + yHE)) * KBOLTZ * cosmo_temp;  

    real_t u = cosmo_velx * 1e3 * cosmo_astart/graficIC.cosmounits.vstar;
    real_t v = cosmo_vely * 1e3 * cosmo_astart/graficIC.cosmounits.vstar;
    real_t w = cosmo_velz * 1e3 * cosmo_astart/graficIC.cosmounits.vstar;
    real_t u2 = u*u + v*v + w*w;

    real_t p = fmax(cosmo_pressure/graficIC.cosmounits.pstar*(cosmo_astart*cosmo_astart*cosmo_astart*cosmo_astart*cosmo_astart), smallp);

    ConsHydroState res;
    res.rho = (cosmo_density+1.0)*cosmo_ob/cosmo_om;
    res.rho_u = u*res.rho; 
    res.rho_v = v*res.rho;
    res.rho_w = w*res.rho; 
    
    res.e_tot = res.rho*u2/2.0 + p/(gamma0-1.0);

    return res; 
  }

// KOKKOS_INLINE_FUNCTION
//   particle_cosmo valuep( int iPart ) const

//   {

//     double omegab = graficIC.ob;
//     double omegam = graficIC.hdr.om;
//     double omegav = graficIC.hdr.ov;
//     double cosmo_H0 = graficIC.hdr.H0 * 1e3 / (1e6*PARSEC); // Hubble constant (s-1)
//     double astart = graficIC.hdr.astart;
//     double dx = graficIC.hdr.dx;

//          auto ddplus = [&](real_t a) {
//             if (a <= 0.0)
//               return 0.0;

//             real_t eta = sqrt(omegam/a + omegav*a*a+1.0-omegam-omegav);
//             return 2.5 / (eta*eta*eta);
//           };

//           auto dplus = [&](real_t a, real_t omegam, real_t omegav) {
//             real_t eta = sqrt(omegam/a+omegav*a*a+1.0-omegam-omegav);

//             // UGLY trapezoid rule integration
//             const real_t Np = 1000;
//             const real_t da = a/Np;
//             real_t sum = 0.0;
//             for (int i=0; i < Np; ++i) {
//               sum += 0.5 * (ddplus(i*da) + ddplus((i+1)*da));
//             }

//             sum *= da;

//             return eta/a*sum;
//           };

//           auto dladt = [&](real_t a, real_t omegam, real_t omegav) {
//             real_t eta = sqrt(omegam/a+omegav*a*a+1.0-omegam-omegav);
//             return a*eta;
//           };

//           auto fomega = [&](real_t a, real_t omegam, real_t omegav) {
//             if (omegam >= 1.0 && omegav <= 0.0)
//               return 1.0;

//             real_t omegak = 1.0-omegam-omegav;
//             real_t eta = sqrt(omegam/a+omegav*a*a+omegak);
//             return (2.5/dplus(a, omegam, omegav) - 1.5*omegam/a-omegak)/(eta*eta);
//           };


//           real_t vfact = fomega(astart, omegam, omegav)*cosmo_H0*dladt(astart, omegam, omegav)/astart;


//     particle_cosmo p;

//     int iix = iPart % graficIC.hdr.nx;
//     int iiy = (iPart / graficIC.hdr.nx) % graficIC.hdr.ny;
//     int iiz = (iPart / (graficIC.hdr.nx*graficIC.hdr.ny));

//     p.vx = graficIC.kvelx(iix,iiy,iiz) * 1e3 * astart/graficIC.cosmounits.vstar;
//     p.vy = graficIC.kvely(iix,iiy,iiz) * 1e3 * astart/graficIC.cosmounits.vstar;
//     p.vz = graficIC.kvelz(iix,iiy,iiz) * 1e3 * astart/graficIC.cosmounits.vstar;

//     p.x = ( (iix + 0.5)*dx + graficIC.kvelx(iix,iiy,iiz)/vfact) / (graficIC.hdr.nx*dx);
//     p.y = ( (iiy + 0.5)*dx + graficIC.kvely(iix,iiy,iiz)/vfact) / (graficIC.hdr.ny*dx);
//     p.z = ( (iiz + 0.5)*dx + graficIC.kvelz(iix,iiy,iiz)/vfact) / (graficIC.hdr.nz*dx);
//     p.mass= (1-omegab/omegam)/ (graficIC.hdr.nx*graficIC.hdr.ny*graficIC.hdr.nz);

//   return p;

//   }

};


} // namespace dyablo


FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                 dyablo::InitialConditions_analytical<dyablo::AnalyticalFormula_cosmo>, 
                 "cosmology");
