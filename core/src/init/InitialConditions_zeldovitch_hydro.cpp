#include "InitialConditions_analytical.h"
#include "hydro/AnalyticalFormula_base_hydro.hpp"
#include "utils/units/Units.h"
#include "Cosmo.h"

namespace dyablo{

/**
 * @brief A pure hydro version of the Zeldovitch pancake test
 */
struct AnalyticalFormula_Zeldovitch_hydro : public AnalyticalFormula_base_hydro
{
  const int    ndim;
  const real_t gamma0;
  const real_t smallr;
  const real_t smallc;
  const real_t smallp;
  const real_t error_max;
  const real_t xmin, xmax;
  real_t omegab;
  real_t omegam;
  real_t omegav;
  real_t rho_fact;
  real_t dplus_ratio;
  real_t vfact;
  real_t temperature;
  real_t pressure_fact;

  using Temp = decltype( Units::K() );

  AnalyticalFormula_Zeldovitch_hydro( ConfigMap& configMap ) : 
    ndim(configMap.getValue<int>("mesh", "ndim", 2)),
    gamma0(configMap.getValue<real_t>("hydro","gamma0", 1.4)),
    smallr(configMap.getValue<real_t>("hydro","smallr", 1e-10)),
    smallc(configMap.getValue<real_t>("hydro","smallc", 1e-10)),
    smallp(smallc*smallc / gamma0),
    error_max(configMap.getValue<real_t>("amr", "error_max", 0.8)),
    xmin( configMap.getValue<real_t>("mesh","xmin", 0) ),
    xmax( configMap.getValue<real_t>("mesh","xmax", 1) ),
    omegab(configMap.getValue<real_t>("cosmology","omegab", 0.049)),
    omegam(configMap.getValue<real_t>("cosmology","omegam", 0.3)),
    omegav(configMap.getValue<real_t>("cosmology","omegav", 0.7)),
    temperature(configMap.getValue_in_code_unit<Temp>("zeldovitch_pancake", "Temperature"))
  {
    DYABLO_ASSERT_HOST_RELEASE(ndim == 3, "Initial conditions only for 3D");

    real_t across = configMap.getValue<real_t>("zeldovitch_pancake", "across", 0.1);
    real_t astart = configMap.getValue<real_t>("cosmology", "astart", 0.01);

    real_t omegam = this->omegam;
    real_t omegav = this->omegav;

    auto eta = [&omegam, &omegav](real_t a)
    {
      return sqrt(omegam/a+omegav*a*a+1.0-omegam-omegav);
    };

    auto dplus = [&eta]( real_t a )
    {
      auto ddplus = [&eta]( real_t a )
      {
        if( a==0 ) return 0.0;
        return 2.5 / (eta(a)*eta(a)*eta(a));
      };
      constexpr int max_iter = 20;
      real_t precision = 1e-10;
      real_t romberg_res = Impl::romberg<max_iter>(ddplus, 0, a, precision );
      return eta(a)/a*romberg_res;
    };

    auto dladt = [&eta]( real_t a )
    {
      return a*eta(a);
    };

    auto fomega = [&]( real_t a )
    {
      if (omegam==1.0 && omegav==0.0)
        return 1.0;
      
      real_t omegak = 1-omegam-omegav;
      return (2.5 / dplus(a) - 1.5 * omegam / a - omegak ) / (eta(a)*eta(a));
    };

    using Inv_Time = decltype( 1/Units::s() );
    real_t H0 = configMap.getValue_in_code_unit<Inv_Time>("cosmology", "H0");
    printf("H0 (code units) = %g\n", H0);
    real_t four_pi_G = configMap.getValue<real_t>("gravity", "4_Pi_G", 4 * M_PI * Units::constant_to_code_units(Units::NEWTON_G()));
    real_t Lbox = xmax-xmin; // we assume that the box is in code_units
    real_t rhoc = 3 * H0*H0 / (2*four_pi_G);

    {
      // Mean mass for a raw cell used for refinement
      int nx = (1 << configMap.getValue<int>("amr", "level_min", 3)) * (configMap.getValue<int>("amr", "bx", 4));
      double dx = Lbox / nx;
      double mass0 = rhoc * omegam * (dx * dx * dx);
      std::cout << " nx = " << nx << ", dx = " << dx << std::endl;
      std::cout << "mean mass per cell (code Units)=" << mass0 << std::endl;

      real_t mass_coarsen_factor = configMap.getValue<real_t>("cosmology", "mass_coarsen_factor", 0.1);
      real_t mass_refine_factor = configMap.getValue<real_t>("cosmology", "mass_refine_factor", 1.0);

      configMap.getValue<real_t>("amr", "mass_coarsen", mass0*mass_coarsen_factor);
      configMap.getValue<real_t>("amr", "mass_refine", mass0*mass_refine_factor);
      std::cout << "mass_coarsen (code Units)= " << mass0*mass_coarsen_factor << std::endl;
      std::cout << "mass_refine (code Units)= " << mass0*mass_refine_factor << std::endl;
    }
    real_t kb = Units::constant_to_code_units(Units::KBOLTZ());
    real_t mp = Units::constant_to_code_units(Units::PROTON_MASS());
    real_t kb_over_mp = kb/mp;
    printf("kb (code units) = %g\n", kb);
    printf("mp (code units) = %g\n", mp);
    printf("omegab = %g, omegam = %g, omegav = %g\n", omegab, omegam, omegav);

    this->rho_fact = omegab * rhoc; 
    real_t rho_phys = this->rho_fact / (astart * astart * astart);
    this->pressure_fact = rho_phys * this->temperature * kb_over_mp * (gamma0-1.0) * 1.5 * (astart*astart*astart*astart*astart); // we assume mu = 1
    this->dplus_ratio = dplus(astart) / dplus(across);
    this->vfact = (this->dplus_ratio * Lbox / (2*M_PI) * fomega(astart)*dladt(astart) * H0);
  }

  KOKKOS_INLINE_FUNCTION
  State value( real_t x, real_t y, real_t z, real_t dx, real_t dy, real_t dz ) const
  {
    HyperbolicPolicy_State_Hydro::PrimState res {};
    HyperbolicPolicy_State_Hydro::PrimState res2 {};

    real_t A = this->dplus_ratio;
    auto newton_raphson_q = [&A](double x)
    {
      real_t eps = 1e-10;
      double q0=0.5;
      double q1=0.5;
      do
      {
        q0 = q1;
        real_t f = q0 + A/(2*M_PI) * sin( 2*M_PI*q0) - x;
        real_t f_prim = 1 + A * cos( 2*M_PI*q0 );
        q1 = q0 - f/f_prim;
      } while( fabs( q1 - q0 ) > eps );

      return q1;
    };

    const real_t q = newton_raphson_q(x/(xmax-xmin));

    res.rho = this->rho_fact/( 1 + this->dplus_ratio * cos(2*M_PI*q) );
    real_t pressure = this->pressure_fact / Kokkos::pow(1 + this->dplus_ratio * cos(2*M_PI*q), gamma0-1.0);   
    res.p   = pressure * (res.rho/this->rho_fact); // we assume mu = 1
    res.u   = this->vfact * sin(2*M_PI*q);
    res.v   = 0.0;
    res.w   = 0.0;

    HyperbolicPolicy_State_Hydro policy ({ndim, true, gamma0});
    State cons_res = policy.primToCons(res);
    res2 = policy.consToPrim(cons_res);
    cons_res.rho_S = res.p * Kokkos::pow(res.rho, 1.0-gamma0);
    DYABLO_ASSERT_KOKKOS_DEBUG( fabs(res.rho-res2.rho) < 1e-6, "rho mismatch");
    DYABLO_ASSERT_KOKKOS_DEBUG( fabs(res.p-res2.p) < 1e-6, "p mismatch");
    return cons_res;
  }
};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                 dyablo::InitialConditions_analytical<dyablo::AnalyticalFormula_Zeldovitch_hydro>, 
                 "zeldovitch_pancake_hydro");

