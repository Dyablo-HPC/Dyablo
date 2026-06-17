#include "../InitialConditions_analytical.h"
#include "AnalyticalFormula_base_hydro.hpp"

namespace dyablo{

/**
 * @brief Toy problem with a very high kinetic energy wrt internal energy to test dual energy formalism
 **/
struct AnalyticalFormula_high_Mach_flow : public AnalyticalFormula_base_hydro
{
  using ConsState = typename AnalyticalFormula_base_hydro::State;

  const real_t gamma0;

  const real_t Mach; // Mach number of the flow
  const real_t rho0; // Base density of the flow
  const real_t p0;   // Base pressure of the flow

  AnalyticalFormula_high_Mach_flow( ConfigMap& configMap ) : 
    gamma0(configMap.getValue<real_t>("hydro","gamma0", 1.4)),

    Mach(configMap.getValue<real_t>("high_mach_flow", "Mach", 100.0)),
    rho0(configMap.getValue<real_t>("high_mach_flow", "rho0", 1.0)),
    p0(configMap.getValue<real_t>("high_mach_flow", "p0", 1.0))
  {
    const real_t cs = Kokkos::sqrt(gamma0*p0 / rho0);
    const real_t u  = Mach / cs;
    const real_t Ek = 0.5 * rho0 * (u*u);
    const real_t e  = p0 / (gamma0-1.0);

    std::cout << "High Mach Flow configuration : " << std::endl;
    std::cout << " . Kinetic energy : " << Ek << std::endl;
    std::cout << " . Internal energy : " << e << std::endl;
    std::cout << " . Ratio Ek/e_int : " << Ek / e << std::endl;
  }


  KOKKOS_INLINE_FUNCTION
  ConsState value( real_t x, real_t y, real_t z, real_t dx, real_t dy, real_t dz ) const
  {
    ConsState res;
    // Advecting a top-hat function
    const real_t rho = (x < 0.25 || x > 0.75 ? rho0 : 2.0*rho0);
    const real_t cs = Kokkos::sqrt(gamma0*p0 / rho);
    const real_t u  = Mach / cs;
    const real_t Ek = 0.5 * rho * (u*u);

    res.rho = rho;
    res.rho_u = rho * u;
    res.rho_v = 0.0;
    res.rho_w = 0.0;
    res.e_tot = Ek + p0/(gamma0-1.0);

    return res; 
  }
};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
                 dyablo::InitialConditions_analytical<dyablo::AnalyticalFormula_high_Mach_flow>, 
                 "high_mach_flow");

