#include "InitialConditions_base.h"

namespace dyablo{

/**
 * @brief Initializes entropy density for hydro runs
 */
class InitialConditions_entropy : public InitialConditions
{
protected:
    ForeachCell& foreach_cell;
    int ndim;
    real_t gamma0;

public:
  InitialConditions_entropy(
    ConfigMap& configMap, 
    ForeachCell& foreach_cell,  
    Timers& timers )
    : foreach_cell(foreach_cell),
      ndim(configMap.getValue<int>("mesh", "ndim", 2)),
      gamma0(configMap.getValue<real_t>("hydro", "gamma0", 5.0/3.0))
  {
  }


  void init( UserData& U )
  {
    enum VarIndex {
      IRHO,
      IRHOU,
      IRHOV,
      IRHOW,
      IETOT,
      IRHOS
    };

    auto Uout = U.getAccessor( 
      {{"rho", IRHO},
       {"rho_vx", IRHOU},
       {"rho_vy", IRHOV},
       {"rho_vz", IRHOW},
       {"e_tot",  IETOT},
       {"rho_S",  IRHOS}} );

    int ndim = this->ndim;
    real_t gamma0 = this->gamma0;

    foreach_cell.foreach_cell( "InitialConditions_entropy::fill", U.getShape(),
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      const real_t rho    = Uout.at(iCell, IRHO);
      const real_t rho_vx = Uout.at(iCell, IRHOU);
      const real_t rho_vy = Uout.at(iCell, IRHOV);
      const real_t rho_vz = (ndim == 3 ? Uout.at(iCell, IRHOW) : 0.0);
      const real_t E      = Uout.at(iCell, IETOT);

      const real_t Ek = 0.5 * (rho_vx*rho_vx+rho_vy*rho_vy+rho_vz*rho_vz)/rho;
      const real_t p  = (E-Ek) * (gamma0-1.0);
      Uout.at(iCell, IRHOS) = p / Kokkos::pow(rho, gamma0-1.0);
    });
  }
};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
    dyablo::InitialConditions_entropy, 
    "entropy");