#include "InitialConditions_base.h"

#include "hyperbolic/policy/HyperbolicPolicy_Hydro.h"
#include "hyperbolic/policy/HyperbolicPolicy_GLMMHD.h"

namespace dyablo{

/**
 * @brief Initializes entropy density for hydro runs
 */
template <typename Policy>
class InitialConditions_entropy : public InitialConditions
{
protected:
    ForeachCell& foreach_cell;
    typename Policy::Params policy_params;
    real_t gamma0;

public:
  InitialConditions_entropy(
    ConfigMap& configMap, 
    ForeachCell& foreach_cell,  
    Timers& timers )
    : foreach_cell(foreach_cell),
      policy_params(Policy::getParams(configMap)),
      gamma0(configMap.getValue<real_t>("hydro", "gamma0", 5.0/3.0))
  {
  }

  void init( UserData& U_ )
  {
    // Dummy
    ScalarSimulationData s{};
    s.set<real_t>("dt", 0.0);
    Policy policy = Policy{policy_params, s};
    
    auto U = policy.getUin(U_);
    real_t gamma0 = this->gamma0;

    foreach_cell.foreach_cell( "InitialConditions_entropy::fill", U.getShape(),
      KOKKOS_LAMBDA( const ForeachCell::CellIndex& iCell )
    {
      auto uloc = policy.getConsState(U, iCell);
      auto qloc = policy.consToPrim(uloc);
      uloc.rho_S = qloc.p / Kokkos::pow(qloc.rho, gamma0-1.0);
      policy.setConsState(U, iCell, uloc);
    });
  }
};

class InitialConditions_entropy_hydro : public InitialConditions_entropy<HyperbolicPolicy_Hydro> {
public:
  using InitialConditions_entropy<HyperbolicPolicy_Hydro>::InitialConditions_entropy;
};

class InitialConditions_entropy_GLMMHD : public InitialConditions_entropy<HyperbolicPolicy_GLMMHD> {
public:
  using InitialConditions_entropy<HyperbolicPolicy_GLMMHD>::InitialConditions_entropy;
};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory, 
    dyablo::InitialConditions_entropy_hydro, 
    "entropy_hydro");

FACTORY_REGISTER(dyablo::InitialConditionsFactory,
    dyablo::InitialConditions_entropy_GLMMHD,
    "entropy_MHD");