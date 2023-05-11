#include "HydroUpdate_base.h"
#include "RiemannSolvers.h"
#include "HydroUpdate_utils.h"

#include "boundary_conditions/BoundaryConditions.h"

namespace dyablo {

// No update
class HydroUpdate_none : public HydroUpdate {
public:
  HydroUpdate_none(
          ConfigMap& configMap,
          ForeachCell& foreach_cell,
          Timers& timers) 
  {}

  ~HydroUpdate_none() {}

  void update( UserData& U, real_t dt) 
  {}

private:
};

} // namespace dyablo

FACTORY_REGISTER( dyablo::HydroUpdateFactory, 
                  dyablo::HydroUpdate_none, 
                  "none")
