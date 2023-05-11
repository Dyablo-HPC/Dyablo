#include "Compute_dt_base.h"

#include "utils_hydro.h"

#include "states/State_forward.h"

namespace dyablo {


class Compute_dt_fixed : public Compute_dt
{
public:
  Compute_dt_fixed(   ConfigMap& configMap,
                        ForeachCell& foreach_cell,
                        Timers& timers )
  : dt_val( configMap.getValue<real_t>("dt", "dt", 1.0e-3))
  {}

  double compute_dt( const UserData& U )
  {
    return dt_val;
  }

private:
  real_t dt_val;
};


} // namespace dyablo 

FACTORY_REGISTER( dyablo::Compute_dtFactory, dyablo::Compute_dt_fixed, "Compute_dt_fixed" );
