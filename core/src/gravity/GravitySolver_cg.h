#pragma once

#include <memory>

#include "kokkos_shared.h"
#include "FieldManager.h"
#include "amr/LightOctree.h"
#include "gravity/GravitySolver_base.h"

class Timers;
class ConfigMap;

namespace dyablo {


class GravitySolver_cg : public GravitySolver{
public: 
  GravitySolver_cg(
                ConfigMap& configMap,
                ForeachCell& foreach_cell,
                Timers& timers );
  ~GravitySolver_cg();
  void update_gravity_field( UserData& U, real_t t );

  template<bool cosmo_run>
  void update_gravity_field_aux( UserData& U, real_t t );

   struct Data;
private:
  std::unique_ptr<Data> pdata;
};

} //namespace dyablo 
