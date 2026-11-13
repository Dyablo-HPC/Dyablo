#pragma once

#include <memory>

#include <Kokkos_Core.hpp>
#include "amr/LightOctree.h"
#include "gravity/GravitySolver_base.h"
#include "mpi/GhostCommunicator.h"
#include "Multigrid.h"


class Timers;
class ConfigMap;

namespace dyablo {

/**
 * @brief Class solving the poisson equation for gravity using
 * a multigrid scheme 
 */
enum class Stencil{ThreePoint, FivePoint, SevenPoint};

class GravitySolver_multigrid : public GravitySolver{
public: 
  using level_t = uint8_t;
  using Shape_t = UserData::Shape_t;

  GravitySolver_multigrid( ConfigMap& configMap, ForeachCell& foreach_cell, Timers& timers );
  ~GravitySolver_multigrid();
  void update_gravity_field( UserData& U, ScalarSimulationData& scalar_data);

  // Force
  void gradient_3pt();
  void gradient_5pt();
  void gradient_7pt();
  template<Stencil stencil> void gradient();
  template<Stencil stencil, ComponentIndex3D dir> void gradient();

  // Laplacian specifics for Multigrid
  void initialise_solution(UserData& U_, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, ScalarSimulationData& scalar_data);
  void initialise_rhs(UserData& U_, IterationSpace_levels& iterationspace_levels, const GhostCommPair& ghost_comms, Subset_levels& subset_levels, ScalarSimulationData& scalar_data);
  template <Target target> void initialise_lhs_from_rhs(const level_t level, IterationSpace_levels& iterationspace_levels);
  KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<real_t,3> uniform_stencil_coeff();
  template <bool isCoarserOnLeft> KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<real_t,3> nonuniform_stencil_coeff();
  KOKKOS_INLINE_FUNCTION static Kokkos::Array<real_t,3> asymmetric_stencil_coeff(const real_t& a, const real_t& b);

  struct Data;
private:
  std::shared_ptr<Data> pdata;
  friend class Multigrid<GravitySolver_multigrid>;
};

} //namespace dyablo 
