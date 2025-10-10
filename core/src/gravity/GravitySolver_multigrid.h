#pragma once

#include <memory>

#include "kokkos_shared.h"
#include "FieldManager.h"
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


class GravitySolver_multigrid : public GravitySolver{
public: 
  using level_t = uint8_t;
  using Shape_t = UserData_fields::FieldView_t::Shape_t;

  GravitySolver_multigrid(
                ConfigMap& configMap,
                ForeachCell& foreach_cell,
                Timers& timers );
  ~GravitySolver_multigrid();
  void update_gravity_field( UserData& U, ScalarSimulationData& scalar_data);

  void find_max_level();
  // MPI
  GhostCommPair make_ghost_comms();
  static real_t MPI_Allreduce_scalar( real_t local_v );
  static uint32_t MPI_Allreduce_int_max( uint32_t local_v );
  
  // Octants per level
  void count_octants_per_level(const LightOctree& lmesh);
  void sort_octants_per_level(const LightOctree& lmesh);
  template <Target target> const Kokkos::View<uint32_t*> get_subview_octs(const level_t level) const;
  template <Target target> const Kokkos::View<uint32_t*> get_subview_octs(const level_t level_min, const level_t level_max) const;

  // Mesh
  void create_intermediates( AMRmesh& amr_mesh );
  template<size_t N> KOKKOS_INLINE_FUNCTION static void accumulate_up_tree(const UserData_fields::FieldAccessor& U, ForeachCell::CellIndex& iCell, const Shape_t& iter_space, const level_t level_stop, const level_t level_start, const Kokkos::Array<real_t, N>& factor_init, const real_t factor_decay, const Kokkos::Array<int, N>& iFields);
  template< Target target, typename Integer_t, size_t N > void restriction_from_children(const level_t level_stop, const level_t level_start, const Kokkos::Array<Integer_t, N>& iFields_children, const Kokkos::Array<Integer_t, N>& iFields_parents);
  template <Target target, typename T, size_t N> void copy_multigrid_fields(const level_t level_min, const level_t level_max, const Kokkos::Array<T, N>& iFields_src, const Kokkos::Array<T, N>& iFields_dst);
  template <Target target, typename Integer_t, typename Real_t, size_t N> void fill_multigrid_fields(const level_t min_level, const level_t max_level, const Kokkos::Array<Integer_t, N>& iFields, const Kokkos::Array<Real_t, N>& values);
  void gradient_3pt();
  void gradient_5pt();
  void gradient_7pt();

  // Multigrid 

  void rearrange_octants_per_level( const LightOctree& lmesh );

  // Laplacian needed
  void initialise_solution(UserData& U_, const GhostCommPair& ghost_comms, ScalarSimulationData& scalar_data);
  void initialise_rhs(UserData& U_, const GhostCommPair& ghost_comms, ScalarSimulationData& scalar_data);
  template <Target target> void initialise_lhs_from_rhs(const level_t level);
 
  KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<real_t,3> uniform_stencil_coeff();
  template <bool isCoarserOnLeft> KOKKOS_INLINE_FUNCTION static constexpr Kokkos::Array<real_t,3> nonuniform_stencil_coeff();
  KOKKOS_INLINE_FUNCTION static Kokkos::Array<real_t,3> asymmetric_stencil_coeff(const real_t& a, const real_t& b);
  // Laplacian internal
  KOKKOS_INLINE_FUNCTION static real_t b(const UserData::FieldAccessor& Uin, const ForeachCell::CellIndex& iCell_Uin, real_t rho_mean, real_t four_Pi_G);
  struct Data;
private:
  std::shared_ptr<Data> pdata;
  friend class Multigrid<GravitySolver_multigrid>;
};

} //namespace dyablo 
